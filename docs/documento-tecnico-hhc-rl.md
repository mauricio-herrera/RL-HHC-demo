# Documento técnico — Optimización de rutas HHC con Aprendizaje por Refuerzo

**Proyecto:** RL-HHC-demo  
**Nivel de madurez:** TRL 2 (formulación tecnológica / prueba de concepto)  
**Artefacto principal:** `notebooks/HHC_RL.ipynb` (+ pipeline `notebooks/run_hhc_pipeline.py`)  
**Algoritmo:** DQN (Deep Q-Network) con curriculum 3 fases, máscara in-window y sesgo EDD  
**Geografía:** Hospital Padre Hurtado, San Ramón — ruteo sobre red vial OSM  

---

## 1. Resumen

Este documento describe una prueba de concepto para la **asignación automática de visitas domiciliarias** a equipos clínicos de hospitalización a domicilio (HHC / Hospital-at-Home). El objetivo es maximizar el porcentaje de visitas realizadas **dentro de la ventana horaria** del paciente, respetando:

- compatibilidad de **tipo de equipo** (A/B),
- tiempos de traslado **por calles** y de atención,
- jornada laboral con **retorno al hospital** (fin de día y, a veces, a mitad de jornada),
- cobertura completa de la demanda diaria.

Se implementó un entorno Gymnasium (`RealisticHomeCareEnv`), un agente **DQN** (Stable-Baselines3) entrenado con **curriculum multi-día**, observación enriquecida, **máscara de acciones in-window**, sesgo de exploración tipo **earliest-deadline (EDD)** y evaluación con mezcla Q + ranking EDD. El escenario usa un **depósito único** geocodificado (Hospital Padre Hurtado) y una matriz de tiempos de la red vial (OSRM). Los equipos pueden volver al hospital y salir otra vez. Los resultados se reproducen en el cuaderno `HHC_RL.ipynb`, el script `run_hhc_pipeline.py` y las figuras de `notebooks/figures/`.

### Resultados clave (evaluación, 20 días, semilla 42, misma matriz vial)

| Métrica | RL (DQN) | OR-Tools VRP-TW | Multi-depósito previo (Santiago Centro) |
|---|---|---|---|
| Pacientes / día | **15 / 15** | **15 / 15** | 15 / 15 |
| Equipos | **4** | **4** | 4 |
| Cobertura | **100%** | **100%** | 100% |
| Visitas en ventana horaria | **298 / 300 = 99.3%** | **300 / 300 = 100.0%** | 297 / 300 = 99.0% |
| Recompensa promedio por episodio | **3583.34** | n/a | 3577.69 |
| Retornos a mitad de día | **86** (24 recarga + 62 espera) | **88** (23 recarga + 65 espera) | no modelado |
| Retornos de fin de jornada | **79** | **78** | implícito al cierre |
| Runtime medio | política entrenada | **~15 s/día** | ~15 s/día |

La escala **15 pacientes/día, 4 equipos, 20 días se mantiene**: en este catchment los traslados por calle promedian ~7–10 min y el máximo diario ronda 16–21 min, compatibles con la jornada 08:00–18:00 incluso con retornos intermedios.

---

## 2. Solución Propuesta

### 2.1 Planteamiento

Cada día hay 15 pacientes con ubicación real, ventana `[inicio, fin]`, tiempo de atención y tipo de equipo. Cuatro equipos parten a las 08:00 desde el **Hospital Padre Hurtado**. Una **acción** asigna un paciente aún no atendido a un equipo compatible; el entorno actualiza posición, reloj e itinerario usando **minutos de la red vial**. Si corresponde un retorno, el entorno inserta el viaje al hospital, la recarga y la nueva salida antes de la visita.

### 2.2 Geografía y ruteo real

**Depósito único:** Hospital Padre Hurtado, Esperanza 2150, San Ramón, Región Metropolitana, Chile (sector Paradero 28 de Santa Rosa).

| Paso | Resultado |
|---|---|
| Geocodificación Nominatim / OSM | `-33.5526685, -70.6351376` |
| Snap a la red drive (OSRM nearest) | `-33.552771, -70.635543` (39.3 m) |
| Paradero 28 Santa Rosa (referencia) | `-33.55014, -70.63284` |

Los cuatro equipos (E1/A, E2/B, E3/A, E4/B) **salen y regresan** a este hospital. El nodo de ruteo compartido es `BASE:HPH`.

**Catchment:** San Ramón y comunas aledañas (San Ramón, La Granja, La Pintana norte, La Cisterna, San Joaquín sur, El Bosque oriente). Bounding box: lat [−33.585, −33.508], lon [−70.678, −70.592]. Los pacientes se muestrean en esa caja (semilla 42) y se ajustan al nodo/vía OSM más cercana. Coordenadas en `notebooks/data/simulated_hhc_data.csv` y `teams_info.csv`.

**Motor de ruteo (orden):**

1. Caché local `notebooks/data/routing/` (matrices dirigidas día a día; 1 depósito + 15 pacientes).
2. API pública **OSRM** `https://router.project-osrm.org` perfil `driving` (tiempos y distancias de calle).
3. Si la API no está disponible: grafo local **OSMnx + NetworkX** (`drive`) y caminos mínimos; el backend queda registrado en `routing_meta.json`.

En esta corrida el backend fue **OSRM**. Los tiempos del entorno RL y de OR-Tools salen de la **misma matriz**; no se usa distancia euclídea.

### 2.3 Multi-viaje: cuándo ocurre un retorno

La misma regla vive en `geo_routing.plan_patient_leg` y la usan el entorno RL y el replay de OR-Tools.

1. **Recarga (`reload`):** si el equipo ya hizo **3 visitas** en la gira actual, vuelve al hospital, recarga **12 min** y recién entonces viaja al siguiente paciente.
2. **Espera (`idle`):** si la espera hasta el inicio de la próxima ventana sería **≥ 40 min**, y el desvío por el hospital no atrasa la llegada más de **8 min** respecto del viaje directo (o del inicio de ventana), el equipo espera en el hospital.
3. **Fin de jornada (`end_of_day`):** todo equipo que salió del hospital regresa después de su última visita.

OR-Tools además modela nodos opcionales de recarga en el depósito y una capacidad de **3 visitas por gira**. El replay aplica después la regla de espera, idéntica al RL.

### 2.4 Componentes

1. **Simulación de datos** (`geo_routing.simular_pacientes`): 20 días × **15 pacientes**, ventanas **escalonadas** (3–4 h).
2. **Entorno RL** (`RealisticHomeCareEnv`):
   - Observación: lat/lon **normalizados** a [0, 10] sobre el catchment; tiempo, tipo, bandera “en depósito” y carga de la gira por equipo; atributos del paciente.
   - Viaje: lookup de minutos OSRM/OSM entre `BASE:HPH` y `patient_id` (matriz asimétrica), más el plan de retorno.
   - Recompensa: bonus visita (+35), ventana (+180), holgura, cierre del día; penalizaciones por viaje, retraso, espera, overtime e inválidas.
3. **Entrenamiento** (`run_hhc_pipeline.py` / cuaderno): curriculum 3 fases, **320 000** timesteps, `ValidActionWrapper`, MLP `[256, 256]`.
4. **Evaluación**: mezcla Q + EDD entre acciones in-window factibles.
5. **Visualización**: basemap de calles (PNG) con colores de alto contraste, mapas Folium HTML, Gantt, heatmap; Excel y logs de retorno en `notebooks/data/`.

### 2.5 Madurez (TRL 2)

El trabajo sigue en **TRL 2**: formulación e implementación demostradas con **demanda simulada** sobre una geografía y red vial reales. No hay aún demanda clínica hospitalaria real ni tráfico horario.

---

## 3. Prueba conceptual

### 3.1 Hipótesis

Un agente DQN, con la misma arquitectura de curriculum/máscara/EDD, puede cubrir la demanda diaria (15 pacientes, 4 equipos) cuando todos los equipos operan desde un único hospital real, los tiempos vienen de la red vial y se permiten retornos a mitad de jornada.

### 3.2 Protocolo

1. Fijar semilla global `GLOBAL_SEED = 42`.
2. Geocodificar el Hospital Padre Hurtado, muestrear/snap pacientes, cachear matrices OSRM.
3. Entrenar DQN (320 000 timesteps, curriculum 3 fases) con la nueva matriz y la regla multi-viaje.
4. Evaluar con máscara in-window + mezcla Q/EDD.
5. Resolver las mismas instancias con OR-Tools VRP-TW de depósito único, capacidad por gira y la misma matriz.
6. Registrar cobertura, % en ventana, recompensa, retornos y mapas.

### 3.3 Evidencia observada

- **Cobertura:** 15/15 pacientes en cada uno de los 20 días (RL y OR-Tools).
- **Ventana horaria RL:** 298 / 300 (**99.3%**). Días 2 y 11: 14/15.
- **Ventana horaria OR-Tools:** 300 / 300 (**100.0%**).
- **Recompensa media RL:** **3583.34**.
- **Retornos RL:** 86 a mitad de día (24 recarga, 62 espera) y 79 de fin de jornada.
- **Retornos OR-Tools:** 88 a mitad de día (23 recarga, 65 espera) y 78 de fin de jornada.
- **Mapas:** `notebooks/figures/mapa_solucion_dia1.png` y HTML interactivo.

La prueba conceptual se considera **satisfecha a nivel TRL 2** con depósito único, ruteo real y multi-viaje.

---

## 4. Algoritmo 1 — Entrenamiento y evaluación DQN-HHC

```text
Algoritmo 1: DQN-HHC con curriculum, máscara in-window, sesgo EDD y multi-viaje
Entrada: datos D (días 1..N) con coords reales, matrices de viaje T_d, depósito H, semilla s, T1, T2, T3
Salida:  política π_θ, métricas M

1:  env₁ ← MultiDay(D, T, días={1}) + ValidActionWrapper(expert_p alto)
2:  Inicializar DQN MLP θ, buffer B, ε-greedy
3:  Para t ← 1 .. T1:                          ▷ Fase curriculum día 1
4:      a ← ε-greedy / EDD-biased; s', r ← env₁.step(a); actualizar θ
5:  env₂ ← MultiDay(D, T, días={1..7}) + wrapper
6:  Para t ← 1 .. T2:                          ▷ Fase semana
7:      entrenar como arriba
8:  env₃ ← MultiDay(D, T, días={1..N}) + wrapper
9:  Para t ← 1 .. T3:                          ▷ Fase multi-día
10:     entrenar como arriba
11: Para cada día d ∈ {1..N}:                  ▷ Evaluación
12:     Mientras no terminado:
13:         máscara m ← acciones in-window factibles (o válidas)
14:         a* ← argmin rank_mezcla(Q_θ, EDD) sobre m
15:         s, r ← step(a*)                    ▷ step usa T_d y puede retornar a H
16:         acumular métricas y eventos de retorno
17: Retornar π_θ, M
```

### 4.1 Parámetros usados en la demo

| Parámetro | Valor |
|---|---|
| Pacientes / equipos / días | 15 / 4 / 20 |
| Depósito | Hospital Padre Hurtado, San Ramón |
| Travel | minutos red OSM (OSRM; fallback OSMnx) |
| Visitas máx. por gira | 3 |
| Recarga en hospital | 12 min |
| Umbral de espera para retorno | 40 min |
| Timesteps totales | 320 000 (~25% / 30% / 45%) |
| `buffer_size` | 200 000 |
| `batch_size` | 128 |
| `gamma` | 0.99 |
| `learning_rate` | 3e-4 |
| `exploration_fraction` | 0.45 |
| `net_arch` | [256, 256] |
| Semilla | 42 |

---

## 5. Resultados de evaluación (salida del pipeline / cuaderno)

### Resumen de Cumplimiento por Día (RL)

```
 dia  recompensa_total  visitas_cumplidas_ventana  total_visitas_realizadas  pacientes_atendidos_final  total_pacientes_dia  retornos_midday
   1          3616.95                         15                        15                         15                   15                4
   2          3270.16                         14                        15                         15                   15                5
   3          3621.26                         15                        15                         15                   15                4
   4          3623.00                         15                        15                         15                   15                4
   5          3623.94                         15                        15                         15                   15                4
   6          3613.11                         15                        15                         15                   15                3
   7          3618.10                         15                        15                         15                   15                5
   8          3621.06                         15                        15                         15                   15                4
   9          3621.28                         15                        15                         15                   15                4
  10          3627.22                         15                        15                         15                   15                5
  11          3220.73                         14                        15                         15                   15                4
  12          3617.90                         15                        15                         15                   15                4
  13          3620.44                         15                        15                         15                   15                5
  14          3625.22                         15                        15                         15                   15                5
  15          3619.53                         15                        15                         15                   15                3
  16          3616.06                         15                        15                         15                   15                6
  17          3614.45                         15                        15                         15                   15                5
  18          3625.22                         15                        15                         15                   15                4
  19          3628.90                         15                        15                         15                   15                3
  20          3622.32                         15                        15                         15                   15                5
```

### Métricas agregadas

- **RL en ventana:** 298 / 300 = **99.3%**
- **RL cobertura:** 15.0 / 15 (**100%**)
- **RL recompensa promedio:** **3583.34**
- **RL retornos:** 86 a mitad de día · 79 de fin de jornada
- **OR-Tools en ventana:** 300 / 300 = **100.0%**
- **OR-Tools cobertura:** **100%**
- **OR-Tools retornos:** 88 a mitad de día · 78 de fin de jornada

### Figuras asociadas

- `notebooks/figures/mapa_solucion_dia1.png` — mapa RL sobre calles  
- `notebooks/figures/mapa_solucion_dia1.html` — mapa interactivo RL  
- `notebooks/figures/mapa_dia1.png` — mapa operativo día 1  
- `notebooks/figures/rutas_dia1.png` — rutas por equipo  
- `notebooks/figures/curva_aprendizaje.png` — aprendizaje DQN  
- `notebooks/figures/rendimiento_por_dia.png` — visitas en/fuera de ventana  
- `notebooks/figures/cumplimiento_heatmap_equipos.png` — heatmap y equipos  
- `notebooks/figures/gantt_dia1.png` — Gantt del itinerario  
- `notebooks/figures/comparacion_ortools_vs_rl.png` — comparación OR-Tools vs RL  
- `notebooks/figures/mapa_solucion_ortools_dia1.png` — mapa OR-Tools día 1  
- `notebooks/figures/mapas_padre_hurtado_dia1.png` — figura combinada del README  

![Mapa de la solución — Día 1](../notebooks/figures/mapa_solucion_dia1.png)

---

## 6. Baseline OR-Tools (calibración formal)

Se formalizó el mismo escenario HHC (CSV semilla 42, 15 pacientes/día, 4 equipos A/B) como **VRPTW de depósito único, multi-viaje, con ventanas blandas** (`notebooks/run_ortools_baseline.py`):

| Elemento | Modelo OR-Tools |
|---|---|
| Vehículos / depósito | 4 equipos; salida/regreso al Hospital Padre Hurtado a las 08:00 |
| Travel time | Idéntico al entorno RL: minutos de red vial OSM (matriz cacheada) |
| Multi-viaje | Capacidad 3 visitas/gira + nodos opcionales de recarga en el depósito |
| Ventanas | Soft upper en `window_end`; espera si llega antes de `window_start` |
| Tipos A/B | `VehicleVar` restringido a equipos compatibles (+ sentinel unperformed) |
| Objetivo del solver | Minimizar travel + penalización por atraso (+ overtime de retorno) |
| Cobertura | Penalización alta por no atender |
| Replay | Misma regla de espera / fin de jornada que el entorno RL |

### Head-to-head (20 días, mismas instancias)

| Métrica | RL (DQN) | OR-Tools |
|---|---|---|
| En ventana | **298 / 300 = 99.3%** | **300 / 300 = 100.0%** |
| Cobertura | 100% | 100% |
| Retornos a mitad de día | 86 | 88 |
| Runtime | política entrenada | ~15 s/día (límite de búsqueda) |
| Objetivo medio | recompensa 3583.34 | 131.7 (travel + soft late) |

OR-Tools gana 0.7 puntos porcentuales en el agregado. En 20/20 días el solver terminó en `ROUTING_SUCCESS` sin reparación. Figuras: `comparacion_ortools_vs_rl.png`, `mapa_solucion_ortools_dia1.png`.

### Caveats de modelado

- **OR optimiza** travel + soft lateness; **RL optimiza** una recompensa shaped.
- El % en ventana OR se mide **rejugando** las rutas con las reglas temporales y de multi-viaje del entorno RL.
- Ventanas **blandas** permiten cobertura completa comparable al RL.
- OSRM entrega tiempos de flujo libre / perfil driving; no hay congestión horaria.
- La demanda (ventanas, tipos, cuidados) sigue siendo **simulada**.
- Un retorno de fin de jornada no ocurre si el equipo no salió del hospital ese día.

![OR-Tools vs RL](../notebooks/figures/comparacion_ortools_vs_rl.png)

![Mapa OR-Tools — Día 1](../notebooks/figures/mapa_solucion_ortools_dia1.png)

---

## 7. Limitaciones y próximos pasos

- Demanda **sintética** sobre geografía real (no pacientes hospitalarios reales).
- Tiempos OSRM sin tráfico dependiente de la hora.
- Evaluación mezcla Q con EDD bajo máscara; Maskable PPO nativo podría simplificar el apilado.
- Calibrar la recompensa RL hacia el objetivo operacional OR (travel + soft late).
- El escenario multi-depósito previo no es comparable 1:1: cambian el hospital de origen, el catchment y la regla de retorno.

**Siguiente madurez sugerida (TRL 3):** validación con demanda semi-real, tráfico horario y métricas clínicas acordadas con stakeholders.
