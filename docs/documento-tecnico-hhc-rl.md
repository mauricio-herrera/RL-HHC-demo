# Documento técnico — Optimización de rutas HHC con Aprendizaje por Refuerzo

**Proyecto:** RL-HHC-demo  
**Nivel de madurez:** TRL 2 (formulación tecnológica / prueba de concepto)  
**Artefacto principal:** `notebooks/HHC_RL.ipynb` (+ pipeline `notebooks/run_hhc_pipeline.py`)  
**Algoritmo:** DQN (Deep Q-Network) con curriculum 3 fases, máscara in-window y sesgo EDD  
**Geografía:** Santiago de Chile — ruteo sobre red vial OSM  

---

## 1. Resumen

Este documento describe una prueba de concepto para la **asignación automática de visitas domiciliarias** a equipos clínicos de hospitalización a domicilio (HHC / Hospital-at-Home). El objetivo es maximizar el porcentaje de visitas realizadas **dentro de la ventana horaria** del paciente, respetando:

- compatibilidad de **tipo de equipo** (A/B),
- tiempos de traslado **por calles** y de atención,
- jornada laboral (retorno a base),
- cobertura completa de la demanda diaria.

Se implementó un entorno Gymnasium (`RealisticHomeCareEnv`), un agente **DQN** (Stable-Baselines3) entrenado con **curriculum multi-día**, observación enriquecida, **máscara de acciones in-window**, sesgo de exploración tipo **earliest-deadline (EDD)** y evaluación con mezcla Q + ranking EDD. El escenario usa coordenadas reales en Santiago y una matriz de tiempos de la red vial (OSRM). Los resultados se reproducen en el cuaderno `HHC_RL.ipynb`, el script `run_hhc_pipeline.py` y las figuras de `notebooks/figures/`.

### Resultados clave (evaluación, 20 días, semilla 42, misma matriz vial)

| Métrica | RL (DQN) | OR-Tools VRP-TW | Escenario sintético previo |
|---|---|---|---|
| Pacientes / día | **15 / 15** | **15 / 15** | 15 / 15 |
| Equipos | **4** | **4** | 4 |
| Cobertura | **100%** | **100%** | 100% |
| Visitas en ventana horaria | **297 / 300 = 99.0%** | **300 / 300 = 100.0%** | 193 / 300 = 64.3% |
| Recompensa promedio por episodio | **3577.69** | n/a | −4600.04 |
| Runtime medio | política entrenada | **~15 s/día** | ~15 s/día |

La escala **15 pacientes/día, 4 equipos, 20 días se mantiene**: en este catchment urbano los traslados por calle promedian ~9–12 min, compatibles con la jornada 08:00–18:00. El % en ventana sube respecto del mapa sintético 0–10 porque aquel modelo inflaba el tiempo de viaje (`‖Δpos‖·10·5`).

---

## 2. Solución Propuesta

### 2.1 Planteamiento

Cada día hay 15 pacientes con ubicación real, ventana `[inicio, fin]`, tiempo de atención y tipo de equipo. Cuatro equipos parten a las 08:00 desde bases hospitalarias. Una **acción** asigna un paciente aún no atendido a un equipo compatible; el entorno actualiza posición, reloj e itinerario usando **minutos de la red vial**.

### 2.2 Geografía y ruteo real

**Área documentada:** Santiago de Chile — Santiago Centro y comunas aledañas (Santiago, Providencia, Independencia, Recoleta, Ñuñoa, Estación Central). Bounding box aproximado: lat [−33.475, −33.405], lon [−70.695, −70.590].

**Bases (Nominatim / OSM, luego snap a la red drive):**

| Equipo | Tipo | Hospital |
|---|---|---|
| E1 | A | Hospital Clínico de la Universidad de Chile Dr. José Joaquín Aguirre |
| E2 | B | Hospital del Salvador |
| E3 | A | Hospital San Juan de Dios |
| E4 | B | Hospital Clínico Universidad Católica |

Los pacientes se muestrean en el bounding box (semilla 42) y se ajustan al nodo/vía OSM más cercana. Coordenadas en `notebooks/data/simulated_hhc_data.csv` y `teams_info.csv`.

**Motor de ruteo (orden):**

1. Caché local `notebooks/data/routing/` (matrices dirigidas día a día).
2. API pública **OSRM** `https://router.project-osrm.org` perfil `driving` (tiempos y distancias de calle).
3. Si la API no está disponible: grafo local **OSMnx + NetworkX** (`drive`) y caminos mínimos; el backend queda registrado en `routing_meta.json`.

En esta corrida el backend fue **OSRM**. Los tiempos del entorno RL y de OR-Tools salen de la **misma matriz**; no se usa distancia euclídea.

### 2.3 Componentes

1. **Simulación de datos** (`geo_routing.simular_pacientes`): 20 días × **15 pacientes**, ventanas **escalonadas** (3–4 h).
2. **Entorno RL** (`RealisticHomeCareEnv`):
   - Observación: lat/lon **normalizados** a [0, 10] sobre el catchment; tiempo y tipo por equipo; atributos del paciente.
   - Viaje: lookup de minutos OSRM/OSM entre `BASE:Ek` y `patient_id` (matriz asimétrica).
   - Recompensa: bonus visita (+35), ventana (+180), holgura, cierre del día; penalizaciones por viaje, retraso, espera, overtime e inválidas.
3. **Entrenamiento** (`run_hhc_pipeline.py` / cuaderno): curriculum 3 fases, **320 000** timesteps, `ValidActionWrapper`, MLP `[256, 256]`.
4. **Evaluación**: mezcla Q + EDD entre acciones in-window factibles.
5. **Visualización**: basemap de calles (PNG), mapas Folium HTML, Gantt, heatmap; Excel en `notebooks/data/`.

### 2.4 Madurez (TRL 2)

El trabajo sigue en **TRL 2**: formulación e implementación demostradas con **demanda simulada** sobre una geografía y red vial reales. No hay aún demanda clínica hospitalaria real ni tráfico horario.

---

## 3. Prueba conceptual

### 3.1 Hipótesis

Un agente DQN, con la misma arquitectura de curriculum/máscara/EDD, puede cubrir la demanda diaria (15 pacientes, 4 equipos) cuando las ubicaciones y los tiempos de viaje provienen de una ciudad y red vial reales.

### 3.2 Protocolo

1. Fijar semilla global `GLOBAL_SEED = 42`.
2. Geocodificar bases, muestrear/snap pacientes, cachear matrices OSRM.
3. Entrenar DQN (320 000 timesteps, curriculum 3 fases) con la nueva matriz de viaje.
4. Evaluar con máscara in-window + mezcla Q/EDD.
5. Resolver las mismas instancias con OR-Tools VRP-TW y la misma matriz.
6. Registrar cobertura, % en ventana, recompensa y mapas.

### 3.3 Evidencia observada

- **Cobertura:** 15/15 pacientes en cada uno de los 20 días (RL y OR-Tools).
- **Ventana horaria RL:** 297 / 300 (**99.0%**). Días 12, 15 y 18: 14/15.
- **Ventana horaria OR-Tools:** 300 / 300 (**100.0%**).
- **Recompensa media RL:** **3577.69** (pasa a positiva al bajar los tiempos de viaje urbanos).
- **Mapas:** `notebooks/figures/mapa_solucion_dia1.png` y HTML interactivo.

La prueba conceptual se considera **satisfecha a nivel TRL 2** con ruteo real.

---

## 4. Algoritmo 1 — Entrenamiento y evaluación DQN-HHC

```text
Algoritmo 1: DQN-HHC con curriculum, máscara in-window y sesgo EDD
Entrada: datos D (días 1..N) con coords reales, matrices de viaje T_d, equipos E, semilla s, T1, T2, T3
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
15:         s, r ← step(a*); acumular métricas   ▷ step usa T_d, no Euclid
16: Retornar π_θ, M
```

### 4.1 Parámetros usados en la demo

| Parámetro | Valor |
|---|---|
| Pacientes / equipos / días | 15 / 4 / 20 |
| Ciudad | Santiago de Chile |
| Travel | minutos red OSM (OSRM; fallback OSMnx) |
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
 dia  recompensa_total  visitas_cumplidas_ventana  total_visitas_realizadas  pacientes_atendidos_final  total_pacientes_dia
   1          3630.24                         15                        15                         15                   15
   2          3622.97                         15                        15                         15                   15
   3          3623.80                         15                        15                         15                   15
   4          3625.36                         15                        15                         15                   15
   5          3628.40                         15                        15                         15                   15
   6          3626.30                         15                        15                         15                   15
   7          3614.44                         15                        15                         15                   15
   8          3626.56                         15                        15                         15                   15
   9          3627.24                         15                        15                         15                   15
  10          3636.32                         15                        15                         15                   15
  11          3631.38                         15                        15                         15                   15
  12          3379.67                         14                        15                         15                   15
  13          3626.14                         15                        15                         15                   15
  14          3628.08                         15                        15                         15                   15
  15          3151.22                         14                        15                         15                   15
  16          3614.06                         15                        15                         15                   15
  17          3622.48                         15                        15                         15                   15
  18          3379.30                         14                        15                         15                   15
  19          3630.00                         15                        15                         15                   15
  20          3629.74                         15                        15                         15                   15
```

### Métricas agregadas

- **RL en ventana:** 297 / 300 = **99.0%**
- **RL cobertura:** 15.0 / 15 (**100%**)
- **RL recompensa promedio:** **3577.69**
- **OR-Tools en ventana:** 300 / 300 = **100.0%**
- **OR-Tools cobertura:** **100%**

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

![Mapa de la solución — Día 1](../notebooks/figures/mapa_solucion_dia1.png)

---

## 6. Baseline OR-Tools (calibración formal)

Se formalizó el mismo escenario HHC en Santiago (CSV semilla 42, 15 pacientes/día, 4 equipos A/B) como **VRPTW multi-depósito con ventanas blandas** (`notebooks/run_ortools_baseline.py`):

| Elemento | Modelo OR-Tools |
|---|---|
| Vehículos / depósitos | 4 equipos; salida/regreso a su hospital a las 08:00 |
| Travel time | Idéntico al entorno RL: minutos de red vial OSM (matriz cacheada) |
| Ventanas | Soft upper en `window_end`; espera si llega antes de `window_start` |
| Tipos A/B | `VehicleVar` restringido a equipos compatibles (+ sentinel unperformed) |
| Objetivo del solver | Minimizar travel + penalización por atraso (+ overtime de retorno) |
| Cobertura | Penalización alta por no atender |

### Head-to-head (20 días, mismas instancias)

| Métrica | RL (DQN) | OR-Tools |
|---|---|---|
| En ventana | **297 / 300 = 99.0%** | **300 / 300 = 100.0%** |
| Cobertura | 100% | 100% |
| Runtime | política entrenada | ~15 s/día (límite de búsqueda) |
| Objetivo medio | recompensa 3577.69 | 126.3 (travel + soft late) |

OR-Tools gana 1.0 punto porcentual en el agregado. En 20/20 días el solver terminó en `ROUTING_SUCCESS` sin reparación. Figuras: `comparacion_ortools_vs_rl.png`, `mapa_solucion_ortools_dia1.png`.

### Caveats de modelado

- **OR optimiza** travel + soft lateness; **RL optimiza** una recompensa shaped.
- El % en ventana OR se mide **rejugando** las rutas con las reglas temporales del entorno RL.
- Ventanas **blandas** permiten cobertura completa comparable al RL.
- OSRM entrega tiempos de flujo libre / perfil driving; no hay congestión horaria.
- La demanda (ventanas, tipos, cuidados) sigue siendo **simulada**.

![OR-Tools vs RL](../notebooks/figures/comparacion_ortools_vs_rl.png)

![Mapa OR-Tools — Día 1](../notebooks/figures/mapa_solucion_ortools_dia1.png)

---

## 7. Limitaciones y próximos pasos

- Demanda **sintética** sobre geografía real (no pacientes hospitalarios reales).
- Tiempos OSRM sin tráfico dependiente de la hora.
- Evaluación mezcla Q con EDD bajo máscara; Maskable PPO nativo podría simplificar el apilado.
- Calibrar la recompensa RL hacia el objetivo operacional OR (travel + soft late).
- El mapa sintético previo no es comparable 1:1: cambian coordenadas y el modelo de viaje.

**Siguiente madurez sugerida (TRL 3):** validación con demanda semi-real, tráfico horario y métricas clínicas acordadas con stakeholders.
