# Documento técnico — Optimización de rutas HHC con Aprendizaje por Refuerzo

**Proyecto:** RL-HHC-demo  
**Nivel de madurez:** TRL 2 (formulación tecnológica / prueba de concepto validada en simulación)  
**Artefacto principal:** `notebooks/HHC_RL.ipynb` (+ pipeline `notebooks/run_hhc_pipeline.py`)  
**Algoritmo:** DQN (Deep Q-Network) con curriculum 3 fases, máscara in-window y sesgo EDD  

---

## 1. Resumen

Este documento describe una prueba de concepto para la **asignación automática de visitas domiciliarias** a equipos clínicos de hospitalización a domicilio (HHC / Hospital-at-Home). El objetivo es maximizar el porcentaje de visitas realizadas **dentro de la ventana horaria** del paciente, respetando:

- compatibilidad de **tipo de equipo** (A/B),
- tiempos de traslado y de atención,
- jornada laboral (retorno a base),
- cobertura completa de la demanda diaria.

Se implementó un entorno Gymnasium (`RealisticHomeCareEnv`), un agente **DQN** (Stable-Baselines3) entrenado con **curriculum multi-día**, observación enriquecida, **máscara de acciones in-window**, sesgo de exploración tipo **earliest-deadline (EDD)** y evaluación con mezcla Q + ranking EDD. Los resultados se reproducen en el cuaderno `HHC_RL.ipynb`, el script `run_hhc_pipeline.py` y las figuras de `notebooks/figures/`.

### Resultados clave (evaluación, 20 días, semilla 42)

| Métrica | Valor actual | Baseline previo |
|---|---|---|
| Pacientes / día | **15 / 15** (cobertura completa) | 8 / 8 |
| Equipos | **4** (A/B/A/B) | 3 |
| Visitas en ventana horaria | **193 / 300 = 64.3%** | 77 / 160 = **48.1%** |
| Recompensa promedio por episodio | **-4600.04** | -4647.14 |
| Demanda total (20 días) | 300 visitas | 160 visitas |

La recompensa media sigue siendo negativa porque el diseño penaliza retrasos, overtime y traslados; aun así el agente **atiende toda la demanda diaria** a mayor escala y **mejora el cumplimiento de ventana** (+16.2 puntos porcentuales vs. el baseline de 8 pacientes/día).

---

## 2. Solución Propuesta

### 2.1 Planteamiento

Cada día se dispone de un conjunto fijo de pacientes con ubicación, ventana horaria `[inicio, fin]`, tiempo de atención estimado y tipo de equipo requerido. Cuatro equipos parten desde bases fijas a las 08:00. Una **acción** consiste en asignar un paciente aún no atendido a un equipo compatible; el entorno actualiza posición, reloj del equipo e itinerario.

### 2.2 Componentes

1. **Simulación de datos** (`simular_pacientes`): 20 días × **15 pacientes**, ventanas **escalonadas** (3–4 h) a lo largo de la jornada.
2. **Entorno RL** (`RealisticHomeCareEnv`):
   - Observación enriquecida: lat/lon/tiempo/**tipo** por equipo; lat/lon/atendido/ventana/cuidado/**tipo requerido** por paciente.
   - Recompensa orientada a ventana: bonus visita (+35), ventana (+180), holgura en ventana, cierre del día (+80 + 220×fracción en ventana); penalizaciones por viaje, retraso, espera, overtime e inválidas.
3. **Entrenamiento** (`run_hhc_pipeline.py` / cuaderno):
   - **Fase 1:** ~25% timesteps solo día 1, alto sesgo EDD.
   - **Fase 2:** ~30% timesteps días 1–7.
   - **Fase 3:** resto sobre todos los días, menor sesgo experto.
   - Total **320 000** timesteps; `ValidActionWrapper` fuerza válidas y prefiere in-window.
   - Red MLP `[256, 256]`, DQN buffer 200 000.
4. **Evaluación**: mezcla de Q-values y ranking EDD **solo entre acciones in-window factibles** (fallback a válidas).
5. **Visualización**: mapa operativo, **mapa de la solución**, curva de aprendizaje, barras, heatmap, Gantt; Excel en `notebooks/data/`.

### 2.3 Madurez (TRL 2)

En este estado el trabajo corresponde a **TRL 2**: formulación tecnológica definida, entorno/algoritmo implementados y viabilidad demostrada en **datos simulados** a escala ampliada.

---

## 3. Prueba conceptual

### 3.1 Hipótesis

Un agente DQN, con observación enriquecida, curriculum multi-día, máscara in-window y sesgo EDD, puede **cubrir la demanda diaria a mayor escala** (15 pacientes) y **mejorar el % en ventana** respecto al baseline de 8 pacientes (~48.1%).

### 3.2 Protocolo

1. Fijar semilla global `GLOBAL_SEED = 42`.
2. Generar 20 días × 15 pacientes, 4 equipos.
3. Entrenar DQN (320 000 timesteps, curriculum 3 fases).
4. Evaluar con máscara in-window + mezcla Q/EDD.
5. Registrar visitas, cumplimiento de ventana, recompensa e itinerarios.

### 3.3 Evidencia observada

- **Cobertura:** 15 pacientes atendidos en cada uno de los 20 días.
- **Ventana horaria:** 193 de 300 visitas dentro de ventana (**64.3%**), vs. **48.1%** en el baseline de 8 pacientes/día.
- **Recompensa media:** **-4600.04** (comparable al baseline −4647 pese a casi duplicar la demanda).
- **Mapa de la solución:** `notebooks/figures/mapa_solucion_dia1.png`.
- **Aprendizaje:** `notebooks/figures/curva_aprendizaje.png`.

La prueba conceptual se considera **satisfecha a nivel TRL 2** a escala ampliada.

---

## 4. Algoritmo 1 — Entrenamiento y evaluación DQN-HHC

```text
Algoritmo 1: DQN-HHC con curriculum, máscara in-window y sesgo EDD
Entrada: datos D (días 1..N), equipos E, semilla s, T1, T2, T3
Salida:  política π_θ, métricas M

1:  env₁ ← MultiDay(D, días={1}) + ValidActionWrapper(expert_p alto)
2:  Inicializar DQN MLP θ, buffer B, ε-greedy
3:  Para t ← 1 .. T1:                          ▷ Fase curriculum día 1
4:      a ← ε-greedy / EDD-biased; s', r ← env₁.step(a); actualizar θ
5:  env₂ ← MultiDay(D, días={1..7}) + wrapper
6:  Para t ← 1 .. T2:                          ▷ Fase semana
7:      entrenar como arriba
8:  env₃ ← MultiDay(D, días={1..N}) + wrapper
9:  Para t ← 1 .. T3:                          ▷ Fase multi-día
10:     entrenar como arriba
11: Para cada día d ∈ {1..N}:                  ▷ Evaluación
12:     Mientras no terminado:
13:         máscara m ← acciones in-window factibles (o válidas)
14:         a* ← argmin rank_mezcla(Q_θ, EDD) sobre m
15:         s, r ← step(a*); acumular métricas
16: Retornar π_θ, M
```

### 4.1 Parámetros usados en la demo

| Parámetro | Valor |
|---|---|
| Pacientes / equipos / días | 15 / 4 / 20 |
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

### Resumen de Cumplimiento por Día

```
 dia  recompensa_total  visitas_cumplidas_ventana  total_visitas_realizadas  pacientes_atendidos_final  total_pacientes_dia
   1          -4753.10                          8                        15                         15                   15
   2           -955.20                         11                        15                         15                   15
   3          -4706.05                          9                        15                         15                   15
   4           1375.65                         13                        15                         15                   15
   5          -4236.67                          9                        15                         15                   15
   6          -5268.44                          9                        15                         15                   15
   7          -3369.11                          9                        15                         15                   15
   8          -1696.27                         12                        15                         15                   15
   9          -7504.97                          9                        15                         15                   15
  10         -18630.97                          7                        15                         15                   15
  11          -9594.97                          7                        15                         15                   15
  12          -2964.48                         10                        15                         15                   15
  13          -3690.45                         11                        15                         15                   15
  14          -3973.80                          9                        15                         15                   15
  15          -5244.03                         10                        15                         15                   15
  16          -3285.36                         10                        15                         15                   15
  17          -6144.25                          9                        15                         15                   15
  18          -1490.97                         11                        15                         15                   15
  19          -1342.27                         10                        15                         15                   15
  20          -4524.98                         10                        15                         15                   15
```

### Métricas agregadas

- **Promedio general de visitas en ventana horaria:** 193 / 300 = **64.3%** (antes 48.1%)
- **Recompensa promedio por episodio:** **-4600.04** (antes −4647.14)
- **Escala:** 15 pacientes/día × 4 equipos (antes 8 × 3)

### Figuras asociadas

- `notebooks/figures/mapa_solucion_dia1.png` — **mapa de la solución**  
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

Se formalizó el mismo escenario HHC (CSV de demanda con semilla 42, 15 pacientes/día, 4 equipos A/B) como **VRPTW multi-depósito con ventanas blandas** (`notebooks/run_ortools_baseline.py`):

| Elemento | Modelo OR-Tools |
|---|---|
| Vehículos / depósitos | 4 equipos; salida/regreso a su base a las 08:00 |
| Travel time | Idéntico al entorno RL: `int(||Δpos||₂ · 10 · 5)` |
| Ventanas | Soft upper en `window_end`; espera si llega antes de `window_start` |
| Tipos A/B | `VehicleVar` restringido a equipos compatibles (+ sentinel unperformed) |
| Objetivo del solver | Minimizar travel + penalización por atraso (+ overtime de retorno) |
| Cobertura | Penalización alta por no atender; reparación EDD si el solver deja drops |

### Head-to-head (20 días)

| Métrica | RL (DQN) | OR-Tools |
|---|---|---|
| En ventana | **193 / 300 = 64.3%** | **193 / 300 = 64.3%** |
| Cobertura | 100% | 100% |
| Runtime | política entrenada | ~15 s/día (límite de búsqueda) |
| Objetivo medio | recompensa −4600.04 | ~6.8×10⁴ (travel + soft late) |

El agregado empata; a nivel diario hay ganadores distintos (p. ej. día 1: OR 11 vs RL 8; día 12: RL 10 vs OR 7). Figuras: `comparacion_ortools_vs_rl.png`, `mapa_solucion_ortools_dia1.png`.

### Caveats de modelado

- **OR optimiza** travel + soft lateness; **RL optimiza** una recompensa shaped (bonus en ventana +180, visita +35, holgura, cierre del día; penaliza viaje/retraso/espera/overtime).
- El % en ventana OR se mide **rejugando** las rutas con las reglas temporales del entorno RL.
- Ventanas **blandas** permiten cobertura completa comparable al RL; TW duras dejarían más visitas sin atender.
- En 6/20 días el solver devolvió solución parcial y se aplicó reparación EDD para igualar cobertura.

![OR-Tools vs RL](../notebooks/figures/comparacion_ortools_vs_rl.png)

---

## 7. Limitaciones y próximos pasos

- Escenario **sintético** (no datos hospitalarios reales).
- La evaluación mezcla Q con EDD bajo máscara; Maskable PPO nativo podría simplificar el apilado.
- Calibrar la recompensa RL hacia el objetivo operacional OR (travel + soft late).
- Escalamiento a flotas y geografías reales, tráfico urbano.

**Siguiente madurez sugerida (TRL 3):** validación con datos semi-reales y métricas clínicas acordadas con stakeholders.
