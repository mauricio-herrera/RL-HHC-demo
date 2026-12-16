# Documento técnico — Optimización de rutas HHC con Aprendizaje por Refuerzo

**Proyecto:** RL-HHC-demo  
**Nivel de madurez:** TRL 2 (formulación tecnológica / prueba de concepto validada en simulación)  
**Artefacto principal:** `notebooks/HHC_RL.ipynb`  
**Algoritmo:** DQN (Deep Q-Network) con curriculum y enmascarado de acciones  

---

## 1. Resumen

Este documento describe una prueba de concepto para la **asignación automática de visitas domiciliarias** a equipos clínicos de hospitalización a domicilio (HHC / Hospital-at-Home). El objetivo es maximizar el porcentaje de visitas realizadas **dentro de la ventana horaria** del paciente, respetando:

- compatibilidad de **tipo de equipo** (A/B),
- tiempos de traslado y de atención,
- jornada laboral (retorno a base),
- cobertura completa de la demanda diaria.

Se implementó un entorno Gymnasium (`RealisticHomeCareEnv`), un agente **DQN** (Stable-Baselines3) entrenado con **curriculum multi-día**, observación enriquecida y evaluación con **máscara de acciones válidas**. Los resultados se reproducen en el cuaderno `HHC_RL.ipynb` (salidas guardadas) y en las figuras de `notebooks/figures/`.

### Resultados clave (evaluación determinista, 20 días)

| Métrica | Valor |
|---|---|
| Pacientes atendidos / día | **8 / 8** (cobertura completa en todos los días) |
| Visitas en ventana horaria | **77 / 160 = 48.1%** |
| Recompensa promedio por episodio | **-4647.14** |
| Equipos / pacientes / días | 3 / 8 / 20 |

La recompensa media es negativa porque el diseño penaliza retrasos, overtime y traslados; aun así el agente **atiende toda la demanda diaria** y logra ~48% de cumplimiento de ventana en simulación controlada (semilla 42).

---

## 2. Solución Propuesta

### 2.1 Planteamiento

Cada día se dispone de un conjunto fijo de pacientes con ubicación, ventana horaria `[inicio, fin]`, tiempo de atención estimado y tipo de equipo requerido. Tres equipos parten desde bases fijas a las 08:00. Una **acción** consiste en asignar un paciente aún no atendido a un equipo compatible; el entorno actualiza posición, reloj del equipo e itinerario.

### 2.2 Componentes

1. **Simulación de datos** (`simular_pacientes`): escenario reproducible de 20 días × 8 pacientes.
2. **Entorno RL** (`RealisticHomeCareEnv`):
   - Observación enriquecida: lat/lon/tiempo/**tipo** por equipo; lat/lon/atendido/ventana/cuidado/**tipo requerido** por paciente.
   - Recompensa: bonus por visita (+50), por ventana (+80) y por día completo (+100); penalizaciones por viaje, retraso, espera, overtime y acciones inválidas.
3. **Entrenamiento**:
   - **Fase 1 (curriculum):** 60 000 timesteps solo sobre el día 1.
   - **Fase 2:** 140 000 timesteps sobre todos los días (`MultiDayHomeCareEnv`).
   - `ValidActionWrapper` para mejorar la exploración.
   - Red MLP `[256, 256]`, DQN con buffer 150 000.
4. **Evaluación**: predicción determinista eligiendo \(\arg\max_a Q(s,a)\) **solo entre acciones válidas** (paciente libre + tipo compatible).
5. **Visualización**: mapa operativo, **mapa de la solución** (rutas dirigidas, orden de visita, hora y cumplimiento de ventana), curva de aprendizaje, barras de cumplimiento, heatmap, Gantt e itinerarios por equipo; exportación Excel.

### 2.3 Madurez (TRL 2)

En este estado el trabajo corresponde a **TRL 2**: la formulación tecnológica está definida, el entorno y el algoritmo están implementados, y se demostró viabilidad en **datos simulados** (no aún con datos clínicos reales ni despliegue operativo). El cuaderno y este documento consolidan la prueba conceptual reproducible.

---

## 3. Prueba conceptual

### 3.1 Hipótesis

Un agente DQN, con observación que incluye tipos de equipo/paciente y entrenamiento curricular multi-día, puede **cubrir la demanda diaria** y mejorar el cumplimiento de ventanas respecto a una política naíf, en un escenario sintético controlado.

### 3.2 Protocolo

1. Fijar semilla global `GLOBAL_SEED = 42`.
2. Generar 20 días de demanda (8 pacientes/día, 3 equipos).
3. Entrenar DQN (200 000 timesteps totales, curriculum 60k + 140k).
4. Evaluar de forma determinista con enmascarado de Q-values en los 20 días.
5. Registrar: visitas realizadas, visitas en ventana, recompensa por episodio, itinerarios.

### 3.3 Evidencia observada

- **Cobertura:** 8 pacientes atendidos en cada uno de los 20 días.
- **Ventana horaria:** 77 de 160 visitas dentro de ventana (**48.1%**).
- **Itinerarios:** se generan Gantt y el mapa geográfico de la solución (día 1) y se exporta `itinerario_rl_hhc.xlsx`.
- **Mapa de la solución:** `notebooks/figures/mapa_solucion_dia1.png` muestra bases, rutas con flechas, orden de visitas, hora de llegada y visitas en/fuera de ventana.
- **Aprendizaje:** curva de recompensa episódica con media móvil documentada en `notebooks/figures/curva_aprendizaje.png`.

La prueba conceptual se considera **satisfecha a nivel TRL 2**: el sistema aprende una política operativa completa (cubre la demanda) bajo restricciones realistas simplificadas. Mejorar el % en ventana y la recompensa (p. ej. Maskable PPO, datos reales, baseline OR-Tools) es trabajo de etapas posteriores (TRL 3–4+).

---

## 4. Algoritmo 1 — Entrenamiento y evaluación DQN-HHC

```text
Algoritmo 1: DQN-HHC con curriculum y máscara de acciones
Entrada: datos D (días 1..N), equipos E, semilla s, T1, T2
Salida:  política π_θ, métricas M

1:  Inicializar entorno env₁ ← MultiDay(D, días={1}) + ValidActionWrapper
2:  Inicializar DQN con política MLP θ, buffer B, ε-greedy
3:  Para t ← 1 .. T1:                          ▷ Fase curriculum
4:      a ← ε-greedy(π_θ(s))  (redirigir si inválida)
5:      s', r, done ← env₁.step(a); almacenar en B; actualizar θ
6:  env₂ ← MultiDay(D, días={1..N}) + ValidActionWrapper
7:  Para t ← 1 .. T2:                          ▷ Fase multi-día
8:      a ← ε-greedy(π_θ(s)); s', r, done ← env₂.step(a)
9:      almacenar en B; actualizar θ
10: Para cada día d ∈ {1..N}:                  ▷ Evaluación
11:     Reset env_d; R ← 0; itinerario ← ∅
12:     Mientras no terminado:
13:         Obtener máscara m de acciones válidas
14:         a* ← argmax_{a: m[a]=1} Q_θ(s, a)
15:         s, r, done ← env_d.step(a*); R ← R + r
16:     Registrar visitas, cumplimiento de ventana y R en M
17: Retornar π_θ, M
```

### 4.1 Parámetros usados en la demo

| Parámetro | Valor |
|---|---|
| Timesteps totales | 200 000 (60 000 + 140 000) |
| `buffer_size` | 150 000 |
| `batch_size` | 128 |
| `gamma` | 0.99 |
| `learning_rate` | 5e-4 |
| `exploration_fraction` | 0.4 |
| `net_arch` | [256, 256] |
| Semilla | 42 |

---

## 5. Resultados de evaluación (salida del cuaderno)

### Resumen de Cumplimiento por Día

```
 dia  recompensa_total  visitas_cumplidas_ventana  total_visitas_realizadas  pacientes_atendidos_final  total_pacientes_dia
   1          -4937.05                          4                         8                          8                    8
   2           -903.55                          6                         8                          8                    8
   3          -1929.20                          6                         8                          8                    8
   4          -2956.95                          3                         8                          8                    8
   5          -9631.25                          3                         8                          8                    8
   6          -3133.55                          4                         8                          8                    8
   7          -4052.70                          4                         8                          8                    8
   8         -10606.15                          2                         8                          8                    8
   9          -4141.90                          4                         8                          8                    8
  10          -5424.35                          4                         8                          8                    8
  11          -6451.90                          3                         8                          8                    8
  12          -3656.00                          4                         8                          8                    8
  13          -3413.15                          3                         8                          8                    8
  14          -1460.35                          4                         8                          8                    8
  15          -1845.45                          6                         8                          8                    8
  16         -10842.45                          3                         8                          8                    8
  17          -4708.80                          4                         8                          8                    8
  18          -3100.75                          1                         8                          8                    8
  19          -6426.45                          5                         8                          8                    8
  20          -3320.75                          4                         8                          8                    8
```

### Métricas agregadas

- **Promedio general de visitas en ventana horaria:** 77 / 160 = **48.1%**
- **Recompensa promedio por episodio:** **-4647.14**

### Figuras asociadas

- `notebooks/figures/mapa_solucion_dia1.png` — **mapa de la solución** (rutas, orden, hora, ventanas)  
- `notebooks/figures/mapa_dia1.png` — mapa operativo (bases y pacientes) día 1  
- `notebooks/figures/rutas_dia1.png` — misma vista de solución / rutas por equipo  
- `notebooks/figures/curva_aprendizaje.png` — aprendizaje DQN  
- `notebooks/figures/rendimiento_por_dia.png` — visitas en/fuera de ventana  
- `notebooks/figures/cumplimiento_heatmap_equipos.png` — heatmap y equipos  
- `notebooks/figures/gantt_dia1.png` — Gantt del itinerario  

![Mapa de la solución — Día 1](../notebooks/figures/mapa_solucion_dia1.png)

---

## 6. Limitaciones y próximos pasos

- Escenario **sintético** (no datos hospitalarios reales).
- DQN + máscara post-hoc; Maskable PPO podría mejorar cumplimiento de ventana.
- La recompensa aún no está calibrada contra un baseline de investigación de operaciones (OR-Tools / heurísticas).
- Escalamiento a flotas y geografías reales, más latencia/trafico urbano.

**Siguiente madurez sugerida (TRL 3):** validación analítica/experimental con datos semi-reales, baseline OR y métricas clínicas acordadas con stakeholders.
