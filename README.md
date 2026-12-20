# RL-based Hospital-at-Home Route Optimization

This repository contains a proof-of-concept implementation of a Reinforcement Learning (RL) model to optimize daily itineraries for home health care (HHC) teams. The model assigns visits to patients by clinical teams, considering spatial, temporal, and team composition constraints, and aims to maximize the percentage of visits performed within their scheduled time windows.

The current demo uses a **single depot** at **Hospital Padre Hurtado** (San Ramón, Santiago de Chile) and **road-network travel times** (OSRM / OpenStreetMap). Teams may return to the hospital during the day and start a new tour. Street basemaps use high-contrast route and marker colors.

## Mapas — Día 1

![Mapas Hospital Padre Hurtado — Día 1: mapa operativo y solución RL](notebooks/figures/mapas_padre_hurtado_dia1.png)

Day-1 street maps around San Ramón: Hospital Padre Hurtado with patients, then RL routes on the road network, including mid-day returns to the hospital.

## Project Overview

- **Goal:** To create a data-driven tool for automatic and dynamic scheduling of hospital-at-home teams, leveraging RL for realistic, robust, and generalizable route planning.
- **Technology Readiness Level:** TRL 2 — technological formulation / proof-of-concept validated on simulated demand over a real urban road network (see `docs/documento-tecnico-hhc-rl.md`).
- **Main Components:**
    - Custom Gymnasium environment (`RealisticHomeCareEnv`) with road-network travel minutes, multi-trip hospital returns, and action masking at evaluation.
    - Multi-day curriculum DQN training (Stable-Baselines3) in `notebooks/HHC_RL.ipynb` and `notebooks/run_hhc_pipeline.py`.
    - OSRM travel matrices, OSMnx/NetworkX fallback, Folium HTML maps, and static street-map PNG exports.
    - Performance metrics, route/Gantt visualizations, and Excel export.
    - Spanish technical document with Resumen, Solución Propuesta, Prueba conceptual and Algoritmo 1.

## Geographic setting

- **Depot (single):** Hospital Padre Hurtado, Esperanza 2150, San Ramón, Región Metropolitana, Chile (sector Paradero 28 de Santa Rosa).
  - Geocoded with Nominatim / OSM: `-33.5526685, -70.6351376`.
  - Snapped to the drive network: `-33.552771, -70.635543` (39.3 m).
- **Teams:** E1–E4 (types A/B/A/B) all start and return at this hospital.
- **Patients:** 15/day sampled in the catchment around San Ramón and nearby comunas (La Granja, La Pintana norte, La Cisterna, San Joaquín sur, El Bosque oriente), seed 42, snapped to OSM roads.
- **Catchment bbox:** lat [−33.585, −33.508], lon [−70.678, −70.592].
- **Routing:** directed travel **minutes and metres** from the public OSRM API (`router.project-osrm.org`, driving profile). Matrices are cached under `notebooks/data/routing/`. If OSRM is unavailable, the code falls back to a local OSMnx + NetworkX drive graph.

Travel is **not** Euclidean / straight-line. Mean off-diagonal road time in this catchment is about **7–10 minutes**.

## Multi-trip returns

Teams may return to Hospital Padre Hurtado during the day and depart again. The same rules apply in the RL environment and in the OR-Tools baseline:

1. **Reload:** after **3 visits** on the current tour, the team returns to the hospital, reloads for **12 minutes**, then starts a new tour.
2. **Idle wait:** if waiting for the next window would take **at least 40 minutes**, and the detour via the hospital arrives within **8 minutes** of the direct arrival (or the window start), the team waits at the hospital instead of on the street.
3. **End of day:** every team that left the hospital returns after its last visit.

A return is logged with reason `reload`, `idle`, or `end_of_day`. Mid-day returns appear on the solution maps as legs back to the purple hospital marker.

## Features

- Scaled multi-team, multi-patient simulation (**15 patients/day**, 4 teams, 20 days). The scale stays feasible with real urban travel times and a 08:00–18:00 shift.
- Staggered patient windows, care times, and compatibility by team type.
- Window-oriented reward, in-window action masking, and EDD-biased curriculum.
- Street basemap figures (PNG) with high-contrast routes/markers, plus interactive HTML maps.
- Output includes detailed itineraries, return logs, and statistical summaries.

## How to Use

1. **Clone the repository**
    ```bash
    git clone https://github.com/mauricio-herrera/RL-HHC-demo.git
    cd RL-HHC-demo
    ```

2. **Set up your Python environment (recommended: Python 3.8–3.12)**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```

3. **Prepare geography and road matrices (optional; pipelines do this automatically)**
    ```bash
    cd notebooks
    python geo_routing.py
    ```

4. **Train + evaluate (recommended end-to-end script)**
    ```bash
    cd notebooks
    python run_hhc_pipeline.py
    ```
    This runs the full curriculum (~320k timesteps), writes figures under `figures/`, and saves metrics to `data/metrics.json`.

5. **OR-Tools formal baseline (same instances and travel matrix)**
    ```bash
    cd notebooks
    python run_ortools_baseline.py
    ```
    Solves each day as single-depot multi-trip VRP-TW (soft windows), writes `figures/comparacion_ortools_vs_rl.png`, `figures/mapa_solucion_ortools_dia1.png`, and `data/ortools_baseline_metrics.json`.

6. **Or run the Jupyter notebook**
    ```bash
    jupyter lab
    ```
    Open `notebooks/HHC_RL.ipynb`. If `modelo_rl_hhc.zip` already exists it is reused; set `FORCE_RETRAIN=1` to retrain from scratch. Section 6 loads the OR-Tools comparison.

7. **Results**
    - View performance plots directly in the notebook.
    - Committed figures live under `notebooks/figures/` (including RL and OR-Tools Day-1 street maps).
    - Interactive maps: `notebooks/figures/mapa_dia1.html`, `mapa_solucion_dia1.html`, `mapa_solucion_ortools_dia1.html`.
    - Itinerary Excel / metrics / return logs live under `notebooks/data/`.

## File Structure

- `notebooks/HHC_RL.ipynb` — Main notebook (executed outputs included).
- `notebooks/run_hhc_pipeline.py` — End-to-end train/eval/figure pipeline.
- `notebooks/run_ortools_baseline.py` — Formal OR-Tools VRP-TW baseline vs RL.
- `notebooks/geo_routing.py` — Depot geocoding, catchment sampling, OSRM/OSMnx travel matrices, multi-trip rule.
- `notebooks/geo_maps.py` — Street basemap PNGs and Folium HTML maps.
- `notebooks/figures/` — Learning curves, solution maps (RL + OR-Tools), Gantt and compliance plots. Combined Day-1 maps: `mapas_padre_hurtado_dia1.png`.
- `notebooks/data/` — Demand CSV, hospital depot, itineraries, return logs, metrics, routing cache.
- `docs/documento-tecnico-hhc-rl.md` — Documento técnico (español, TRL 2).
- `src/ entorno.py`, `src/entrenamiento.py`, `src/evaluacion.py` — Modular scripts (optional / legacy).
- `requirements.txt` — Python dependencies.
- `.gitignore` — Files/folders ignored by Git.

## Figures (committed)

| Figure | Description |
|---|---|
| [`notebooks/figures/mapas_padre_hurtado_dia1.png`](notebooks/figures/mapas_padre_hurtado_dia1.png) | **Combined Day-1 maps** — operational layout and RL solution on the street network |
| [`notebooks/figures/mapa_solucion_dia1.png`](notebooks/figures/mapa_solucion_dia1.png) | **RL solution map** — hospital depot, road routes, mid-day returns, visit order, arrival time, in/out window |
| [`notebooks/figures/mapa_solucion_dia1.html`](notebooks/figures/mapa_solucion_dia1.html) | Interactive RL Day-1 map (Leaflet / OpenStreetMap) |
| [`notebooks/figures/mapa_dia1.png`](notebooks/figures/mapa_dia1.png) | Operational layout of the hospital depot and patients (Day 1) |
| [`notebooks/figures/mapa_dia1.html`](notebooks/figures/mapa_dia1.html) | Interactive operational map |
| [`notebooks/figures/rutas_dia1.png`](notebooks/figures/rutas_dia1.png) | Same RL solution map exported as route view |
| [`notebooks/figures/gantt_dia1.png`](notebooks/figures/gantt_dia1.png) | Day-1 Gantt itinerary vs time windows |
| [`notebooks/figures/curva_aprendizaje.png`](notebooks/figures/curva_aprendizaje.png) | DQN learning curve |
| [`notebooks/figures/rendimiento_por_dia.png`](notebooks/figures/rendimiento_por_dia.png) | In/out-window visits and reward by day |
| [`notebooks/figures/cumplimiento_heatmap_equipos.png`](notebooks/figures/cumplimiento_heatmap_equipos.png) | Compliance heatmap and per-team breakdown |
| [`notebooks/figures/comparacion_ortools_vs_rl.png`](notebooks/figures/comparacion_ortools_vs_rl.png) | **OR-Tools vs RL** in-window visits by day |
| [`notebooks/figures/mapa_solucion_ortools_dia1.png`](notebooks/figures/mapa_solucion_ortools_dia1.png) | OR-Tools Day-1 solution map on the street network |
| [`notebooks/figures/mapa_solucion_ortools_dia1.html`](notebooks/figures/mapa_solucion_ortools_dia1.html) | Interactive OR-Tools Day-1 map |
| [`notebooks/figures/ortools_runtime_objective.png`](notebooks/figures/ortools_runtime_objective.png) | OR-Tools runtime and objective by day |

![Mapa operativo — Día 1](notebooks/figures/mapa_dia1.png)

![Mapa de la solución RL — Día 1](notebooks/figures/mapa_solucion_dia1.png)

![Mapa OR-Tools — Día 1](notebooks/figures/mapa_solucion_ortools_dia1.png)

![OR-Tools vs RL](notebooks/figures/comparacion_ortools_vs_rl.png)

## Requirements

- Python 3.8+
- `gymnasium`, `stable-baselines3`, `ortools`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl`, `folium`, `contextily`, `osmnx`, `networkx`, `requests`
- See `requirements.txt` for full details.

## Results

Same instances: 20 simulated days, seed 42, Hospital Padre Hurtado depot, San Ramón road-network travel matrix, multi-trip returns.

| Metric | RL (DQN) | OR-Tools VRP-TW |
|---|---|---|
| Patients / day | **15 / 15** | **15 / 15** |
| Teams | **4** | **4** |
| Coverage | **100%** (300/300) | **100%** (300/300) |
| In-window visits | **298 / 300 = 99.3%** | **300 / 300 = 100.0%** |
| Mean episode reward | **3583.34** | n/a (routing obj. mean 131.7) |
| Mid-day hospital returns | **86** (24 reload + 62 idle) | **88** (23 reload + 65 idle) |
| End-of-day returns | **79** | **78** |
| Mean solver runtime | n/a (trained policy) | **~15 s/day** |

RL missed the window on day 2 and day 11 (14/15). End-of-day returns are below 80 because on some days one team never left the hospital. See `docs/documento-tecnico-hhc-rl.md` and `notebooks/data/ortools_baseline_metrics.json`.

**Modeling caveat:** OR-Tools minimizes travel + soft lateness; RL maximizes a shaped reward (in-window bonuses and travel/late/wait/overtime penalties). In-window % for OR-Tools is measured by replaying routes with the RL timing and multi-trip rules.

## Future Work

- Integrate real hospital demand (still simulated here) for advanced validation.
- Add time-dependent traffic instead of free-flow OSRM speeds.
- Develop a web platform and mobile app for team access.
- Allow online retraining and scenario simulation for dispatchers.
- Align the RL reward more tightly with the OR-Tools operational objective.

## License

This project is released under the MIT License.

## Contact

For questions, please contact [M. Herrera](mailto:mherrera@udd.cl).
