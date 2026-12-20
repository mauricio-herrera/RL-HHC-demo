# RL-based Hospital-at-Home Route Optimization

This repository contains a proof-of-concept implementation of a Reinforcement Learning (RL) model to optimize daily itineraries for home health care (HHC) teams. The model assigns visits to patients by clinical teams, considering spatial, temporal, and team composition constraints, and aims to maximize the percentage of visits performed within their scheduled time windows.

The current demo uses a **real geographic setting in Santiago de Chile** and **road-network travel times** (OSRM / OpenStreetMap), with street basemaps for depots, patients, and routes.

## Mapas — Día 1

![Mapas de Santiago — Día 1: mapa operativo y solución RL](notebooks/figures/mapas_santiago_dia1.png)

Day-1 street maps for Santiago Centro and nearby comunas: hospital bases with patients, then RL routes on the road network.

## Project Overview

- **Goal:** To create a data-driven tool for automatic and dynamic scheduling of hospital-at-home teams, leveraging RL for realistic, robust, and generalizable route planning.
- **Technology Readiness Level:** TRL 2 — technological formulation / proof-of-concept validated on simulated demand over a real urban road network (see `docs/documento-tecnico-hhc-rl.md`).
- **Main Components:**
    - Custom Gymnasium environment (`RealisticHomeCareEnv`) with road-network travel minutes and action masking at evaluation.
    - Multi-day curriculum DQN training (Stable-Baselines3) in `notebooks/HHC_RL.ipynb` and `notebooks/run_hhc_pipeline.py`.
    - OSRM travel matrices, OSMnx/NetworkX fallback, Folium HTML maps, and static street-map PNG exports.
    - Performance metrics, route/Gantt visualizations, and Excel export.
    - Spanish technical document with Resumen, Solución Propuesta, Prueba conceptual and Algoritmo 1.

## Geographic setting

- **City / area:** Santiago de Chile — Santiago Centro and nearby comunas (Santiago, Providencia, Independencia, Recoleta, Ñuñoa, Estación Central).
- **Team bases (geocoded hospitals, then snapped to the drive network):**
  - E1 (type A): Hospital Clínico de la Universidad de Chile Dr. José Joaquín Aguirre
  - E2 (type B): Hospital del Salvador
  - E3 (type A): Hospital San Juan de Dios
  - E4 (type B): Hospital Clínico Universidad Católica
- **Patients:** 15/day sampled in the catchment bounding box (seed 42) and snapped to OSM roads.
- **Routing:** directed travel **minutes and metres** from the public OSRM API (`router.project-osrm.org`, driving profile). Matrices are cached under `notebooks/data/routing/`. If OSRM is unavailable, the code falls back to a local OSMnx + NetworkX drive graph.

Travel is **not** Euclidean / straight-line. Mean off-diagonal road time in this catchment is about **9–12 minutes**.

## Features

- Scaled multi-team, multi-patient simulation (**15 patients/day**, 4 teams, 20 days). The scale is unchanged: real urban travel times remain compatible with a 08:00–18:00 shift.
- Staggered patient windows, care times, and compatibility by team type.
- Window-oriented reward, in-window action masking, and EDD-biased curriculum.
- Street basemap figures (PNG) and interactive HTML maps.
- Output includes detailed itineraries and statistical summaries.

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
    Solves each day as multi-depot VRP-TW (soft windows), writes `figures/comparacion_ortools_vs_rl.png`, `figures/mapa_solucion_ortools_dia1.png`, and `data/ortools_baseline_metrics.json`.

6. **Or run the Jupyter notebook**
    ```bash
    jupyter lab
    ```
    Open `notebooks/HHC_RL.ipynb`. If `modelo_rl_hhc.zip` already exists it is reused; set `FORCE_RETRAIN=1` to retrain from scratch. Section 6 loads the OR-Tools comparison.

7. **Results**
    - View performance plots directly in the notebook.
    - Committed figures live under `notebooks/figures/` (including RL and OR-Tools Day-1 street maps).
    - Interactive maps: `notebooks/figures/mapa_dia1.html`, `mapa_solucion_dia1.html`, `mapa_solucion_ortools_dia1.html`.
    - Itinerary Excel / metrics live under `notebooks/data/`.

## File Structure

- `notebooks/HHC_RL.ipynb` — Main notebook (executed outputs included).
- `notebooks/run_hhc_pipeline.py` — End-to-end train/eval/figure pipeline.
- `notebooks/run_ortools_baseline.py` — Formal OR-Tools VRP-TW baseline vs RL.
- `notebooks/geo_routing.py` — Santiago geocoding, OSRM/OSMnx travel matrices.
- `notebooks/geo_maps.py` — Street basemap PNGs and Folium HTML maps.
- `notebooks/figures/` — Learning curves, solution maps (RL + OR-Tools), Gantt and compliance plots. Combined Day-1 maps: `mapas_santiago_dia1.png`.
- `notebooks/data/` — Demand CSV, hospital bases, itineraries, metrics, routing cache.
- `docs/documento-tecnico-hhc-rl.md` — Documento técnico (español, TRL 2).
- `src/ entorno.py`, `src/entrenamiento.py`, `src/evaluacion.py` — Modular scripts (optional / legacy).
- `requirements.txt` — Python dependencies.
- `.gitignore` — Files/folders ignored by Git.

## Figures (committed)

| Figure | Description |
|---|---|
| [`notebooks/figures/mapas_santiago_dia1.png`](notebooks/figures/mapas_santiago_dia1.png) | **Combined Day-1 maps** — operational layout and RL solution on the street network |
| [`notebooks/figures/mapa_solucion_dia1.png`](notebooks/figures/mapa_solucion_dia1.png) | **RL solution map** — hospital bases, road routes, visit order, arrival time, in/out window |
| [`notebooks/figures/mapa_solucion_dia1.html`](notebooks/figures/mapa_solucion_dia1.html) | Interactive RL Day-1 map (Leaflet / OpenStreetMap) |
| [`notebooks/figures/mapa_dia1.png`](notebooks/figures/mapa_dia1.png) | Operational layout of hospital bases and patients (Day 1) |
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

Same instances: 20 simulated days, seed 42, Santiago road-network travel matrix.

| Metric | RL (DQN) | OR-Tools VRP-TW |
|---|---|---|
| Patients / day | **15 / 15** | **15 / 15** |
| Teams | **4** | **4** |
| Coverage | **100%** (300/300) | **100%** (300/300) |
| In-window visits | **297 / 300 = 99.0%** | **300 / 300 = 100.0%** |
| Mean episode reward | **3577.69** | n/a (routing obj. mean 126.3) |
| Mean solver runtime | n/a (trained policy) | **~15 s/day** |

The previous synthetic 0–10 grid with Euclidean travel reached 64.3% in-window. Real urban legs in this catchment are short (~10 min), so the same 15/4/20 scale stays feasible and window compliance rises. See `docs/documento-tecnico-hhc-rl.md` and `notebooks/data/ortools_baseline_metrics.json`.

**Modeling caveat:** OR-Tools minimizes travel + soft lateness; RL maximizes a shaped reward (in-window bonuses and travel/late/wait/overtime penalties). In-window % for OR-Tools is measured by replaying routes with the RL timing rules.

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
