# RL-based Hospital-at-Home Route Optimization

This repository contains a proof-of-concept implementation of a Reinforcement Learning (RL) model to optimize daily itineraries for home health care (HHC) teams. The model is designed to assign visits to patients by clinical teams, considering spatial, temporal, and team composition constraints, and aims to maximize the percentage of visits performed within their scheduled time windows.

## Project Overview

- **Goal:** To create a data-driven tool for automatic and dynamic scheduling of hospital-at-home teams, leveraging RL for realistic, robust, and generalizable route planning.
- **Technology Readiness Level:** TRL 2 — technological formulation / proof-of-concept validated on simulated data (see `docs/documento-tecnico-hhc-rl.md`).
- **Main Components:**
    - Custom Gymnasium environment (`RealisticHomeCareEnv`) with enriched observations and action masking at evaluation.
    - Multi-day curriculum DQN training (Stable-Baselines3) in `notebooks/HHC_RL.ipynb` and `notebooks/run_hhc_pipeline.py`.
    - Performance metrics, route/Gantt visualizations, and Excel export.
    - Spanish technical document with Resumen, Solución Propuesta, Prueba conceptual and Algoritmo 1.

## Features

- Scaled multi-team, multi-patient simulation (**15 patients/day**, 4 teams, 20 days).
- Staggered patient windows, care times, and compatibility by team type.
- Window-oriented reward, in-window action masking, and EDD-biased curriculum.
- Output includes detailed itineraries and statistical summaries.

## How to Use

1. **Clone the repository**
    ```bash
    git clone https://github.com/mauricio-herrera/rl-hospital-at-home.git
    cd rl-hospital-at-home
    ```

2. **Set up your Python environment (recommended: Python 3.8–3.11)**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```

3. **Train + evaluate (recommended end-to-end script)**
    ```bash
    cd notebooks
    python run_hhc_pipeline.py
    ```
    This runs the full curriculum (~320k timesteps), writes figures under `figures/`, and saves metrics to `data/metrics.json`.

4. **OR-Tools formal baseline (same instances)**
    ```bash
    cd notebooks
    python run_ortools_baseline.py
    ```
    Solves each day as multi-depot VRP-TW (soft windows), writes `figures/comparacion_ortools_vs_rl.png`, `figures/mapa_solucion_ortools_dia1.png`, and `data/ortools_baseline_metrics.json`.

5. **Or run the Jupyter notebook**
    ```bash
    jupyter lab
    ```
    Open `notebooks/HHC_RL.ipynb`. If `modelo_rl_hhc.zip` already exists it is reused; set `FORCE_RETRAIN=1` to retrain from scratch. Section 6 loads the OR-Tools comparison.

6. **Results**
    - View performance plots directly in the notebook.
    - Committed figures live under `notebooks/figures/` (including RL and OR-Tools Day-1 maps).
    - Itinerary Excel / metrics live under `notebooks/data/`.

## File Structure

- `notebooks/HHC_RL.ipynb` — Main notebook (executed outputs included).
- `notebooks/run_hhc_pipeline.py` — End-to-end train/eval/figure pipeline.
- `notebooks/run_ortools_baseline.py` — Formal OR-Tools VRP-TW baseline vs RL.
- `notebooks/figures/` — Learning curves, solution maps (RL + OR-Tools), Gantt and compliance plots.
- `notebooks/data/` — Simulated demand CSV, itineraries, `metrics.json`, `ortools_baseline_metrics.json`.
- `docs/documento-tecnico-hhc-rl.md` — Documento técnico (español, TRL 2).
- `src/entorno.py`, `src/entrenamiento.py`, `src/evaluacion.py` — Modular scripts (optional / legacy).
- `requirements.txt` — Python dependencies.
- `.gitignore` — Files/folders ignored by Git.

## Figures (committed)

| Figure | Description |
|---|---|
| [`notebooks/figures/mapa_solucion_dia1.png`](notebooks/figures/mapa_solucion_dia1.png) | **Solution map** — team bases, directed routes, visit order, arrival time, in/out window |
| [`notebooks/figures/mapa_dia1.png`](notebooks/figures/mapa_dia1.png) | Operational layout of bases and patients (Day 1) |
| [`notebooks/figures/rutas_dia1.png`](notebooks/figures/rutas_dia1.png) | Same solution map exported as route view |
| [`notebooks/figures/gantt_dia1.png`](notebooks/figures/gantt_dia1.png) | Day-1 Gantt itinerary vs time windows |
| [`notebooks/figures/curva_aprendizaje.png`](notebooks/figures/curva_aprendizaje.png) | DQN learning curve |
| [`notebooks/figures/rendimiento_por_dia.png`](notebooks/figures/rendimiento_por_dia.png) | In/out-window visits and reward by day |
| [`notebooks/figures/cumplimiento_heatmap_equipos.png`](notebooks/figures/cumplimiento_heatmap_equipos.png) | Compliance heatmap and per-team breakdown |
| [`notebooks/figures/comparacion_ortools_vs_rl.png`](notebooks/figures/comparacion_ortools_vs_rl.png) | **OR-Tools vs RL** in-window visits by day |
| [`notebooks/figures/mapa_solucion_ortools_dia1.png`](notebooks/figures/mapa_solucion_ortools_dia1.png) | OR-Tools Day-1 solution map |
| [`notebooks/figures/ortools_runtime_objective.png`](notebooks/figures/ortools_runtime_objective.png) | OR-Tools runtime and objective by day |

![Mapa de la solución — Día 1](notebooks/figures/mapa_solucion_dia1.png)

![OR-Tools vs RL](notebooks/figures/comparacion_ortools_vs_rl.png)

## Requirements

- Python 3.8+
- `gymnasium`, `stable-baselines3`, `ortools`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl` (for Excel export)
- See `requirements.txt` for full details.

## Results

| Metric | RL (DQN) | OR-Tools VRP-TW | Prior (8 pts) |
|---|---|---|---|
| Patients / day | **15 / 15** | **15 / 15** | 8 / 8 |
| Teams | **4** | **4** | 3 |
| In-window visits | **193 / 300 = 64.3%** | **193 / 300 = 64.3%** | 77 / 160 = 48.1% |
| Mean episode reward | **-4600.04** | n/a (routing obj.) | -4647.14 |
| Mean solver runtime | n/a (trained policy) | **~15 s/day** | — |

Evaluation uses 20 simulated days, seed 42, same demand CSV. Day-level winners differ even when the 20-day aggregate ties. See `docs/documento-tecnico-hhc-rl.md` and `notebooks/data/ortools_baseline_metrics.json`.

**Modeling caveat:** OR-Tools minimizes travel + soft lateness; RL maximizes a shaped reward (in-window bonuses and travel/late/wait/overtime penalties). In-window % for OR-Tools is measured by replaying routes with the RL timing rules.

## Future Work

- Integrate real hospital data for advanced validation.
- Develop a web platform and mobile app for team access.
- Allow online retraining and scenario simulation for dispatchers.
- Align the RL reward more tightly with the OR-Tools operational objective.

## License

This project is released under the MIT License.

## Contact

For questions, please contact [M. Herrera](mailto:mherrera@udd.cl).

