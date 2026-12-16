# RL-based Hospital-at-Home Route Optimization

This repository contains a proof-of-concept implementation of a Reinforcement Learning (RL) model to optimize daily itineraries for home health care (HHC) teams. The model is designed to assign visits to patients by clinical teams, considering spatial, temporal, and team composition constraints, and aims to maximize the percentage of visits performed within their scheduled time windows.

## Project Overview

- **Goal:** To create a data-driven tool for automatic and dynamic scheduling of hospital-at-home teams, leveraging RL for realistic, robust, and generalizable route planning.
- **Technology Readiness Level:** TRL 2 — technological formulation / proof-of-concept validated on simulated data (see `docs/documento-tecnico-hhc-rl.md`).
- **Main Components:**
    - Custom Gymnasium environment (`RealisticHomeCareEnv`) with enriched observations and action masking at evaluation.
    - Multi-day curriculum DQN training (Stable-Baselines3) in `notebooks/HHC_RL.ipynb`.
    - Performance metrics, route/Gantt visualizations, and Excel export.
    - Spanish technical document with Resumen, Solución Propuesta, Prueba conceptual and Algoritmo 1.

## Features

- Multi-team, multi-patient simulation with user-defined constraints.
- Realistic patient windows, care times, and compatibility by team type.
- Penalty and reward structure to promote feasible, timely itineraries.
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

3. **Run the Jupyter notebook**
    ```bash
    jupyter lab
    ```
    Open the notebook and execute the cells step by step.

4. **Results**
    - View performance plots directly in the notebook.
    - Committed figures live under `notebooks/figures/` (including the Day-1 solution map).
    - Itinerary Excel files are saved as `itinerario_rl_hhc.xlsx`.

## File Structure

- `notebooks/HHC_RL.ipynb` — Main notebook (executed outputs included).
- `notebooks/figures/` — Learning curves, solution map, Gantt and compliance plots.
- `docs/documento-tecnico-hhc-rl.md` — Documento técnico (español, TRL 2).
- `src/entorno.py`, `src/entrenamiento.py`, `src/evaluacion.py` — Modular scripts (optional).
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

![Mapa de la solución — Día 1](notebooks/figures/mapa_solucion_dia1.png)

## Requirements

- Python 3.8+
- `gymnasium`, `stable-baselines3`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl` (for Excel export)
- See `requirements.txt` for full details.

## Results

In the current demo evaluation (20 simulated days, seed 42): full daily coverage (**8/8** patients attended each day), **48.1%** of visits inside the time window (**77 / 160**), and mean episode reward **-4647.14**. See the notebook outputs and `docs/documento-tecnico-hhc-rl.md` for the full per-day table.

## Future Work

- Integrate real hospital data for advanced validation.
- Develop a web platform and mobile app for team access.
- Allow online retraining and scenario simulation for dispatchers.
- Compare with optimization and heuristic baselines.

## License

This project is released under the MIT License.

## Contact

For questions, please contact [M. Herrera](mailto:mherrera@udd.cl).

