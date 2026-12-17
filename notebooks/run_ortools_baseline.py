#!/usr/bin/env python3
"""Formal OR-Tools VRP-TW baseline for the same HHC instances used by RL.

Models each day as a multi-depot vehicle routing problem with soft time windows:
  - 4 teams (vehicles) start/end at their bases at 08:00
  - 15 patients with [window_start, window_end], care time, required team type A/B
  - Travel time matches the RL env: int(||Δpos||₂ * 10 * 5)
  - Soft upper bounds on patient windows (late allowed with penalty)
  - High drop penalty so coverage matches RL's full-attendance objective

Compares head-to-head vs published RL metrics on the same seed-42 demand CSV.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42
DAY_START = 8 * 60
WORKING_DAY_END = 18 * 60
HORIZON = 24 * 60

# Soft TW: cost per minute late past window_end (steers toward in-window).
LATE_PENALTY_PER_MIN = 50
# Soft overtime when returning to base after 18:00.
RETURN_LATE_PENALTY_PER_MIN = 20
# Prefer serving everyone (RL always covers all patients when possible).
DROP_PENALTY = 1_000_000
# Arc cost = travel minutes (aligns with RL travel penalty direction).
TRAVEL_COST_COEFF = 1

COLORS = {
    "teams": ["#264653", "#2A9D8F", "#E9C46A", "#F4A261"],
    "in_window": "#2A9D8F",
    "out_window": "#E76F51",
    "accent": "#264653",
    "rl": "#457B9D",
    "ortools": "#E9C46A",
}


def travel_minutes(pos_a: np.ndarray, pos_b: np.ndarray) -> int:
    """Identical travel model to RealisticHomeCareEnv."""
    dist = float(np.linalg.norm(np.asarray(pos_a, dtype=float) - np.asarray(pos_b, dtype=float)) * 10)
    return int(dist * 5)


def parse_hhmm(s: str) -> int:
    return int(s[:2]) * 60 + int(s[3:5])


def minutes_to_hhmm(m: float | int) -> str:
    m = int(m)
    return f"{m // 60:02d}:{m % 60:02d}"


def build_day_locations(df_day: pd.DataFrame, teams_df: pd.DataFrame):
    """Node layout: [depot_0..depot_{K-1}, patient_0..patient_{N-1}]."""
    teams_df = teams_df.sort_values("team_id").reset_index(drop=True)
    df_day = df_day.reset_index(drop=True)
    n_teams = len(teams_df)
    n_patients = len(df_day)

    locations = []
    for _, t in teams_df.iterrows():
        locations.append(np.array([t["base_lat"], t["base_lon"]], dtype=float))
    for _, p in df_day.iterrows():
        locations.append(np.array([p["lat"], p["lon"]], dtype=float))

    care_times = [0] * n_teams + [int(x) for x in df_day["estimated_care_time"].tolist()]
    windows = [(DAY_START, HORIZON)] * n_teams
    for _, p in df_day.iterrows():
        windows.append((parse_hhmm(p["window_start"]), parse_hhmm(p["window_end"])))

    team_types = teams_df["team_type"].tolist()
    patient_types = df_day["required_team_type"].tolist()
    allowed = {}
    for p_idx in range(n_patients):
        node = n_teams + p_idx
        allowed[node] = [v for v, tt in enumerate(team_types) if patient_types[p_idx] in tt]

    return {
        "teams_df": teams_df,
        "df_day": df_day,
        "n_teams": n_teams,
        "n_patients": n_patients,
        "locations": locations,
        "care_times": care_times,
        "windows": windows,
        "allowed": allowed,
        "team_ids": teams_df["team_id"].tolist(),
        "patient_ids": df_day["patient_id"].tolist(),
    }


def greedy_edd_routes(day_pack: dict) -> dict:
    """Constructive fallback: earliest-deadline assignment with type + travel."""
    n_teams = day_pack["n_teams"]
    locations = day_pack["locations"]
    windows = day_pack["windows"]
    care_times = day_pack["care_times"]
    allowed = day_pack["allowed"]
    team_ids = day_pack["team_ids"]

    clocks = {tid: DAY_START for tid in team_ids}
    positions = {tid: locations[v].copy() for v, tid in enumerate(team_ids)}
    routes = {tid: [] for tid in team_ids}
    remaining = set(range(day_pack["n_patients"]))

    while remaining:
        best = None
        for p_idx in list(remaining):
            node = n_teams + p_idx
            w_start, w_end = windows[node]
            for v in allowed[node]:
                tid = team_ids[v]
                travel = travel_minutes(positions[tid], locations[node])
                arrival = clocks[tid] + travel
                if arrival < w_start:
                    arrival = w_start
                late = max(0, arrival - w_end)
                score = (late, w_end, arrival, travel)
                if best is None or score < best[0]:
                    best = (score, tid, p_idx, arrival, travel)
        if best is None:
            break
        _, tid, p_idx, arrival, travel = best
        node = n_teams + p_idx
        routes[tid].append(p_idx)
        clocks[tid] = arrival + care_times[node]
        positions[tid] = locations[node].copy()
        remaining.remove(p_idx)
    return routes


def solve_day_vrptw(day_pack: dict, time_limit_s: int = 20, seed: int = GLOBAL_SEED):
    """Solve one day as multi-depot VRPTW with soft patient windows."""
    n_teams = day_pack["n_teams"]
    n_patients = day_pack["n_patients"]
    n_nodes = n_teams + n_patients
    locations = day_pack["locations"]
    care_times = day_pack["care_times"]
    windows = day_pack["windows"]
    allowed = day_pack["allowed"]

    manager = pywrapcp.RoutingIndexManager(
        n_nodes,
        n_teams,
        list(range(n_teams)),  # starts
        list(range(n_teams)),  # ends
    )
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(from_index, to_index):
        # Cumul at node = start-of-service; transit includes service at origin + travel.
        a = manager.IndexToNode(from_index)
        b = manager.IndexToNode(to_index)
        return travel_minutes(locations[a], locations[b]) + care_times[a]

    time_idx = routing.RegisterTransitCallback(time_cb)

    def travel_cb(from_index, to_index):
        a = manager.IndexToNode(from_index)
        b = manager.IndexToNode(to_index)
        return travel_minutes(locations[a], locations[b])

    travel_idx = routing.RegisterTransitCallback(travel_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(travel_idx)

    routing.AddDimension(
        time_idx,
        HORIZON,  # waiting / slack allowed
        HORIZON,  # vehicle capacity (max cumul)
        False,  # don't force start cumul to zero
        "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    # Patient nodes only — depot cumul vars are set via Start/End indices below.
    for node in range(n_teams, n_nodes):
        index = manager.NodeToIndex(node)
        w_start, w_end = windows[node]
        # Service cannot start before window_start; soft late past window_end.
        time_dim.CumulVar(index).SetRange(w_start, HORIZON)
        time_dim.SetCumulVarSoftUpperBound(index, w_end, LATE_PENALTY_PER_MIN)
        # AllowedVehicles + unperformed sentinel (-1) so disjunctions stay feasible.
        allowed_vs = list(allowed[node]) + [-1]
        routing.VehicleVar(index).SetValues(allowed_vs)
        routing.AddDisjunction([index], DROP_PENALTY)

    for v in range(n_teams):
        start = routing.Start(v)
        end = routing.End(v)
        time_dim.CumulVar(start).SetRange(DAY_START, DAY_START)
        time_dim.CumulVar(end).SetRange(DAY_START, HORIZON)
        time_dim.SetCumulVarSoftUpperBound(end, WORKING_DAY_END, RETURN_LATE_PENALTY_PER_MIN)
        routing.AddVariableMinimizedByFinalizer(time_dim.CumulVar(end))

    params = pywrapcp.DefaultRoutingSearchParameters()
    # ortools≥9 nests enum values under *.Value
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.Value.PARALLEL_CHEAPEST_INSERTION
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.Value.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromSeconds(time_limit_s)

    t0 = time.perf_counter()
    solution = routing.SolveWithParameters(params)
    runtime_s = time.perf_counter() - t0

    status_name = {
        0: "ROUTING_NOT_SOLVED",
        1: "ROUTING_SUCCESS",
        2: "ROUTING_PARTIAL_SUCCESS_LOCAL_OPTIMUM_NOT_REACHED",
        3: "ROUTING_FAIL",
        4: "ROUTING_FAIL_TIMEOUT",
        5: "ROUTING_INVALID",
        6: "ROUTING_INFEASIBLE",
        7: "ROUTING_OPTIMAL",
    }.get(routing.status(), f"STATUS_{routing.status()}")

    if solution is None:
        # Always return a feasible constructive plan for fair coverage comparison.
        routes = greedy_edd_routes(day_pack)
        served = {p for seq in routes.values() for p in seq}
        dropped = [day_pack["patient_ids"][i] for i in range(n_patients) if i not in served]
        return {
            "status": f"{status_name}+GREEDY_FALLBACK",
            "objective": None,
            "runtime_s": runtime_s,
            "routes": routes,
            "dropped": dropped,
        }

    routes = {tid: [] for tid in day_pack["team_ids"]}
    served = set()
    for v in range(n_teams):
        tid = day_pack["team_ids"][v]
        index = routing.Start(v)
        # Skip start depot
        index = solution.Value(routing.NextVar(index))
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node >= n_teams:
                p_idx = node - n_teams
                routes[tid].append(p_idx)
                served.add(p_idx)
            index = solution.Value(routing.NextVar(index))

    # Drop incompatible assignments (should be rare given arc penalties) and repair.
    for tid, seq in list(routes.items()):
        v = day_pack["team_ids"].index(tid)
        clean = []
        for p_idx in seq:
            node = n_teams + p_idx
            if v in allowed[node]:
                clean.append(p_idx)
            else:
                served.discard(p_idx)
        routes[tid] = clean

    # Repair: assign any dropped patients via greedy EDD on remaining.
    if len(served) < n_patients:
        repair_pack = dict(day_pack)
        # Temporarily shrink to unserved only by masking via greedy on full state
        clocks = {tid: DAY_START for tid in day_pack["team_ids"]}
        positions = {
            tid: locations[v].copy() for v, tid in enumerate(day_pack["team_ids"])
        }
        for tid, seq in routes.items():
            for p_idx in seq:
                node = n_teams + p_idx
                travel = travel_minutes(positions[tid], locations[node])
                arrival = clocks[tid] + travel
                w_start, _ = windows[node]
                if arrival < w_start:
                    arrival = w_start
                clocks[tid] = arrival + care_times[node]
                positions[tid] = locations[node].copy()
        remaining = [i for i in range(n_patients) if i not in served]
        for p_idx in sorted(remaining, key=lambda i: windows[n_teams + i][1]):
            node = n_teams + p_idx
            best = None
            for v in allowed[node]:
                tid = day_pack["team_ids"][v]
                travel = travel_minutes(positions[tid], locations[node])
                arrival = clocks[tid] + travel
                w_start, w_end = windows[node]
                if arrival < w_start:
                    arrival = w_start
                late = max(0, arrival - w_end)
                score = (late, arrival, travel)
                if best is None or score < best[0]:
                    best = (score, tid, arrival)
            if best is None:
                continue
            _, tid, arrival = best
            routes[tid].append(p_idx)
            clocks[tid] = arrival + care_times[node]
            positions[tid] = locations[node].copy()
            served.add(p_idx)
        status_name = status_name + "+REPAIR"

    dropped = [day_pack["patient_ids"][i] for i in range(n_patients) if i not in served]
    return {
        "status": status_name,
        "objective": int(solution.ObjectiveValue()),
        "runtime_s": runtime_s,
        "routes": routes,
        "dropped": dropped,
    }


def simulate_routes_rl_timing(day_pack: dict, routes: dict) -> tuple[list[dict], dict]:
    """Replay OR-Tools routes with the same timing rules as the RL environment."""
    locations = day_pack["locations"]
    n_teams = day_pack["n_teams"]
    df_day = day_pack["df_day"]
    visits = []
    total_travel = 0
    total_late = 0

    for v, tid in enumerate(day_pack["team_ids"]):
        pos = locations[v].copy()
        clock = DAY_START
        for order, p_idx in enumerate(routes[tid], start=1):
            node = n_teams + p_idx
            pat_pos = locations[node]
            travel = travel_minutes(pos, pat_pos)
            arrival = clock + travel
            row = df_day.iloc[p_idx]
            w_start = parse_hhmm(row["window_start"])
            w_end = parse_hhmm(row["window_end"])
            care = int(row["estimated_care_time"])
            if arrival < w_start:
                arrival = w_start
            late = max(0, arrival - w_end)
            end_time = arrival + care
            in_window = w_start <= arrival <= w_end
            total_travel += travel
            total_late += late
            visits.append(
                {
                    "day": int(row["day"]),
                    "patient_id": row["patient_id"],
                    "team_id": tid,
                    "arrival_time": arrival,
                    "end_time": end_time,
                    "travel_time": travel,
                    "care_time": care,
                    "window_start": w_start,
                    "window_end": w_end,
                    "is_in_window": bool(in_window),
                    "order_in_day_for_team": order,
                    "solver": "ortools",
                }
            )
            pos = pat_pos.copy()
            clock = end_time
        # Soft return-to-base overtime (matches OR model incentive)
        ret = travel_minutes(pos, locations[v])
        total_travel += ret
        arrival_base = clock + ret
        total_late += max(0, arrival_base - WORKING_DAY_END)

    replay_objective = total_travel + LATE_PENALTY_PER_MIN * total_late
    return visits, {
        "total_travel": total_travel,
        "total_late_min": total_late,
        "replay_objective": replay_objective,
    }


def plot_solution_map(df_day_it, df_day, teams_df, day, save_path, title_prefix="OR-Tools"):
    if df_day_it is None or len(df_day_it) == 0:
        return
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    ax.set_facecolor("#F4F7FA")
    pos = {r["patient_id"]: (r["lon"], r["lat"]) for _, r in df_day.iterrows()}
    bases = {r["team_id"]: (r["base_lon"], r["base_lat"]) for _, r in teams_df.iterrows()}
    team_type = {r["team_id"]: r["team_type"] for _, r in teams_df.iterrows()}
    ax.grid(True, color="#D7DEE7", linestyle="--", alpha=0.9)

    team_ids = sorted(df_day_it["team_id"].unique())
    for i, tid in enumerate(team_ids):
        color = COLORS["teams"][i % len(COLORS["teams"])]
        visits = df_day_it[df_day_it["team_id"] == tid].sort_values("order_in_day_for_team")
        path = [(bases[tid][0], bases[tid][1])]
        for _, v in visits.iterrows():
            path.append(pos[v["patient_id"]])
        for a, b in zip(path[:-1], path[1:]):
            ax.annotate(
                "",
                xy=b,
                xytext=a,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0, mutation_scale=12, shrinkA=5, shrinkB=8),
                zorder=3,
            )
        xs, ys = zip(*path)
        ax.plot(xs, ys, color=color, linewidth=1.1, alpha=0.35, zorder=2)
        ax.scatter(bases[tid][0], bases[tid][1], marker="s", s=200, color=color, zorder=6, edgecolor="white")
        for _, v in visits.iterrows():
            lon, lat = pos[v["patient_id"]]
            ax.annotate(
                str(int(v["order_in_day_for_team"])),
                (lon, lat),
                textcoords="offset points",
                xytext=(-12, 9),
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="circle,pad=0.2", fc=color, ec="white"),
                zorder=7,
            )

    visit_meta = df_day_it.set_index("patient_id")
    for _, p in df_day.iterrows():
        pid = p["patient_id"]
        if pid not in visit_meta.index:
            ax.scatter(p["lon"], p["lat"], c="#94A3B8", s=90, zorder=5, edgecolor="white")
            continue
        meta = visit_meta.loc[pid]
        if isinstance(meta, pd.DataFrame):
            meta = meta.iloc[0]
        color = COLORS["in_window"] if bool(meta["is_in_window"]) else COLORS["out_window"]
        hora = minutes_to_hhmm(meta["arrival_time"])
        ax.scatter(p["lon"], p["lat"], c=color, s=110, zorder=5, edgecolor="white")
        ax.annotate(
            f'{pid.split("_")[0]} · {hora}\n{meta["team_id"]} · {p["window_start"]}-{p["window_end"]}',
            (p["lon"], p["lat"]),
            textcoords="offset points",
            xytext=(9, -7),
            fontsize=7,
            color=COLORS["accent"],
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CFD8E3", alpha=0.9, lw=0.6),
        )

    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, 10.2)
    ax.set_title(f"{title_prefix} — mapa de rutas (Día {day})")
    legend_handles = [
        mpatches.Patch(color=COLORS["in_window"], label="Visita en ventana"),
        mpatches.Patch(color=COLORS["out_window"], label="Visita fuera de ventana"),
    ]
    for i, tid in enumerate(team_ids):
        legend_handles.append(
            mpatches.Patch(color=COLORS["teams"][i % len(COLORS["teams"])], label=f"Ruta {tid} (tipo {team_type[tid]})")
        )
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(df_cmp: pd.DataFrame, summary: dict, save_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [2.4, 1.1]})

    x = df_cmp["dia"].to_numpy()
    w = 0.38
    axes[0].bar(x - w / 2, df_cmp["rl_in_window"], width=w, color=COLORS["rl"], label="RL (DQN)")
    axes[0].bar(x + w / 2, df_cmp["ortools_in_window"], width=w, color=COLORS["ortools"], label="OR-Tools")
    axes[0].axhline(15, color="#94A3B8", linestyle="--", linewidth=1, label="Demanda (15)")
    axes[0].set_xlabel("Día")
    axes[0].set_ylabel("Visitas en ventana")
    axes[0].set_title("Cumplimiento de ventana por día — RL vs OR-Tools")
    axes[0].set_xticks(x)
    axes[0].legend(frameon=False, fontsize=8)

    methods = ["RL", "OR-Tools"]
    pcts = [summary["rl_ventana_pct"], summary["ortools_ventana_pct"]]
    colors = [COLORS["rl"], COLORS["ortools"]]
    bars = axes[1].bar(methods, pcts, color=colors, width=0.55)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% en ventana")
    axes[1].set_title("Agregado 20 días")
    for bar, pct, cov in zip(bars, pcts, [summary["rl_coverage_pct"], summary["ortools_coverage_pct"]]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{pct:.1f}%\ncov {cov:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_rl_day_stats() -> pd.DataFrame:
    metrics_path = DATA_DIR / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        return pd.DataFrame(metrics["df_stats"])
    # Fallback from itinerary Excel
    it = pd.read_excel(DATA_DIR / "itinerario_rl_hhc.xlsx")
    rows = []
    for day, g in it.groupby("day"):
        rows.append(
            {
                "dia": int(day),
                "visitas_cumplidas_ventana": int(g["is_in_window"].sum()),
                "total_visitas_realizadas": int(len(g)),
                "pacientes_atendidos_final": int(g["patient_id"].nunique()),
                "total_pacientes_dia": 15,
            }
        )
    return pd.DataFrame(rows)


def main(time_limit_s: int = 15):
    data_all = pd.read_csv(DATA_DIR / "simulated_hhc_data.csv")
    teams_info = pd.read_csv(DATA_DIR / "teams_info.csv")
    rl_stats = load_rl_day_stats()
    rl_by_day = rl_stats.set_index("dia")

    day_rows = []
    all_visits = []
    solver_rows = []

    days = sorted(data_all["day"].unique())
    print(f"OR-Tools VRP-TW baseline on {len(days)} days "
          f"({len(data_all)} patients, {len(teams_info)} teams), seed={GLOBAL_SEED}")

    for day in days:
        df_day = data_all[data_all["day"] == day].copy().reset_index(drop=True)
        pack = build_day_locations(df_day, teams_info)
        result = solve_day_vrptw(pack, time_limit_s=time_limit_s, seed=GLOBAL_SEED + int(day))
        visits, replay = simulate_routes_rl_timing(pack, result["routes"])
        all_visits.extend(visits)

        ok = sum(1 for v in visits if v["is_in_window"])
        covered = len(visits)
        demand = len(df_day)
        rl_ok = int(rl_by_day.loc[day, "visitas_cumplidas_ventana"]) if day in rl_by_day.index else None
        rl_cov = int(rl_by_day.loc[day, "pacientes_atendidos_final"]) if day in rl_by_day.index else None
        # Prefer replayed operational objective (travel + soft late); fall back to solver obj.
        report_obj = int(replay["replay_objective"])
        if result["objective"] is not None and "+REPAIR" not in result["status"] and "+GREEDY" not in result["status"]:
            report_obj = int(result["objective"])

        day_rows.append(
            {
                "dia": int(day),
                "ortools_status": result["status"],
                "ortools_objective": report_obj,
                "ortools_solver_objective": result["objective"],
                "ortools_replay_objective": int(replay["replay_objective"]),
                "ortools_travel": int(replay["total_travel"]),
                "ortools_late_min": int(replay["total_late_min"]),
                "ortools_runtime_s": round(result["runtime_s"], 3),
                "ortools_in_window": ok,
                "ortools_visits": covered,
                "ortools_coverage": covered,
                "ortools_dropped": len(result["dropped"]),
                "demand": demand,
                "rl_in_window": rl_ok,
                "rl_coverage": rl_cov,
            }
        )
        solver_rows.append(
            {
                "dia": int(day),
                "status": result["status"],
                "objective": report_obj,
                "solver_objective": result["objective"],
                "runtime_s": result["runtime_s"],
                "dropped": result["dropped"],
            }
        )
        print(
            f"  Day {day:2d}: status={result['status']:<28} obj={report_obj}  "
            f"in-window={ok}/{covered}  runtime={result['runtime_s']:.2f}s  "
            f"RL={rl_ok}/15"
        )

        if int(day) == 1:
            plot_solution_map(
                pd.DataFrame(visits),
                df_day,
                teams_info,
                1,
                FIG_DIR / "mapa_solucion_ortools_dia1.png",
                title_prefix="OR-Tools VRP-TW",
            )

    df_cmp = pd.DataFrame(day_rows)
    df_visits = pd.DataFrame(all_visits)

    ort_ok = int(df_cmp["ortools_in_window"].sum())
    ort_vis = int(df_cmp["ortools_visits"].sum())
    ort_cov = int(df_cmp["ortools_coverage"].sum())
    demand_total = int(df_cmp["demand"].sum())
    rl_ok = int(df_cmp["rl_in_window"].sum())
    rl_cov = int(df_cmp["rl_coverage"].sum())

    summary = {
        "seed": GLOBAL_SEED,
        "n_days": int(len(days)),
        "n_patients_per_day": int(df_cmp["demand"].iloc[0]),
        "n_teams": int(len(teams_info)),
        "model": "multi-depot VRPTW soft time windows (OR-Tools routing)",
        "travel_model": "int(||Δpos||*10*5) minutes — same as RL env",
        "ortools_status_counts": df_cmp["ortools_status"].value_counts().to_dict(),
        "ortools_ventana_pct": round(100.0 * ort_ok / ort_vis, 1) if ort_vis else 0.0,
        "ortools_in_window": ort_ok,
        "ortools_visits": ort_vis,
        "ortools_coverage_pct": round(100.0 * ort_cov / demand_total, 1) if demand_total else 0.0,
        "ortools_mean_objective": float(np.nanmean(df_cmp["ortools_objective"].astype(float))),
        "ortools_total_runtime_s": float(df_cmp["ortools_runtime_s"].sum()),
        "ortools_mean_runtime_s": float(df_cmp["ortools_runtime_s"].mean()),
        "rl_ventana_pct": round(100.0 * rl_ok / demand_total, 1) if demand_total else 0.0,
        "rl_in_window": rl_ok,
        "rl_visits": demand_total,
        "rl_coverage_pct": round(100.0 * rl_cov / demand_total, 1) if demand_total else 0.0,
        "delta_ventana_pp": None,
        "late_penalty_per_min": LATE_PENALTY_PER_MIN,
        "drop_penalty": DROP_PENALTY,
        "time_limit_s_per_day": time_limit_s,
        "caveats": [
            "OR-Tools minimizes travel + soft lateness (+ soft return overtime); RL maximizes a shaped reward (in-window bonuses, travel/late/wait/overtime penalties).",
            "In-window % for OR-Tools is measured by replaying routes with the RL timing rules (wait if early).",
            "Soft TW allows late service so coverage can match RL; hard TW would drop more visits.",
            "Team-type A/B compatibility is enforced via VehicleVar (compatible vehicles + unperformed sentinel).",
            "On some days the solver drops patients despite high drop penalty; an EDD repair restores full coverage for fair comparison.",
        ],
    }
    summary["delta_ventana_pp"] = round(summary["ortools_ventana_pct"] - summary["rl_ventana_pct"], 1)

    plot_comparison(df_cmp, summary, FIG_DIR / "comparacion_ortools_vs_rl.png")

    # Secondary figure: runtime + objective strip
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].bar(df_cmp["dia"], df_cmp["ortools_runtime_s"], color=COLORS["ortools"])
    axes[0].set_title("OR-Tools runtime por día")
    axes[0].set_xlabel("Día")
    axes[0].set_ylabel("Segundos")
    axes[1].plot(df_cmp["dia"], df_cmp["ortools_objective"], marker="o", color=COLORS["accent"])
    axes[1].set_title("Objetivo OR-Tools (travel + soft late)")
    axes[1].set_xlabel("Día")
    axes[1].set_ylabel("Objective")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ortools_runtime_objective.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    df_cmp.to_csv(DATA_DIR / "ortools_vs_rl_by_day.csv", index=False)
    if not df_visits.empty:
        out = df_visits.copy()
        out["hora"] = out["arrival_time"].apply(minutes_to_hhmm)
        out["hora_fin"] = out["end_time"].apply(minutes_to_hhmm)
        out["cumplimiento"] = out["is_in_window"].map({True: "En ventana", False: "Fuera de ventana"})
        out.to_excel(DATA_DIR / "itinerario_ortools_hhc.xlsx", index=False)

    payload = {
        "summary": summary,
        "by_day": day_rows,
        "solver": solver_rows,
    }
    (DATA_DIR / "ortools_baseline_metrics.json").write_text(json.dumps(payload, indent=2))

    print("\n=== Head-to-head (20 days, seed 42) ===")
    print(f"RL:      {rl_ok}/{demand_total} in-window = {summary['rl_ventana_pct']}%  "
          f"coverage={summary['rl_coverage_pct']}%")
    print(f"OR-Tools:{ort_ok}/{ort_vis} in-window = {summary['ortools_ventana_pct']}%  "
          f"coverage={summary['ortools_coverage_pct']}%  "
          f"Δ={summary['delta_ventana_pp']:+.1f} pp")
    print(f"OR-Tools mean objective={summary['ortools_mean_objective']:.1f}  "
          f"total runtime={summary['ortools_total_runtime_s']:.2f}s  "
          f"(mean {summary['ortools_mean_runtime_s']:.2f}s/day)")
    print("Figures →", FIG_DIR)
    print("Metrics  →", DATA_DIR / "ortools_baseline_metrics.json")
    return payload


if __name__ == "__main__":
    main()
