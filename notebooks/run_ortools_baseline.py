#!/usr/bin/env python3
"""Formal OR-Tools VRP-TW baseline for the same HHC instances used by RL.

Models each day as a single-depot vehicle routing problem with soft time windows
and multi-trip reloads:
  - 4 teams start/end at Hospital Padre Hurtado at 08:00
  - 15 patients with [window_start, window_end], care time, required team type A/B
  - Travel time matches the RL env: OSM drive-network minutes (same cached matrix)
  - Soft upper bounds on patient windows (late allowed with penalty)
  - Capacity of 3 visits per tour; optional depot reload nodes refill capacity
  - Replay applies the same idle / end-of-day return rules as the RL environment
  - High drop penalty so coverage matches RL's full-attendance objective

Compares head-to-head vs published RL metrics on the same seed-42 demand CSV.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_NB_DIR = Path(__file__).resolve().parent
if str(_NB_DIR) not in sys.path:
    sys.path.insert(0, str(_NB_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from geo_maps import plot_solution_map, write_solution_html
from geo_routing import (
    CITY_NAME,
    DEPOT_ID,
    DEPOT_NAME,
    MAX_VISITS_PER_TOUR,
    RELOAD_MINUTES,
    get_travel_store,
    plan_patient_leg,
    prepare_scenario,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42
DAY_START = 8 * 60
WORKING_DAY_END = 18 * 60
HORIZON = 24 * 60
N_RELOAD_NODES = 12

LATE_PENALTY_PER_MIN = 50
RETURN_LATE_PENALTY_PER_MIN = 20
DROP_PENALTY = 1_000_000
TRAVEL_COST_COEFF = 1

COLORS = {
    "teams": ["#0057FF", "#E10098", "#00A651", "#FF6A00"],
    "in_window": "#00B050",
    "out_window": "#FF1744",
    "accent": "#111827",
    "rl": "#0057FF",
    "ortools": "#FF6A00",
}


def travel_minutes(day: int, loc_a: str, loc_b: str) -> int:
    """Identical travel model to RealisticHomeCareEnv (road-network minutes)."""
    return int(get_travel_store().minutes(day, loc_a, loc_b))


def parse_hhmm(s: str) -> int:
    return int(s[:2]) * 60 + int(s[3:5])


def minutes_to_hhmm(m: float | int) -> str:
    m = int(m)
    return f"{m // 60:02d}:{m % 60:02d}"


def build_day_locations(df_day: pd.DataFrame, teams_df: pd.DataFrame):
    """Node layout: [depot, reload_1..R, patient_0..patient_{N-1}]."""
    teams_df = teams_df.sort_values("team_id").reset_index(drop=True)
    df_day = df_day.reset_index(drop=True)
    n_teams = len(teams_df)
    n_patients = len(df_day)
    n_reload = N_RELOAD_NODES
    patient_offset = 1 + n_reload

    depot = teams_df.iloc[0]
    depot_xy = np.array([depot["base_lat"], depot["base_lon"]], dtype=float)
    locations = [depot_xy]
    loc_ids = [DEPOT_ID]
    care_times = [0]
    windows = [(DAY_START, HORIZON)]
    for r in range(n_reload):
        locations.append(depot_xy.copy())
        loc_ids.append(f"RELOAD:{r+1}")
        care_times.append(RELOAD_MINUTES)
        windows.append((DAY_START, HORIZON))
    for _, p in df_day.iterrows():
        locations.append(np.array([p["lat"], p["lon"]], dtype=float))
        loc_ids.append(str(p["patient_id"]))
        care_times.append(int(p["estimated_care_time"]))
        windows.append((parse_hhmm(p["window_start"]), parse_hhmm(p["window_end"])))

    team_types = teams_df["team_type"].tolist()
    patient_types = df_day["required_team_type"].tolist()
    allowed = {}
    for p_idx in range(n_patients):
        node = patient_offset + p_idx
        allowed[node] = [v for v, tt in enumerate(team_types) if patient_types[p_idx] in tt]

    return {
        "teams_df": teams_df,
        "df_day": df_day,
        "n_teams": n_teams,
        "n_patients": n_patients,
        "n_reload": n_reload,
        "patient_offset": patient_offset,
        "locations": locations,
        "loc_ids": loc_ids,
        "day": int(df_day["day"].iloc[0]),
        "care_times": care_times,
        "windows": windows,
        "allowed": allowed,
        "team_ids": teams_df["team_id"].tolist(),
        "patient_ids": df_day["patient_id"].tolist(),
    }


def greedy_edd_routes(day_pack: dict) -> dict:
    """Constructive fallback: earliest-deadline assignment with type, travel, reloads."""
    loc_ids = day_pack["loc_ids"]
    windows = day_pack["windows"]
    care_times = day_pack["care_times"]
    allowed = day_pack["allowed"]
    team_ids = day_pack["team_ids"]
    day = day_pack["day"]
    offset = day_pack["patient_offset"]

    clocks = {tid: DAY_START for tid in team_ids}
    positions = {tid: DEPOT_ID for tid in team_ids}
    tours = {tid: 0 for tid in team_ids}
    routes = {tid: [] for tid in team_ids}
    remaining = set(range(day_pack["n_patients"]))

    def travel_fn_factory(day_):
        return lambda a, b: travel_minutes(day_, a, b)

    travel_fn = travel_fn_factory(day)

    while remaining:
        best = None
        for p_idx in list(remaining):
            node = offset + p_idx
            w_start, w_end = windows[node]
            for v in allowed[node]:
                tid = team_ids[v]
                plan = plan_patient_leg(
                    travel_fn, positions[tid], loc_ids[node], clocks[tid], w_start, tours[tid]
                )
                arrival = plan["arrival_before_wait"]
                if arrival < w_start:
                    arrival = w_start
                late = max(0, arrival - w_end)
                score = (late, w_end, arrival, plan["travel_min"])
                if best is None or score < best[0]:
                    best = (score, tid, p_idx, arrival, plan)
        if best is None:
            break
        _, tid, p_idx, arrival, plan = best
        node = offset + p_idx
        routes[tid].append(p_idx)
        clocks[tid] = arrival + care_times[node]
        positions[tid] = loc_ids[node]
        tours[tid] = int(plan["visits_this_tour_before_visit"]) + 1
        remaining.remove(p_idx)
    return routes


def solve_day_vrptw(day_pack: dict, time_limit_s: int = 20, seed: int = GLOBAL_SEED):
    """Solve one day as single-depot multi-trip VRPTW with soft patient windows."""
    n_teams = day_pack["n_teams"]
    n_patients = day_pack["n_patients"]
    n_reload = day_pack["n_reload"]
    offset = day_pack["patient_offset"]
    n_nodes = offset + n_patients
    loc_ids = day_pack["loc_ids"]
    care_times = day_pack["care_times"]
    windows = day_pack["windows"]
    allowed = day_pack["allowed"]
    day = day_pack["day"]

    manager = pywrapcp.RoutingIndexManager(
        n_nodes,
        n_teams,
        [0] * n_teams,  # shared depot start
        [0] * n_teams,  # shared depot end
    )
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(from_index, to_index):
        a = manager.IndexToNode(from_index)
        b = manager.IndexToNode(to_index)
        return travel_minutes(day, loc_ids[a], loc_ids[b]) + care_times[a]

    time_idx = routing.RegisterTransitCallback(time_cb)

    def travel_cb(from_index, to_index):
        a = manager.IndexToNode(from_index)
        b = manager.IndexToNode(to_index)
        return travel_minutes(day, loc_ids[a], loc_ids[b])

    travel_idx = routing.RegisterTransitCallback(travel_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(travel_idx)

    def demand_cb(from_index):
        node = manager.IndexToNode(from_index)
        if 1 <= node <= n_reload:
            return -MAX_VISITS_PER_TOUR
        if node >= offset:
            return 1
        return 0

    demand_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        demand_idx,
        0,
        [MAX_VISITS_PER_TOUR] * n_teams,
        True,
        "Capacity",
    )

    routing.AddDimension(
        time_idx,
        HORIZON,
        HORIZON,
        False,
        "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    for node in range(1, n_nodes):
        index = manager.NodeToIndex(node)
        w_start, w_end = windows[node]
        time_dim.CumulVar(index).SetRange(w_start, HORIZON)
        if node >= offset:
            time_dim.SetCumulVarSoftUpperBound(index, w_end, LATE_PENALTY_PER_MIN)
            allowed_vs = list(allowed[node]) + [-1]
            routing.VehicleVar(index).SetValues(allowed_vs)
            routing.AddDisjunction([index], DROP_PENALTY)
        else:
            # Optional reload / mid-day return to the hospital.
            routing.AddDisjunction([index], 0)

    for v in range(n_teams):
        start = routing.Start(v)
        end = routing.End(v)
        time_dim.CumulVar(start).SetRange(DAY_START, DAY_START)
        time_dim.CumulVar(end).SetRange(DAY_START, HORIZON)
        time_dim.SetCumulVarSoftUpperBound(end, WORKING_DAY_END, RETURN_LATE_PENALTY_PER_MIN)
        routing.AddVariableMinimizedByFinalizer(time_dim.CumulVar(end))

    params = pywrapcp.DefaultRoutingSearchParameters()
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
        index = solution.Value(routing.NextVar(index))
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node >= offset:
                p_idx = node - offset
                routes[tid].append(p_idx)
                served.add(p_idx)
            index = solution.Value(routing.NextVar(index))

    for tid, seq in list(routes.items()):
        v = day_pack["team_ids"].index(tid)
        clean = []
        for p_idx in seq:
            node = offset + p_idx
            if v in allowed[node]:
                clean.append(p_idx)
            else:
                served.discard(p_idx)
        routes[tid] = clean

    if len(served) < n_patients:
        clocks = {tid: DAY_START for tid in day_pack["team_ids"]}
        positions = {tid: DEPOT_ID for tid in day_pack["team_ids"]}
        tours = {tid: 0 for tid in day_pack["team_ids"]}
        travel_fn = lambda a, b, d=day: travel_minutes(d, a, b)
        for tid, seq in routes.items():
            for p_idx in seq:
                node = offset + p_idx
                plan = plan_patient_leg(
                    travel_fn,
                    positions[tid],
                    loc_ids[node],
                    clocks[tid],
                    windows[node][0],
                    tours[tid],
                )
                arrival = plan["arrival_before_wait"]
                if arrival < windows[node][0]:
                    arrival = windows[node][0]
                clocks[tid] = arrival + care_times[node]
                positions[tid] = loc_ids[node]
                tours[tid] = int(plan["visits_this_tour_before_visit"]) + 1
        remaining = [i for i in range(n_patients) if i not in served]
        for p_idx in sorted(remaining, key=lambda i: windows[offset + i][1]):
            node = offset + p_idx
            best = None
            for v in allowed[node]:
                tid = day_pack["team_ids"][v]
                plan = plan_patient_leg(
                    travel_fn,
                    positions[tid],
                    loc_ids[node],
                    clocks[tid],
                    windows[node][0],
                    tours[tid],
                )
                arrival = plan["arrival_before_wait"]
                w_start, w_end = windows[node]
                if arrival < w_start:
                    arrival = w_start
                late = max(0, arrival - w_end)
                score = (late, arrival, plan["travel_min"])
                if best is None or score < best[0]:
                    best = (score, tid, arrival, plan)
            if best is None:
                continue
            _, tid, arrival, plan = best
            routes[tid].append(p_idx)
            clocks[tid] = arrival + care_times[node]
            positions[tid] = loc_ids[node]
            tours[tid] = int(plan["visits_this_tour_before_visit"]) + 1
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


def simulate_routes_rl_timing(day_pack: dict, routes: dict) -> tuple[list[dict], dict, list[dict]]:
    """Replay OR-Tools routes with the same timing and multi-trip rules as the RL env."""
    loc_ids = day_pack["loc_ids"]
    offset = day_pack["patient_offset"]
    df_day = day_pack["df_day"]
    day = day_pack["day"]
    visits = []
    returns = []
    total_travel = 0
    total_late = 0
    travel_fn = lambda a, b, d=day: travel_minutes(d, a, b)

    for tid in day_pack["team_ids"]:
        pos = DEPOT_ID
        clock = DAY_START
        tour_load = 0
        tour_index = 1
        left_depot = False
        for order, p_idx in enumerate(routes[tid], start=1):
            node = offset + p_idx
            pat_pos = loc_ids[node]
            row = df_day.iloc[p_idx]
            w_start = parse_hhmm(row["window_start"])
            w_end = parse_hhmm(row["window_end"])
            care = int(row["estimated_care_time"])
            plan = plan_patient_leg(travel_fn, pos, pat_pos, clock, w_start, tour_load)
            return_before = ""
            if plan["return_event"] is not None:
                ev = plan["return_event"]
                return_before = str(ev["reason"])
                returns.append(
                    {
                        "day": day,
                        "team_id": tid,
                        "kind": "mid_day",
                        "reason": return_before,
                        "before_patient": row["patient_id"],
                        **ev,
                    }
                )
                total_travel += int(ev["travel_to_depot"]) + int(ev["travel_depot_to_patient"])
                clock = int(ev["leave_depot"])
                pos = DEPOT_ID
                tour_load = 0
                tour_index += 1
            travel = int(plan["direct_travel"] if plan["return_event"] is None else plan["return_event"]["travel_depot_to_patient"])
            if plan["return_event"] is None:
                total_travel += int(plan["direct_travel"])
            arrival = clock + (int(plan["direct_travel"]) if plan["return_event"] is None else int(plan["return_event"]["travel_depot_to_patient"]))
            # Use planned arrival (includes reload wait already applied to clock).
            arrival = int(plan["arrival_before_wait"])
            if arrival < w_start:
                arrival = w_start
            late = max(0, arrival - w_end)
            end_time = arrival + care
            in_window = w_start <= arrival <= w_end
            total_late += late
            visits.append(
                {
                    "day": int(row["day"]),
                    "patient_id": row["patient_id"],
                    "team_id": tid,
                    "arrival_time": arrival,
                    "end_time": end_time,
                    "travel_time": int(plan["travel_min"]),
                    "care_time": care,
                    "window_start": w_start,
                    "window_end": w_end,
                    "is_in_window": bool(in_window),
                    "order_in_day_for_team": order,
                    "return_before": return_before,
                    "tour_index": tour_index,
                    "visits_this_tour": tour_load + 1,
                    "solver": "ortools",
                }
            )
            pos = pat_pos
            clock = end_time
            tour_load += 1
            left_depot = True
        if left_depot and pos != DEPOT_ID:
            ret = travel_minutes(day, pos, DEPOT_ID)
            total_travel += ret
            arrival_base = clock + ret
            total_late += max(0, arrival_base - WORKING_DAY_END)
            returns.append(
                {
                    "day": day,
                    "team_id": tid,
                    "kind": "end_of_day",
                    "reason": "end_of_day",
                    "before_patient": "",
                    "depart_time": int(clock),
                    "arrival_depot": int(arrival_base),
                    "leave_depot": int(arrival_base),
                    "travel_to_depot": int(ret),
                    "reload_minutes": 0,
                    "travel_depot_to_patient": 0,
                }
            )

    replay_objective = total_travel + LATE_PENALTY_PER_MIN * total_late
    mid = [r for r in returns if r["kind"] == "mid_day"]
    return visits, {
        "total_travel": total_travel,
        "total_late_min": total_late,
        "replay_objective": replay_objective,
        "retornos_midday": len(mid),
        "retornos_reload": sum(1 for r in mid if r["reason"] == "reload"),
        "retornos_idle": sum(1 for r in mid if r["reason"] == "idle"),
        "retornos_fin_jornada": sum(1 for r in returns if r["kind"] == "end_of_day"),
        "equipos_con_retorno_midday": len({r["team_id"] for r in mid}),
    }, returns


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
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")

    methods = ["RL", "OR-Tools"]
    pcts = [summary["rl_ventana_pct"], summary["ortools_ventana_pct"]]
    colors = [COLORS["rl"], COLORS["ortools"]]
    bars = axes[1].bar(methods, pcts, color=colors, width=0.55)
    axes[1].set_ylim(0, 118)
    axes[1].set_ylabel("% en ventana")
    axes[1].set_title("Agregado 20 días")
    for bar, pct, cov in zip(bars, pcts, [summary["rl_coverage_pct"], summary["ortools_coverage_pct"]]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            min(bar.get_height() + 2.0, 108),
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
    data_all, teams_info, routing_meta = prepare_scenario(force=False)
    rl_stats = load_rl_day_stats()
    rl_by_day = rl_stats.set_index("dia")

    day_rows = []
    all_visits = []
    all_returns = []
    solver_rows = []

    days = sorted(data_all["day"].unique())
    print(
        f"OR-Tools VRP-TW baseline on {len(days)} days "
        f"({len(data_all)} patients, {len(teams_info)} teams), seed={GLOBAL_SEED} "
        f"· {DEPOT_NAME} · {CITY_NAME} · routing={routing_meta.get('backend')}"
    )

    for day in days:
        df_day = data_all[data_all["day"] == day].copy().reset_index(drop=True)
        pack = build_day_locations(df_day, teams_info)
        result = solve_day_vrptw(pack, time_limit_s=time_limit_s, seed=GLOBAL_SEED + int(day))
        visits, replay, returns = simulate_routes_rl_timing(pack, result["routes"])
        all_visits.extend(visits)
        all_returns.extend(returns)

        ok = sum(1 for v in visits if v["is_in_window"])
        covered = len(visits)
        demand = len(df_day)
        rl_ok = int(rl_by_day.loc[day, "visitas_cumplidas_ventana"]) if day in rl_by_day.index else None
        rl_cov = int(rl_by_day.loc[day, "pacientes_atendidos_final"]) if day in rl_by_day.index else None
        rl_ret = int(rl_by_day.loc[day, "retornos_midday"]) if day in rl_by_day.index and "retornos_midday" in rl_by_day.columns else None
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
                "ortools_retornos_midday": int(replay["retornos_midday"]),
                "ortools_retornos_reload": int(replay["retornos_reload"]),
                "ortools_retornos_idle": int(replay["retornos_idle"]),
                "ortools_retornos_fin_jornada": int(replay["retornos_fin_jornada"]),
                "demand": demand,
                "rl_in_window": rl_ok,
                "rl_coverage": rl_cov,
                "rl_retornos_midday": rl_ret,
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
            f"in-window={ok}/{covered}  mid-returns={replay['retornos_midday']}  "
            f"runtime={result['runtime_s']:.2f}s  RL={rl_ok}/15"
        )

        if int(day) == 1:
            plot_solution_map(
                pd.DataFrame(visits),
                df_day,
                teams_info,
                1,
                save_path=FIG_DIR / "mapa_solucion_ortools_dia1.png",
                title_prefix="OR-Tools VRP-TW",
                cache_prefix="ortools",
            )
            write_solution_html(
                pd.DataFrame(visits),
                df_day,
                teams_info,
                1,
                FIG_DIR / "mapa_solucion_ortools_dia1.html",
                title_prefix="OR-Tools VRP-TW",
                cache_prefix="ortools",
            )

    df_cmp = pd.DataFrame(day_rows)
    df_visits = pd.DataFrame(all_visits)
    df_returns = pd.DataFrame(all_returns)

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
        "model": "single-depot multi-trip VRPTW soft time windows (OR-Tools routing)",
        "travel_model": "OSM drive-network minutes — same cached matrix as RL env",
        "city": CITY_NAME,
        "depot": DEPOT_NAME,
        "routing_backend": routing_meta.get("backend"),
        "multi_trip": routing_meta.get("multi_trip"),
        "ortools_status_counts": df_cmp["ortools_status"].value_counts().to_dict(),
        "ortools_ventana_pct": round(100.0 * ort_ok / ort_vis, 1) if ort_vis else 0.0,
        "ortools_in_window": ort_ok,
        "ortools_visits": ort_vis,
        "ortools_coverage_pct": round(100.0 * ort_cov / demand_total, 1) if demand_total else 0.0,
        "ortools_mean_objective": float(np.nanmean(df_cmp["ortools_objective"].astype(float))),
        "ortools_total_runtime_s": float(df_cmp["ortools_runtime_s"].sum()),
        "ortools_mean_runtime_s": float(df_cmp["ortools_runtime_s"].mean()),
        "ortools_retornos_midday": int(df_cmp["ortools_retornos_midday"].sum()),
        "ortools_retornos_reload": int(df_cmp["ortools_retornos_reload"].sum()),
        "ortools_retornos_idle": int(df_cmp["ortools_retornos_idle"].sum()),
        "ortools_retornos_fin_jornada": int(df_cmp["ortools_retornos_fin_jornada"].sum()),
        "rl_ventana_pct": round(100.0 * rl_ok / demand_total, 1) if demand_total else 0.0,
        "rl_in_window": rl_ok,
        "rl_visits": demand_total,
        "rl_coverage_pct": round(100.0 * rl_cov / demand_total, 1) if demand_total else 0.0,
        "rl_retornos_midday": int(df_cmp["rl_retornos_midday"].fillna(0).sum()) if "rl_retornos_midday" in df_cmp else None,
        "delta_ventana_pp": None,
        "late_penalty_per_min": LATE_PENALTY_PER_MIN,
        "drop_penalty": DROP_PENALTY,
        "time_limit_s_per_day": time_limit_s,
        "max_visits_per_tour": MAX_VISITS_PER_TOUR,
        "reload_minutes": RELOAD_MINUTES,
        "caveats": [
            "OR-Tools minimizes travel + soft lateness (+ soft return overtime); RL maximizes a shaped reward (in-window bonuses, travel/late/wait/overtime penalties).",
            "In-window % for OR-Tools is measured by replaying routes with the RL timing and multi-trip rules.",
            "A mid-day return happens after 3 visits on a tour (reload) or when the next window wait is at least 40 minutes and the hospital detour stays feasible.",
            "Every team that left the hospital returns at the end of the day.",
            "Soft TW allows late service so coverage can match RL; hard TW would drop more visits.",
            "Team-type A/B compatibility is enforced via VehicleVar (compatible vehicles + unperformed sentinel).",
            "On some days the solver drops patients despite high drop penalty; an EDD repair restores full coverage for fair comparison.",
        ],
    }
    summary["delta_ventana_pp"] = round(summary["ortools_ventana_pct"] - summary["rl_ventana_pct"], 1)

    plot_comparison(df_cmp, summary, FIG_DIR / "comparacion_ortools_vs_rl.png")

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
    if not df_returns.empty:
        df_returns.to_csv(DATA_DIR / "retornos_ortools_hhc.csv", index=False)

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
    print(
        f"OR-Tools returns: mid-day={summary['ortools_retornos_midday']} "
        f"(reload={summary['ortools_retornos_reload']}, idle={summary['ortools_retornos_idle']}) "
        f"end-of-day={summary['ortools_retornos_fin_jornada']}"
    )
    print(f"OR-Tools mean objective={summary['ortools_mean_objective']:.1f}  "
          f"total runtime={summary['ortools_total_runtime_s']:.2f}s  "
          f"(mean {summary['ortools_mean_runtime_s']:.2f}s/day)")
    print("Figures →", FIG_DIR)
    print("Metrics  →", DATA_DIR / "ortools_baseline_metrics.json")
    return payload


if __name__ == "__main__":
    main()
