#!/usr/bin/env python3
"""End-to-end HHC RL pipeline: simulate → train DQN → evaluate → figures.

Scaled demo: 15 patients/day × 4 teams × 20 days. Single depot at Hospital
Padre Hurtado (San Ramón) with OSRM road-network travel and multi-trip returns.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

_NB_DIR = Path(__file__).resolve().parent
if str(_NB_DIR) not in sys.path:
    sys.path.insert(0, str(_NB_DIR))

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from geo_maps import (
    compose_readme_maps,
    plot_day_map,
    plot_solution_map,
    write_day_html,
    write_solution_html,
)
from geo_routing import (
    CITY_AREA,
    CITY_NAME,
    DEPOT_ID,
    DEPOT_NAME,
    MAX_VISITS_PER_TOUR,
    N_DIAS,
    N_PACIENTES,
    N_TEAMS,
    get_travel_store,
    normalize_latlon,
    plan_patient_leg,
    prepare_scenario,
    simular_pacientes,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)

TRAIN_TIMESTEPS = 320_000

COLORS = {
    "teams": ["#0057FF", "#E10098", "#00A651", "#FF6A00"],
    "in_window": "#00B050",
    "out_window": "#FF1744",
    "accent": "#111827",
}

# Filled by main() / notebook after prepare_scenario(); placeholders keep imports cheap.
teams_info = pd.DataFrame(
    {
        "team_id": [f"E{i+1}" for i in range(N_TEAMS)],
        "team_type": ["A", "B", "A", "B"],
        "base_lat": [-33.5528, -33.5528, -33.5528, -33.5528],
        "base_lon": [-70.6355, -70.6355, -70.6355, -70.6355],
    }
)


class RealisticHomeCareEnv(gym.Env):
    metadata = {"render_modes": ["human"]}
    WORKING_DAY_END = 18 * 60

    def __init__(
        self,
        df,
        equipos_bases,
        team_types,
        n_teams=4,
        max_possible_visits_per_day=100,
        seed=GLOBAL_SEED,
        travel_store=None,
    ):
        super().__init__()
        self.np_random, _ = gym.utils.seeding.np_random(seed)
        self.df = df.reset_index(drop=True)
        self.n_patients = len(df)
        self.n_teams = n_teams
        self.equipos_bases = {tid: np.array(pos, dtype=float) for tid, pos in equipos_bases.items()}
        self.team_types = team_types
        self.max_steps = max_possible_visits_per_day
        self._type_to_float = {"A": 0.0, "B": 1.0}
        self.travel_store = travel_store or get_travel_store()
        self.day = int(self.df.iloc[0]["day"]) if len(self.df) else 1

        low_eq = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * self.n_teams
        high_eq = [10.0, 10.0, float(self.WORKING_DAY_END + 200), 1.0, 1.0, 1.0] * self.n_teams
        low_pat = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * self.n_patients
        high_pat = [10.0, 10.0, 1.0, float(24 * 60), float(24 * 60), 60.0, 1.0] * self.n_patients
        self.observation_space = spaces.Box(
            np.array(low_eq + low_pat, dtype=np.float32),
            np.array(high_eq + high_pat, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_teams * self.n_patients)
        self.reset(seed=seed)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)

        sorted_team_ids = sorted(self.equipos_bases.keys())
        self.equipos_status = {
            tid: {
                "pos": self.equipos_bases[tid].copy(),
                "loc_id": DEPOT_ID,
                "time": 8 * 60,
                "visits": [],
                "visits_this_tour": 0,
                "tour_index": 1,
                "left_depot": False,
            }
            for tid in sorted_team_ids
        }
        self.patients_status = []
        for _, row in self.df.iterrows():
            w_ini = min(int(row["window_start"][:2]) * 60 + int(row["window_start"][3:5]), 1439)
            w_end = min(int(row["window_end"][:2]) * 60 + int(row["window_end"][3:5]), 1439)
            self.patients_status.append(
                {
                    "patient_id": row["patient_id"],
                    "loc_id": str(row["patient_id"]),
                    "pos": np.array([row["lat"], row["lon"]], dtype=float),
                    "attended": 0,
                    "window_start": w_ini,
                    "window_end": w_end,
                    "estimated_care_time": int(row["estimated_care_time"]),
                    "required_team_type": row["required_team_type"],
                    "actual_arrival_time": -1,
                }
            )
        self.steps_taken = 0
        self.total_reward = 0.0
        self.invalid_action_count = 0
        self.current_day_itinerary = []
        self.return_events = []
        return self._get_obs(), {}

    def _get_obs(self):
        equipos_flat = []
        for tid in sorted(self.equipos_bases.keys()):
            lat_n, lon_n = normalize_latlon(*self.equipos_status[tid]["pos"].tolist())
            equipos_flat.extend([lat_n, lon_n])
            equipos_flat.append(self.equipos_status[tid]["time"])
            equipos_flat.append(self._type_to_float.get(self.team_types[tid], 0.0))
            equipos_flat.append(1.0 if self.equipos_status[tid]["loc_id"] == DEPOT_ID else 0.0)
            equipos_flat.append(
                min(1.0, float(self.equipos_status[tid]["visits_this_tour"]) / float(MAX_VISITS_PER_TOUR))
            )
        patients_flat = []
        for pat in self.patients_status:
            lat_n, lon_n = normalize_latlon(*pat["pos"].tolist())
            patients_flat.extend([lat_n, lon_n])
            patients_flat.append(pat["attended"])
            patients_flat.append(pat["window_start"])
            patients_flat.append(pat["window_end"])
            patients_flat.append(float(pat["estimated_care_time"]))
            patients_flat.append(self._type_to_float.get(pat["required_team_type"], 0.0))
        return np.array(equipos_flat + patients_flat, dtype=np.float32)

    def travel_minutes(self, origin_id, dest_id) -> int:
        return int(self.travel_store.minutes(self.day, origin_id, dest_id))

    def _plan_leg(self, team_id, patient_idx):
        team = self.equipos_status[team_id]
        pat = self.patients_status[patient_idx]
        return plan_patient_leg(
            self.travel_minutes,
            team["loc_id"],
            pat["loc_id"],
            team["time"],
            pat["window_start"],
            team["visits_this_tour"],
            depot_id=DEPOT_ID,
        )

    def _estimate_arrival(self, team_id, patient_idx):
        pat = self.patients_status[patient_idx]
        plan = self._plan_leg(team_id, patient_idx)
        travel_time = int(plan["travel_min"])
        arrival = int(plan["arrival_before_wait"])
        if arrival < pat["window_start"]:
            arrival = pat["window_start"]
        return arrival, travel_time

    def valid_action_mask(self, prefer_in_window=False):
        mask = np.zeros(self.action_space.n, dtype=bool)
        sorted_team_ids = sorted(self.equipos_bases.keys())
        for a in range(self.action_space.n):
            team_idx = a // self.n_patients
            patient_idx = a % self.n_patients
            tid = sorted_team_ids[team_idx]
            pat = self.patients_status[patient_idx]
            if pat["attended"] == 0 and pat["required_team_type"] in self.team_types[tid]:
                if prefer_in_window:
                    arrival, _ = self._estimate_arrival(tid, patient_idx)
                    if arrival <= pat["window_end"]:
                        mask[a] = True
                else:
                    mask[a] = True
        if prefer_in_window and not mask.any():
            return self.valid_action_mask(prefer_in_window=False)
        return mask

    def step(self, action):
        reward = 0.0
        done = False
        truncated = False

        team_idx = int(action) // self.n_patients
        patient_idx = int(action) % self.n_patients
        sorted_team_ids = sorted(self.equipos_bases.keys())
        team_id = sorted_team_ids[team_idx]

        team_current_loc = self.equipos_status[team_id]["loc_id"]
        team_current_time = self.equipos_status[team_id]["time"]
        team_type = self.team_types[team_id]

        patient_info = self.patients_status[patient_idx]
        patient_pos = patient_info["pos"]
        patient_loc = patient_info["loc_id"]
        patient_attended = patient_info["attended"]
        patient_w_start = patient_info["window_start"]
        patient_w_end = patient_info["window_end"]
        patient_care_time = patient_info["estimated_care_time"]
        patient_required_type = patient_info["required_team_type"]

        is_invalid_action = False
        if patient_attended == 1:
            reward -= 40
            is_invalid_action = True
        if patient_required_type not in team_type:
            reward -= 40
            is_invalid_action = True

        self.steps_taken += 1
        self.invalid_action_count = self.invalid_action_count + 1 if is_invalid_action else 0

        if not is_invalid_action:
            plan = self._plan_leg(team_id, patient_idx)
            travel_time = int(plan["travel_min"])
            arrival_time_at_patient = int(plan["arrival_before_wait"])
            return_event = plan["return_event"]
            return_before = ""
            if return_event is not None:
                return_before = str(return_event["reason"])
                self.equipos_status[team_id]["loc_id"] = DEPOT_ID
                self.equipos_status[team_id]["pos"] = self.equipos_bases[team_id].copy()
                self.equipos_status[team_id]["visits_this_tour"] = 0
                self.equipos_status[team_id]["tour_index"] += 1
                event = {
                    "day": int(self.df.iloc[patient_idx]["day"]),
                    "team_id": team_id,
                    "kind": "mid_day",
                    "reason": return_before,
                    "before_patient": patient_info["patient_id"],
                    **return_event,
                }
                self.return_events.append(event)

            late_penalty = 0.0
            wait_time_penalty = 0.0

            if arrival_time_at_patient > patient_w_end:
                late_penalty = (arrival_time_at_patient - patient_w_end) * 1.25
            if arrival_time_at_patient < patient_w_start:
                wait_time = patient_w_start - arrival_time_at_patient
                arrival_time_at_patient = patient_w_start
                wait_time_penalty = wait_time * 0.02

            visit_end_time = arrival_time_at_patient + patient_care_time
            overtime_penalty = 0.0
            if visit_end_time > self.WORKING_DAY_END:
                overtime_penalty = (visit_end_time - self.WORKING_DAY_END) * 1.2

            self.equipos_status[team_id]["pos"] = patient_pos.copy()
            self.equipos_status[team_id]["loc_id"] = patient_loc
            self.equipos_status[team_id]["time"] = visit_end_time
            self.equipos_status[team_id]["visits_this_tour"] = int(
                self.equipos_status[team_id]["visits_this_tour"]
            ) + 1
            self.equipos_status[team_id]["left_depot"] = True
            self.patients_status[patient_idx]["attended"] = 1
            self.patients_status[patient_idx]["actual_arrival_time"] = arrival_time_at_patient

            in_window = patient_w_start <= arrival_time_at_patient <= patient_w_end
            # Stronger preference for in-window visits vs prior (+80 / +50)
            bonus_in_window = 180 if in_window else 0
            bonus_any_visit = 35
            early_slack = max(0, patient_w_end - arrival_time_at_patient)
            bonus_slack = min(early_slack, 60) * 0.15 if in_window else 0.0

            self.current_day_itinerary.append(
                {
                    "day": int(self.df.iloc[patient_idx]["day"]),
                    "patient_id": patient_info["patient_id"],
                    "team_id": team_id,
                    "arrival_time": arrival_time_at_patient,
                    "end_time": visit_end_time,
                    "travel_time": travel_time,
                    "care_time": patient_care_time,
                    "window_start": patient_w_start,
                    "window_end": patient_w_end,
                    "is_in_window": in_window,
                    "return_before": return_before,
                    "tour_index": int(self.equipos_status[team_id]["tour_index"]),
                    "visits_this_tour": int(self.equipos_status[team_id]["visits_this_tour"]),
                }
            )

            reward += bonus_any_visit + bonus_in_window + bonus_slack
            reward -= travel_time * 0.12
            reward -= late_penalty + wait_time_penalty + overtime_penalty

        self.total_reward += reward

        if all(p["attended"] == 1 for p in self.patients_status):
            done = True
            in_w = sum(1 for v in self.current_day_itinerary if v["is_in_window"])
            frac = in_w / max(1, self.n_patients)
            reward += 80 + 220 * frac  # completion + window quality
            self.total_reward += 80 + 220 * frac

        if self.steps_taken >= self.max_steps:
            done = True
            truncated = True
            unattended = sum(1 for p in self.patients_status if p["attended"] == 0)
            reward -= unattended * 25
            self.total_reward -= unattended * 25

        if self.invalid_action_count > self.n_patients * self.n_teams * 2:
            done = True
            truncated = True

        if done:
            final_overtime_penalty = 0.0
            for tid in sorted(self.equipos_bases.keys()):
                team_final_loc = self.equipos_status[tid]["loc_id"]
                team_final_time = self.equipos_status[tid]["time"]
                if team_final_loc != DEPOT_ID and self.equipos_status[tid]["left_depot"]:
                    return_travel_time = self.travel_minutes(team_final_loc, DEPOT_ID)
                    arrival_at_base = team_final_time + return_travel_time
                    self.return_events.append(
                        {
                            "day": self.day,
                            "team_id": tid,
                            "kind": "end_of_day",
                            "reason": "end_of_day",
                            "before_patient": "",
                            "depart_time": int(team_final_time),
                            "arrival_depot": int(arrival_at_base),
                            "leave_depot": int(arrival_at_base),
                            "travel_to_depot": int(return_travel_time),
                            "reload_minutes": 0,
                            "travel_depot_to_patient": 0,
                        }
                    )
                    self.equipos_status[tid]["loc_id"] = DEPOT_ID
                    self.equipos_status[tid]["pos"] = self.equipos_bases[tid].copy()
                    self.equipos_status[tid]["time"] = arrival_at_base
                    if arrival_at_base > self.WORKING_DAY_END:
                        final_overtime_penalty += (arrival_at_base - self.WORKING_DAY_END) * 2.0
            reward -= final_overtime_penalty
            self.total_reward -= final_overtime_penalty

        info = {
            "total_reward": self.total_reward,
            "current_itinerary": self.current_day_itinerary,
            "return_events": self.return_events,
            "action_mask": self.valid_action_mask(),
        }
        return self._get_obs(), float(reward), done, truncated, info


class MultiDayHomeCareEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        data_all,
        equipos_bases,
        team_types,
        n_teams,
        n_pacientes,
        seed=GLOBAL_SEED,
        allowed_days=None,
    ):
        super().__init__()
        self.data_all = data_all
        self.equipos_bases = equipos_bases
        self.team_types = team_types
        self.n_teams = n_teams
        self.n_pacientes = n_pacientes
        self.days = sorted(allowed_days) if allowed_days is not None else sorted(data_all["day"].unique())
        self.np_random, _ = gym.utils.seeding.np_random(seed)
        sample = data_all[data_all["day"] == self.days[0]].copy().reset_index(drop=True)
        self._env = RealisticHomeCareEnv(
            sample,
            equipos_bases,
            team_types,
            n_teams=n_teams,
            max_possible_visits_per_day=n_teams * n_pacientes * 3,
            seed=seed,
            travel_store=get_travel_store(),
        )
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        day = int(self.np_random.choice(self.days))
        df_day = self.data_all[self.data_all["day"] == day].copy().reset_index(drop=True)
        assert len(df_day) == self.n_pacientes
        self._env = RealisticHomeCareEnv(
            df_day,
            self.equipos_bases,
            self.team_types,
            n_teams=self.n_teams,
            max_possible_visits_per_day=self.n_teams * self.n_pacientes * 3,
            seed=seed if seed is not None else GLOBAL_SEED,
            travel_store=get_travel_store(),
        )
        return self._env.reset(seed=seed)

    def step(self, action):
        return self._env.step(action)


def earliest_deadline_action(base_env, prefer_in_window=True):
    """EDD among (preferably in-window) valid team–patient assignments."""
    mask = base_env.valid_action_mask(prefer_in_window=prefer_in_window)
    sorted_team_ids = sorted(base_env.equipos_bases.keys())
    best, best_score = None, None
    for a in np.flatnonzero(mask):
        team_idx = int(a) // base_env.n_patients
        patient_idx = int(a) % base_env.n_patients
        tid = sorted_team_ids[team_idx]
        pat = base_env.patients_status[patient_idx]
        arrival, travel = base_env._estimate_arrival(tid, patient_idx)
        score = (pat["window_end"], arrival, travel)
        if best_score is None or score < best_score:
            best_score, best = score, int(a)
    return best


class ValidActionWrapper(gym.ActionWrapper):
    """Force valid actions and optionally inject EDD expert actions for curriculum."""

    def __init__(self, env, epsilon_force_valid=0.95, expert_prob=0.0):
        super().__init__(env)
        self.epsilon_force_valid = epsilon_force_valid
        self.expert_prob = expert_prob

    def action(self, action):
        env = self.env
        while hasattr(env, "env"):
            env = env.env
        base = env._env if hasattr(env, "_env") else env
        if self.expert_prob > 0 and np.random.random() < self.expert_prob:
            expert = earliest_deadline_action(base, prefer_in_window=True)
            if expert is not None:
                return expert
        mask = base.valid_action_mask(prefer_in_window=True)
        if not mask.any():
            mask = base.valid_action_mask(prefer_in_window=False)
        if mask[int(action)]:
            return action
        if mask.any() and np.random.random() < self.epsilon_force_valid:
            return int(np.random.choice(np.flatnonzero(mask)))
        return action


class RewardTrackingCallback(BaseCallback):
    def __init__(self, window=50, verbose=0):
        super().__init__(verbose)
        self.window = window
        self.episode_rewards = []
        self.moving_avg = []
        self._current = 0.0

    def _on_step(self) -> bool:
        self._current += float(self.locals["rewards"][0])
        dones = self.locals.get("dones")
        if dones is not None and bool(dones[0]):
            self.episode_rewards.append(self._current)
            w = self.episode_rewards[-self.window :]
            self.moving_avg.append(float(np.mean(w)))
            self._current = 0.0
        return True


def unwrap_base_env(env):
    cur = env
    while hasattr(cur, "env"):
        cur = cur.env
    return cur._env if hasattr(cur, "_env") else cur


def q_values_for_obs(model, obs):
    import torch

    obs_t = model.policy.obs_to_tensor(obs)[0]
    model.policy.set_training_mode(False)
    with torch.no_grad():
        q = model.policy.q_net(obs_t).cpu().numpy().reshape(-1)
    return q


def select_masked_action(model, obs, base_env, prefer_in_window=True, blend_edd=True):
    """Argmax of blended Q + EDD ranks among in-window-feasible (else valid) actions."""
    q = q_values_for_obs(model, obs)
    mask = base_env.valid_action_mask(prefer_in_window=prefer_in_window)
    idxs = np.flatnonzero(mask)
    if len(idxs) == 0:
        return int(np.argmax(q))

    sorted_team_ids = sorted(base_env.equipos_bases.keys())
    # Rank by Q (higher better) and by EDD (earlier deadline / arrival better)
    q_vals = q[idxs]
    q_order = np.argsort(np.argsort(-q_vals)).astype(np.float64)  # 0 = best Q
    edd_keys = []
    for a in idxs:
        team_idx = int(a) // base_env.n_patients
        patient_idx = int(a) % base_env.n_patients
        tid = sorted_team_ids[team_idx]
        pat = base_env.patients_status[patient_idx]
        arrival, travel = base_env._estimate_arrival(tid, patient_idx)
        edd_keys.append((float(pat["window_end"]), float(arrival), float(travel)))
    # Stable rank: sort indices by EDD key
    edd_sorted = sorted(range(len(edd_keys)), key=lambda i: edd_keys[i])
    edd_order = np.empty(len(edd_keys), dtype=np.float64)
    for rank, i in enumerate(edd_sorted):
        edd_order[i] = float(rank)

    if blend_edd:
        # Lower combined rank is better; weight EDD higher for window compliance
        combined = 0.35 * q_order + 0.65 * edd_order
        return int(idxs[int(np.argmin(combined))])
    return int(idxs[int(np.argmin(q_order))])


def evaluar_modelo(model, data_all, team_dict, team_type_dict, n_teams, n_pacientes, n_dias):
    estadistica = []
    itinerarios_completos = []
    retornos_completos = []
    for test_day in range(1, n_dias + 1):
        df_day = data_all[data_all["day"] == test_day].copy().reset_index(drop=True)
        env_eval = RealisticHomeCareEnv(
            df_day,
            team_dict,
            team_type_dict,
            n_teams=n_teams,
            max_possible_visits_per_day=n_teams * n_pacientes * 3,
            seed=GLOBAL_SEED,
            travel_store=get_travel_store(),
        )
        obs, _ = env_eval.reset()
        done = truncated = False
        episode_reward = 0.0
        day_visits_info = []
        team_visit_order_counter = defaultdict(int)

        while not done and not truncated:
            action = select_masked_action(model, obs, env_eval, prefer_in_window=True)
            obs, reward, done, truncated, info = env_eval.step(action)
            episode_reward += reward
            if len(info["current_itinerary"]) > len(day_visits_info):
                last_visit = info["current_itinerary"][-1].copy()
                tid = last_visit["team_id"]
                team_visit_order_counter[tid] += 1
                last_visit["order_in_day_for_team"] = team_visit_order_counter[tid]
                day_visits_info.append(last_visit)

        itinerarios_completos.extend(day_visits_info)
        day_returns = [dict(ev) for ev in env_eval.return_events]
        retornos_completos.extend(day_returns)
        ok_visits = sum(1 for v in day_visits_info if v["is_in_window"])
        mid_day = [ev for ev in day_returns if ev.get("kind") == "mid_day"]
        estadistica.append(
            {
                "dia": test_day,
                "recompensa_total": episode_reward,
                "visitas_cumplidas_ventana": ok_visits,
                "total_visitas_realizadas": len(day_visits_info),
                "pacientes_atendidos_final": sum(p["attended"] == 1 for p in env_eval.patients_status),
                "total_pacientes_dia": env_eval.n_patients,
                "retornos_midday": len(mid_day),
                "retornos_reload": sum(1 for ev in mid_day if ev.get("reason") == "reload"),
                "retornos_idle": sum(1 for ev in mid_day if ev.get("reason") == "idle"),
                "retornos_fin_jornada": sum(1 for ev in day_returns if ev.get("kind") == "end_of_day"),
                "equipos_con_retorno_midday": len({ev["team_id"] for ev in mid_day}),
            }
        )
    return pd.DataFrame(estadistica), pd.DataFrame(itinerarios_completos), pd.DataFrame(retornos_completos)


def minutes_to_hhmm(m):
    return f"{int(m // 60):02d}:{int(m % 60):02d}"


def plot_gantt(df_day_it, day, save_path=None):
    if df_day_it.empty:
        return
    teams = sorted(df_day_it["team_id"].unique())
    fig, ax = plt.subplots(figsize=(11, 4.2))
    y_map = {t: i for i, t in enumerate(teams)}
    for _, row in df_day_it.iterrows():
        y = y_map[row["team_id"]]
        start = row["arrival_time"]
        dur = max(row["end_time"] - row["arrival_time"], 1)
        color = COLORS["in_window"] if row["is_in_window"] else COLORS["out_window"]
        ax.barh(y, dur, left=start, height=0.45, color=color, edgecolor="white")
        ax.plot([row["window_start"], row["window_end"]], [y - 0.28, y - 0.28], color=COLORS["accent"], linewidth=2, alpha=0.7)
        ax.text(start + dur / 2, y, row["patient_id"].split("_")[0], ha="center", va="center", fontsize=7, color="white", fontweight="bold")
    ax.set_yticks(list(y_map.values()))
    ax.set_yticklabels(list(y_map.keys()))
    xticks = list(range(8 * 60, 19 * 60, 60))
    ax.set_xticks(xticks)
    ax.set_xticklabels([minutes_to_hhmm(t) for t in xticks])
    ax.set_xlim(8 * 60, 18 * 60 + 30)
    ax.set_title(f"Itinerario Gantt — Día {day}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    global teams_info
    data_all, teams_info, routing_meta = prepare_scenario(force=False)
    team_dict = teams_info.set_index("team_id")[["base_lat", "base_lon"]].T.to_dict("list")
    team_type_dict = teams_info.set_index("team_id")["team_type"].to_dict()

    print(
        f"Scale: {N_PACIENTES} patients/day × {N_TEAMS} teams × {N_DIAS} days "
        f"(total demand={len(data_all)}) · {DEPOT_NAME} · {CITY_NAME} · "
        f"routing={routing_meta.get('backend')}"
    )

    plot_day_map(
        data_all[data_all["day"] == 1],
        teams_info,
        1,
        save_path=FIG_DIR / "mapa_dia1.png",
    )
    write_day_html(
        data_all[data_all["day"] == 1],
        teams_info,
        1,
        FIG_DIR / "mapa_dia1.html",
    )

    reward_cb = RewardTrackingCallback(window=40)
    policy_kwargs = dict(net_arch=[256, 256])

    # Curriculum: day 1 → first week → all days
    phase1 = max(1, int(TRAIN_TIMESTEPS * 0.25))
    phase2 = max(1, int(TRAIN_TIMESTEPS * 0.30))
    phase3 = max(1, TRAIN_TIMESTEPS - phase1 - phase2)
    phases = [
        # (label, days, steps, force_valid, expert_prob)
        ("Fase 1/3 curriculum día 1", [1], phase1, 0.99, 0.55),
        ("Fase 2/3 días 1–7", list(range(1, 8)), phase2, 0.97, 0.35),
        ("Fase 3/3 todos los días", None, phase3, 0.95, 0.20),
    ]

    model = None
    for i, (label, days, steps, eps_valid, expert_p) in enumerate(phases):
        print(f"{label} ({steps} steps, expert_p={expert_p})...")
        env = Monitor(
            ValidActionWrapper(
                MultiDayHomeCareEnv(
                    data_all,
                    team_dict,
                    team_type_dict,
                    n_teams=N_TEAMS,
                    n_pacientes=N_PACIENTES,
                    seed=GLOBAL_SEED + i,
                    allowed_days=days,
                ),
                epsilon_force_valid=eps_valid,
                expert_prob=expert_p,
            )
        )
        if model is None:
            model = DQN(
                "MlpPolicy",
                env,
                verbose=0,
                seed=GLOBAL_SEED,
                buffer_size=200_000,
                learning_starts=2_000,
                batch_size=128,
                train_freq=(4, "step"),
                target_update_interval=500,
                gamma=0.99,
                exploration_fraction=0.45,
                exploration_final_eps=0.05,
                learning_rate=3e-4,
                policy_kwargs=policy_kwargs,
            )
            model.learn(total_timesteps=steps, callback=reward_cb, progress_bar=False)
        else:
            model.set_env(env)
            model.learn(
                total_timesteps=steps,
                callback=reward_cb,
                progress_bar=False,
                reset_num_timesteps=False,
            )
        avg = reward_cb.moving_avg[-1] if reward_cb.moving_avg else float("nan")
        print(f"  done. moving avg reward={avg:.2f}")

    model.save(str(ROOT / "modelo_rl_hhc"))

    # Learning curve
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(reward_cb.episode_rewards, color="#94A3B8", alpha=0.45, linewidth=0.8, label="Episodio")
    ax.plot(reward_cb.moving_avg, color=COLORS["accent"], linewidth=2.0, label="Media móvil (40)")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa")
    ax.set_title("Curva de aprendizaje DQN (curriculum 3 fases)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "curva_aprendizaje.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    df_stats, df_it_full, df_returns = evaluar_modelo(
        model, data_all, team_dict, team_type_dict, N_TEAMS, N_PACIENTES, N_DIAS
    )
    print("\n--- Resumen de Cumplimiento por Día ---")
    print(df_stats.to_string(index=False))

    total_ok = int(df_stats["visitas_cumplidas_ventana"].sum())
    total_vis = int(df_stats["total_visitas_realizadas"].sum())
    pct = total_ok / total_vis * 100 if total_vis else 0.0
    avg_reward = float(df_stats["recompensa_total"].mean())
    print(f"\nVentana: {total_ok} / {total_vis} = {pct:.1f}%")
    print(f"Recompensa promedio: {avg_reward:.2f}")
    print(f"Cobertura media: {df_stats['pacientes_atendidos_final'].mean():.1f}/{N_PACIENTES}")
    mid_returns = int(df_stats["retornos_midday"].sum()) if "retornos_midday" in df_stats else 0
    end_returns = int(df_stats["retornos_fin_jornada"].sum()) if "retornos_fin_jornada" in df_stats else 0
    print(
        f"Retornos al hospital: mid-day={mid_returns} "
        f"(reload={int(df_stats['retornos_reload'].sum())}, idle={int(df_stats['retornos_idle'].sum())}) "
        f"· fin de jornada={end_returns}"
    )

    # Performance panel
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0].bar(df_stats["dia"], df_stats["visitas_cumplidas_ventana"], color=COLORS["in_window"], label="En ventana")
    axes[0].bar(
        df_stats["dia"],
        df_stats["total_visitas_realizadas"] - df_stats["visitas_cumplidas_ventana"],
        bottom=df_stats["visitas_cumplidas_ventana"],
        color=COLORS["out_window"],
        label="Fuera de ventana",
    )
    axes[0].plot(df_stats["dia"], df_stats["total_pacientes_dia"], "--", color=COLORS["accent"], label="Demanda")
    axes[0].set_xlabel("Día")
    axes[0].set_ylabel("Visitas")
    axes[0].set_title("Rendimiento por día")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(df_stats["dia"], df_stats["recompensa_total"], color="#457B9D")
    axes[1].set_title("Recompensa por día")
    axes[1].set_xlabel("Día")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rendimiento_por_dia.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    if not df_it_full.empty:
        df_it_full = df_it_full.copy()
        df_it_full["hora"] = df_it_full["arrival_time"].apply(minutes_to_hhmm)
        df_it_full["hora_fin"] = df_it_full["end_time"].apply(minutes_to_hhmm)
        df_it_full["cumplimiento"] = df_it_full["is_in_window"].map({True: "En ventana", False: "Fuera de ventana"})
        df_it_sorted = df_it_full.sort_values(["day", "team_id", "order_in_day_for_team"])
        df_it_sorted["tipo_equipo"] = df_it_sorted["team_id"].map(team_type_dict)

        # Heatmap + team breakdown
        pivot = (
            df_it_sorted.groupby(["day", "team_id"])["is_in_window"]
            .mean()
            .unstack(fill_value=0)
            * 100
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "% en ventana"})
        axes[0].set_title("Cumplimiento por equipo y día (%)")
        sns.countplot(
            data=df_it_sorted,
            x="team_id",
            hue="cumplimiento",
            palette={"En ventana": COLORS["in_window"], "Fuera de ventana": COLORS["out_window"]},
            ax=axes[1],
        )
        axes[1].set_title("Cumplimiento por equipo")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "cumplimiento_heatmap_equipos.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

        demo = df_it_sorted[df_it_sorted["day"] == 1]
        demo_df = data_all[data_all["day"] == 1]
        plot_gantt(demo, 1, save_path=FIG_DIR / "gantt_dia1.png")
        plot_solution_map(
            demo, demo_df, teams_info, 1, save_path=FIG_DIR / "mapa_solucion_dia1.png", title_prefix="RL"
        )
        plot_solution_map(
            demo, demo_df, teams_info, 1, save_path=FIG_DIR / "rutas_dia1.png", title_prefix="RL"
        )
        write_solution_html(
            demo, demo_df, teams_info, 1, FIG_DIR / "mapa_solucion_dia1.html", title_prefix="RL"
        )
        df_it_sorted.to_excel(DATA_DIR / "itinerario_rl_hhc.xlsx", index=False)
        compose_readme_maps(
            FIG_DIR / "mapa_dia1.png",
            FIG_DIR / "mapa_solucion_dia1.png",
            FIG_DIR / "mapas_padre_hurtado_dia1.png",
        )
        if not df_returns.empty:
            df_returns.to_csv(DATA_DIR / "retornos_rl_hhc.csv", index=False)

    metrics = {
        "n_pacientes": N_PACIENTES,
        "n_teams": N_TEAMS,
        "n_dias": N_DIAS,
        "train_timesteps": TRAIN_TIMESTEPS,
        "visitas_en_ventana": total_ok,
        "visitas_totales": total_vis,
        "ventana_pct": round(pct, 1),
        "avg_reward": round(avg_reward, 2),
        "cobertura_media": float(df_stats["pacientes_atendidos_final"].mean()),
        "baseline_ventana_pct": 48.1,
        "baseline_avg_reward": -4647.14,
        "baseline_n_pacientes": 8,
        "city": CITY_NAME,
        "area": CITY_AREA,
        "depot": DEPOT_NAME,
        "routing_backend": routing_meta.get("backend"),
        "travel_model": "OSM drive-network minutes (OSRM or local OSMnx graph)",
        "multi_trip": routing_meta.get("multi_trip"),
        "retornos_midday": int(df_stats["retornos_midday"].sum()) if not df_stats.empty else 0,
        "retornos_reload": int(df_stats["retornos_reload"].sum()) if not df_stats.empty else 0,
        "retornos_idle": int(df_stats["retornos_idle"].sum()) if not df_stats.empty else 0,
        "retornos_fin_jornada": int(df_stats["retornos_fin_jornada"].sum()) if not df_stats.empty else 0,
        "team_days_con_retorno_midday": int(df_stats["equipos_con_retorno_midday"].sum()) if not df_stats.empty else 0,
        "prior_synthetic_ventana_pct": 64.3,
        "prior_synthetic_avg_reward": -4600.04,
        "prior_multidepot_ventana_pct": 99.0,
        "prior_multidepot_avg_reward": 3577.69,
        "df_stats": df_stats.to_dict(orient="records"),
    }
    (DATA_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nSaved metrics →", DATA_DIR / "metrics.json")
    print("Figures →", FIG_DIR)
    return metrics


if __name__ == "__main__":
    main()
