"""Real geography + road-network routing for the HHC demo.

Setting
-------
Santiago Centro and surrounding comunas (Santiago, Providencia, Independencia,
Recoleta, Ñuñoa, Estación Central), Región Metropolitana, Chile.

Team bases are four real public/university hospitals. Patients are sampled
inside the catchment bounding box with seed 42 and snapped to the OSM drive
network. Travel times and distances come from the road network (OSRM), not
straight-line Euclidean distance.

Routing backends (in order)
---------------------------
1. Cached matrices under ``notebooks/data/routing/`` (reproducible, no network).
2. Public OSRM API ``https://router.project-osrm.org`` (driving profile).
3. Local OSMnx + NetworkX drive graph ``notebooks/data/santiago_drive.graphml``
   if the routing API is unavailable.

Observation features keep a [0, 10] normalisation of lat/lon over the
catchment so the DQN architecture is unchanged; the environment travel
matrix uses road minutes.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ROUTING_DIR = DATA_DIR / "routing"
GRAPH_PATH = DATA_DIR / "santiago_drive.graphml"
FIG_DIR = ROOT / "figures"

DATA_DIR.mkdir(parents=True, exist_ok=True)
ROUTING_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42
N_TEAMS = 4
N_PACIENTES = 15
N_DIAS = 20

# Catchment: Santiago Centro + nearby comunas.
CITY_NAME = "Santiago de Chile"
CITY_AREA = (
    "Santiago Centro y comunas aledañas "
    "(Santiago, Providencia, Independencia, Recoleta, Ñuñoa, Estación Central)"
)
BBOX = {
    "south": -33.475,
    "north": -33.405,
    "west": -70.695,
    "east": -70.590,
}
MAP_CENTER = (
    (BBOX["south"] + BBOX["north"]) / 2.0,
    (BBOX["west"] + BBOX["east"]) / 2.0,
)

OSRM_BASE = "https://router.project-osrm.org"
OSRM_PROFILE = "driving"
USER_AGENT = "RL-HHC-demo/1.0 (academic HHC routing demo)"
HTTP_TIMEOUT = 45
MAX_SNAP_M = 280.0

# Nominatim / OSM coordinates for the four hospital depots (WGS84).
HOSPITAL_BASES = [
    {
        "team_id": "E1",
        "team_type": "A",
        "base_name": "Hospital Clínico de la Universidad de Chile Dr. José Joaquín Aguirre",
        "base_address": "Santos Dumont 999, Independencia, Santiago, Chile",
        "base_lat": -33.4202198,
        "base_lon": -70.6520549,
        "geocode_query": "Hospital Clínico de la Universidad de Chile Dr. Jose Joaquín Aguirre",
    },
    {
        "team_id": "E2",
        "team_type": "B",
        "base_name": "Hospital del Salvador",
        "base_address": "Av. Salvador 364, Providencia, Santiago, Chile",
        "base_lat": -33.4373743,
        "base_lon": -70.6240377,
        "geocode_query": "Hospital del Salvador, Providencia, Santiago, Chile",
    },
    {
        "team_id": "E3",
        "team_type": "A",
        "base_name": "Hospital San Juan de Dios",
        "base_address": "Huérfanos 3255, Santiago, Chile",
        "base_lat": -33.4430928,
        "base_lon": -70.6790568,
        "geocode_query": "Hospital San Juan de Dios, Santiago, Chile",
    },
    {
        "team_id": "E4",
        "team_type": "B",
        "base_name": "Hospital Clínico Universidad Católica",
        "base_address": "Marcoleta 367, Santiago, Chile",
        "base_lat": -33.4420485,
        "base_lon": -70.6404041,
        "geocode_query": "Hospital Clínico Universidad Católica, Marcoleta 367, Santiago",
    },
]

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": USER_AGENT})
_GRAPH = None
_ROUTING_META: dict = {}


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def in_bbox(lat: float, lon: float) -> bool:
    return BBOX["south"] <= lat <= BBOX["north"] and BBOX["west"] <= lon <= BBOX["east"]


def normalize_latlon(lat: float, lon: float) -> tuple[float, float]:
    """Map WGS84 to the [0, 10] observation range used by the DQN."""
    lat_n = (float(lat) - BBOX["south"]) / (BBOX["north"] - BBOX["south"]) * 10.0
    lon_n = (float(lon) - BBOX["west"]) / (BBOX["east"] - BBOX["west"]) * 10.0
    return float(np.clip(lat_n, 0.0, 10.0)), float(np.clip(lon_n, 0.0, 10.0))


def _http_get(url: str, params: dict | None = None, retries: int = 4):
    last_err = None
    delay = 1.0
    for _ in range(retries):
        try:
            resp = _SESSION.get(url, params=params, timeout=HTTP_TIMEOUT)
            if resp.status_code == 429:
                time.sleep(delay)
                delay *= 2
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 — network fallback is intentional
            last_err = exc
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"HTTP GET failed for {url}: {last_err}")


def osrm_available() -> bool:
    try:
        data = _http_get(
            f"{OSRM_BASE}/nearest/v1/{OSRM_PROFILE}/-70.6504,-33.4372",
            params={"number": 1},
            retries=2,
        )
        return data.get("code") == "Ok"
    except Exception:
        return False


def osrm_nearest(lat: float, lon: float) -> tuple[float, float, float]:
    """Snap a WGS84 point to the OSRM drive network. Returns lat, lon, snap_m."""
    data = _http_get(
        f"{OSRM_BASE}/nearest/v1/{OSRM_PROFILE}/{lon:.6f},{lat:.6f}",
        params={"number": 1},
    )
    if data.get("code") != "Ok" or not data.get("waypoints"):
        raise RuntimeError(f"OSRM nearest failed: {data}")
    wp = data["waypoints"][0]
    snap_lon, snap_lat = wp["location"]
    return float(snap_lat), float(snap_lon), float(wp.get("distance", 0.0))


def osrm_table(coords: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """OSRM duration (seconds) and distance (metres) matrices. coords = (lat, lon)."""
    path = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)
    url = f"{OSRM_BASE}/table/v1/{OSRM_PROFILE}/{path}"
    data = _http_get(url, params={"annotations": "duration,distance"})
    if data.get("code") != "Ok":
        raise RuntimeError(f"OSRM table failed: {data}")
    durations = np.array(data["durations"], dtype=float)
    distances = np.array(data["distances"], dtype=float)
    if np.isnan(durations).any() or np.isnan(distances).any():
        raise RuntimeError("OSRM table returned unreachable pairs")
    return durations, distances


def osrm_route_latlon(lat1, lon1, lat2, lon2) -> list[tuple[float, float]]:
    data = _http_get(
        f"{OSRM_BASE}/route/v1/{OSRM_PROFILE}/{lon1:.6f},{lat1:.6f};{lon2:.6f},{lat2:.6f}",
        params={"overview": "full", "geometries": "geojson"},
    )
    if data.get("code") != "Ok" or not data.get("routes"):
        raise RuntimeError(f"OSRM route failed: {data}")
    coords = data["routes"][0]["geometry"]["coordinates"]
    return [(float(lat), float(lon)) for lon, lat in coords]


def _load_graph():
    global _GRAPH
    if _GRAPH is not None:
        return _GRAPH
    import osmnx as ox

    if GRAPH_PATH.exists():
        _GRAPH = ox.load_graphml(GRAPH_PATH)
        return _GRAPH
    north, south, east, west = BBOX["north"], BBOX["south"], BBOX["east"], BBOX["west"]
    # osmnx 2: bbox = (left, bottom, right, top)
    G = ox.graph_from_bbox((west, south, east, north), network_type="drive")
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    ox.save_graphml(G, GRAPH_PATH)
    _GRAPH = G
    return _GRAPH


def graph_nearest(lat: float, lon: float) -> tuple[float, float, float, int]:
    import osmnx as ox

    G = _load_graph()
    node = ox.distance.nearest_nodes(G, X=lon, Y=lat)
    nlat = float(G.nodes[node]["y"])
    nlon = float(G.nodes[node]["x"])
    return nlat, nlon, haversine_m(lat, lon, nlat, nlon), int(node)


def graph_table(coords: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    import networkx as nx
    import osmnx as ox

    G = _load_graph()
    nodes = [ox.distance.nearest_nodes(G, X=lon, Y=lat) for lat, lon in coords]
    n = len(nodes)
    durations = np.zeros((n, n), dtype=float)
    distances = np.zeros((n, n), dtype=float)
    for i, src in enumerate(nodes):
        length_map = nx.single_source_dijkstra_path_length(G, src, weight="length")
        time_map = nx.single_source_dijkstra_path_length(G, src, weight="travel_time")
        for j, dst in enumerate(nodes):
            if dst not in length_map or dst not in time_map:
                raise RuntimeError(f"Local OSM graph has no path between nodes {src} and {dst}")
            distances[i, j] = float(length_map[dst])
            durations[i, j] = float(time_map[dst])
    return durations, distances


def graph_route_latlon(lat1, lon1, lat2, lon2) -> list[tuple[float, float]]:
    import networkx as nx
    import osmnx as ox

    G = _load_graph()
    src = ox.distance.nearest_nodes(G, X=lon1, Y=lat1)
    dst = ox.distance.nearest_nodes(G, X=lon2, Y=lat2)
    path = nx.shortest_path(G, src, dst, weight="travel_time")
    return [(float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in path]


def seconds_to_minutes(seconds: float) -> int:
    if seconds <= 0:
        return 0
    return max(1, int(round(float(seconds) / 60.0)))


def _snap_point(lat: float, lon: float, backend: str) -> tuple[float, float, float]:
    if backend == "osrm":
        return osrm_nearest(lat, lon)
    slat, slon, dist, _node = graph_nearest(lat, lon)
    return slat, slon, dist


def choose_backend(prefer_cache: bool = True) -> str:
    meta_path = ROUTING_DIR / "routing_meta.json"
    if prefer_cache and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        backend = meta.get("backend")
        if backend in {"osrm", "osmnx"}:
            return backend
    if osrm_available():
        return "osrm"
    return "osmnx"


def build_teams_info(backend: str | None = None) -> pd.DataFrame:
    backend = backend or choose_backend()
    rows = []
    for spec in HOSPITAL_BASES:
        lat, lon = spec["base_lat"], spec["base_lon"]
        try:
            slat, slon, snap_m = _snap_point(lat, lon, backend)
        except Exception:
            slat, slon, snap_m = lat, lon, 0.0
        rows.append(
            {
                **spec,
                "base_lat": slat,
                "base_lon": slon,
                "geocode_lat": lat,
                "geocode_lon": lon,
                "snap_m": round(float(snap_m), 1),
                "city": CITY_NAME,
            }
        )
    return pd.DataFrame(rows)


def simular_pacientes(
    ndias=N_DIAS,
    npac=N_PACIENTES,
    rng=None,
    backend: str | None = None,
):
    """Staggered windows (same demand scheme as the synthetic demo) on real coords.

    The first two RNG draws per patient consume the old [1, 9] lat/lon uniforms
    so window / care / type sequences stay aligned with seed-42 demand. Real
    coordinates are then sampled from a second generator and snapped to roads.
    """
    rng = rng or np.random.default_rng(GLOBAL_SEED)
    geo_rng = np.random.default_rng(GLOBAL_SEED + 2026)
    backend = backend or choose_backend()
    rows = []
    for d in range(ndias):
        slot_starts = np.linspace(8, 14, npac)
        for i in range(npac):
            # Preserve the historical RNG stream used for windows/care/type.
            _ = float(rng.uniform(1, 9))
            _ = float(rng.uniform(1, 9))
            start = int(round(slot_starts[i] + float(rng.uniform(-0.4, 0.4))))
            start = int(np.clip(start, 8, 15))
            end = start + int(rng.integers(3, 5))
            end = min(end, 18)
            care = int(rng.integers(20, 40))
            req = str(rng.choice(["A", "B"]))

            lat = lon = snap_m = None
            for _attempt in range(40):
                cand_lat = float(geo_rng.uniform(BBOX["south"], BBOX["north"]))
                cand_lon = float(geo_rng.uniform(BBOX["west"], BBOX["east"]))
                try:
                    slat, slon, dist = _snap_point(cand_lat, cand_lon, backend)
                except Exception:
                    continue
                if dist <= MAX_SNAP_M and in_bbox(slat, slon):
                    lat, lon, snap_m = slat, slon, dist
                    break
            if lat is None:
                slat, slon, dist = _snap_point(MAP_CENTER[0], MAP_CENTER[1], backend)
                lat, lon, snap_m = slat, slon, dist

            rows.append(
                {
                    "day": d + 1,
                    "patient_id": f"P{i+1}_Day{d+1}",
                    "lat": float(lat),
                    "lon": float(lon),
                    "window_start": f"{start:02d}:00",
                    "window_end": f"{end:02d}:00",
                    "estimated_care_time": care,
                    "required_team_type": req,
                    "snap_m": round(float(snap_m), 1),
                    "city": CITY_NAME,
                }
            )
    return pd.DataFrame(rows)


def _day_locations(df_day: pd.DataFrame, teams_df: pd.DataFrame):
    teams_df = teams_df.sort_values("team_id").reset_index(drop=True)
    df_day = df_day.reset_index(drop=True)
    ids = [f"BASE:{tid}" for tid in teams_df["team_id"].tolist()]
    coords = [(float(r.base_lat), float(r.base_lon)) for r in teams_df.itertuples()]
    ids += df_day["patient_id"].tolist()
    coords += [(float(r.lat), float(r.lon)) for r in df_day.itertuples()]
    return ids, coords


def _matrix_paths(day: int) -> tuple[Path, Path, Path]:
    return (
        ROUTING_DIR / f"day_{day:02d}_minutes.json",
        ROUTING_DIR / f"day_{day:02d}_meters.json",
        ROUTING_DIR / f"day_{day:02d}_ids.json",
    )


def compute_day_matrix(day: int, df_day: pd.DataFrame, teams_df: pd.DataFrame, backend: str):
    ids, coords = _day_locations(df_day, teams_df)
    if backend == "osrm":
        durations_s, distances_m = osrm_table(coords)
    else:
        durations_s, distances_m = graph_table(coords)
    minutes = np.vectorize(seconds_to_minutes)(durations_s).astype(int)
    np.fill_diagonal(minutes, 0)
    meters = np.rint(distances_m).astype(int)
    np.fill_diagonal(meters, 0)
    p_min, p_m, p_ids = _matrix_paths(day)
    p_min.write_text(json.dumps(minutes.tolist()))
    p_m.write_text(json.dumps(meters.tolist()))
    p_ids.write_text(json.dumps(ids))
    return ids, minutes, meters


def prepare_scenario(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Geocode/snap the scenario and cache road-network travel matrices."""
    meta_path = ROUTING_DIR / "routing_meta.json"
    data_csv = DATA_DIR / "simulated_hhc_data.csv"
    teams_csv = DATA_DIR / "teams_info.csv"
    ready = (
        not force
        and meta_path.exists()
        and data_csv.exists()
        and teams_csv.exists()
        and (ROUTING_DIR / "day_01_minutes.json").exists()
        and "base_name" in pd.read_csv(teams_csv).columns
        and float(pd.read_csv(data_csv)["lat"].iloc[0]) < 0
    )
    if ready:
        meta = json.loads(meta_path.read_text())
        return pd.read_csv(data_csv), pd.read_csv(teams_csv), meta

    backend = "osrm" if osrm_available() else "osmnx"
    print(f"Preparing real-geo scenario with backend={backend} ({CITY_AREA})")
    if backend == "osmnx":
        print("OSRM unavailable — falling back to local OSMnx/NetworkX drive graph.")
        _load_graph()

    teams_df = build_teams_info(backend=backend)
    data_all = simular_pacientes(backend=backend)
    teams_df.to_csv(teams_csv, index=False)
    data_all.to_csv(data_csv, index=False)

    travel_minutes_all = []
    for day in range(1, N_DIAS + 1):
        df_day = data_all[data_all["day"] == day]
        ids, minutes, meters = compute_day_matrix(day, df_day, teams_df, backend)
        off = minutes[~np.eye(len(minutes), dtype=bool)]
        travel_minutes_all.append(
            {
                "day": day,
                "n_nodes": len(ids),
                "mean_offdiag_min": float(np.mean(off)),
                "median_offdiag_min": float(np.median(off)),
                "max_offdiag_min": int(np.max(off)),
            }
        )
        print(
            f"  Day {day:02d} matrix {len(ids)}x{len(ids)}  "
            f"mean travel={np.mean(off):.1f} min  max={int(np.max(off))} min"
        )
        if backend == "osrm":
            time.sleep(0.25)

    meta = {
        "city": CITY_NAME,
        "area": CITY_AREA,
        "bbox": BBOX,
        "backend": backend,
        "osrm_url": OSRM_BASE if backend == "osrm" else None,
        "fallback_graph": str(GRAPH_PATH.name) if backend == "osmnx" else None,
        "profile": OSRM_PROFILE,
        "travel_unit": "minutes on the OSM drive network (integer, min 1 if distinct)",
        "distance_unit": "metres on the OSM drive network",
        "n_days": N_DIAS,
        "n_patients_per_day": N_PACIENTES,
        "n_teams": N_TEAMS,
        "seed": GLOBAL_SEED,
        "hospital_bases": HOSPITAL_BASES,
        "day_summaries": travel_minutes_all,
        "note": (
            "Travel times/distances come from the road network, not Euclidean distance. "
            "If backend=osmnx, the public OSRM API was unavailable and a local OSM graph was used."
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (ROUTING_DIR / "README.md").write_text(
        "\n".join(
            [
                "# Road-network travel cache",
                "",
                f"- City: **{CITY_NAME}** — {CITY_AREA}",
                f"- Backend: `{backend}`",
                "- Files `day_XX_minutes.json` / `day_XX_meters.json` are directed matrices.",
                "- Node order is `day_XX_ids.json`: four hospital bases then the day's patients.",
                "- Rebuild with `python geo_routing.py --force` from `notebooks/`.",
                "",
            ]
        )
    )
    return data_all, teams_df, meta


class TravelStore:
    """Lookup road travel minutes/metres between named locations for a day."""

    def __init__(self, routing_dir: Path | None = None):
        self.routing_dir = Path(routing_dir or ROUTING_DIR)
        self._minutes: dict[int, dict[tuple[str, str], int]] = {}
        self._meters: dict[int, dict[tuple[str, str], int]] = {}
        self._ids: dict[int, list[str]] = {}
        self.meta = {}
        meta_path = self.routing_dir / "routing_meta.json"
        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text())

    def _load_day(self, day: int):
        day = int(day)
        if day in self._minutes:
            return
        p_min, p_m, p_ids = (
            self.routing_dir / f"day_{day:02d}_minutes.json",
            self.routing_dir / f"day_{day:02d}_meters.json",
            self.routing_dir / f"day_{day:02d}_ids.json",
        )
        if not p_min.exists():
            raise FileNotFoundError(
                f"Missing travel cache for day {day}. Run notebooks/geo_routing.py first."
            )
        ids = json.loads(p_ids.read_text())
        minutes = json.loads(p_min.read_text())
        meters = json.loads(p_m.read_text())
        self._ids[day] = ids
        self._minutes[day] = {}
        self._meters[day] = {}
        for i, a in enumerate(ids):
            for j, b in enumerate(ids):
                self._minutes[day][(a, b)] = int(minutes[i][j])
                self._meters[day][(a, b)] = int(meters[i][j])

    def minutes(self, day: int, origin: str, dest: str) -> int:
        self._load_day(day)
        try:
            return int(self._minutes[int(day)][(origin, dest)])
        except KeyError as exc:
            raise KeyError(f"No travel time {origin} → {dest} on day {day}") from exc

    def meters(self, day: int, origin: str, dest: str) -> int:
        self._load_day(day)
        return int(self._meters[int(day)][(origin, dest)])

    def backend(self) -> str:
        return str(self.meta.get("backend", "unknown"))


_STORE: TravelStore | None = None


def get_travel_store() -> TravelStore:
    global _STORE
    if _STORE is None:
        if not (ROUTING_DIR / "day_01_minutes.json").exists():
            prepare_scenario(force=False)
        _STORE = TravelStore()
    return _STORE


def reload_travel_store() -> TravelStore:
    global _STORE
    _STORE = TravelStore()
    return _STORE


def route_geometry(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    cache_key: str | None = None,
) -> list[tuple[float, float]]:
    """Road polyline as (lat, lon) pairs. Uses cache, then OSRM, then local graph."""
    cache_path = None
    if cache_key:
        cache_dir = ROUTING_DIR / "geometries"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            return [tuple(p) for p in json.loads(cache_path.read_text())]

    geom = None
    backend = get_travel_store().backend()
    try:
        if backend == "osrm" or osrm_available():
            geom = osrm_route_latlon(lat1, lon1, lat2, lon2)
        else:
            geom = graph_route_latlon(lat1, lon1, lat2, lon2)
    except Exception:
        try:
            geom = graph_route_latlon(lat1, lon1, lat2, lon2)
        except Exception:
            geom = [(float(lat1), float(lon1)), (float(lat2), float(lon2))]

    if cache_path is not None:
        cache_path.write_text(json.dumps(geom))
    return geom


def loc_coord_map(df_day: pd.DataFrame, teams_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    out = {}
    for r in teams_df.itertuples():
        out[f"BASE:{r.team_id}"] = (float(r.base_lat), float(r.base_lon))
    for r in df_day.itertuples():
        out[str(r.patient_id)] = (float(r.lat), float(r.lon))
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare Santiago geo scenario and travel matrices")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    data, teams, meta = prepare_scenario(force=args.force)
    reload_travel_store()
    print(teams[["team_id", "team_type", "base_name", "base_lat", "base_lon"]].to_string(index=False))
    print(f"Patients: {len(data)}  backend={meta['backend']}")
    print("Mean day-1 travel min:", meta["day_summaries"][0]["mean_offdiag_min"])
