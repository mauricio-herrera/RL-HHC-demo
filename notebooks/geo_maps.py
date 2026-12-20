"""Street basemap figures and interactive HTML maps for the HHC demo."""

from __future__ import annotations

from pathlib import Path

import folium
import matplotlib

matplotlib.use("Agg")
import contextily as cx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image
from pyproj import Transformer

from geo_routing import (
    BBOX,
    CITY_AREA,
    CITY_NAME,
    DEPOT_ID,
    DEPOT_NAME,
    FIG_DIR,
    MAP_CENTER,
    loc_coord_map,
    route_geometry,
)

# High-contrast palette so routes and markers stand out on the street basemap.
COLORS = {
    "teams": ["#0057FF", "#E10098", "#00A651", "#FF6A00"],
    "in_window": "#00B050",
    "out_window": "#FF1744",
    "accent": "#111827",
    "depot": "#6D28D9",
    "patient": "#FF1744",
    "casing": "#111111",
}

_TO_MERC = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
TILE_HEADERS = {
    "User-Agent": "RL-HHC-demo/1.0 (academic hospital-at-home routing; OSM attribution)",
}


def minutes_to_hhmm(m):
    return f"{int(m // 60):02d}:{int(m % 60):02d}"


def _merc(lon, lat):
    return _TO_MERC.transform(lon, lat)


def _basemap_axes(figsize=(10.4, 8.8)):
    fig, ax = plt.subplots(figsize=figsize)
    west, south = _merc(BBOX["west"], BBOX["south"])
    east, north = _merc(BBOX["east"], BBOX["north"])
    pad_x = (east - west) * 0.04
    pad_y = (north - south) * 0.04
    ax.set_xlim(west - pad_x, east + pad_x)
    ax.set_ylim(south - pad_y, north + pad_y)
    sources = [
        cx.providers.OpenStreetMap.Mapnik,
        cx.providers.Esri.WorldStreetMap,
    ]
    last_err = None
    for source in sources:
        try:
            cx.add_basemap(
                ax,
                source=source,
                crs="EPSG:3857",
                attribution_size=6,
                headers=TILE_HEADERS,
            )
            last_err = None
            break
        except Exception as exc:  # noqa: BLE001 — try the next street tile source
            last_err = exc
    if last_err is not None:
        raise RuntimeError(f"Could not draw a street basemap: {last_err}")
    ax.set_axis_off()
    return fig, ax


def _team_stops(tid, visits, bases_unused=None):
    """Build stop sequence including mid-day hospital returns."""
    stops = [DEPOT_ID]
    for _, v in visits.iterrows():
        reason = str(v.get("return_before", "") or "")
        if reason and reason.lower() not in {"", "nan", "none"}:
            if stops[-1] != DEPOT_ID:
                stops.append(DEPOT_ID)
        stops.append(str(v["patient_id"]))
    if stops[-1] != DEPOT_ID:
        stops.append(DEPOT_ID)
    return stops


def plot_day_map(df_day, teams_df, day, save_path=None):
    fig, ax = _basemap_axes()
    depot = teams_df.iloc[0]
    x, y = _merc(depot["base_lon"], depot["base_lat"])
    ax.scatter(
        x, y, marker="s", s=260, c=COLORS["depot"], zorder=6,
        edgecolor="white", linewidth=1.6,
    )
    ax.scatter(x, y, marker="s", s=320, facecolors="none", edgecolors=COLORS["casing"], linewidth=1.4, zorder=5)
    ax.annotate(
        "HPH",
        (x, y),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=10,
        color=COLORS["casing"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=COLORS["depot"], lw=1.0, alpha=0.92),
    )
    for _, p in df_day.iterrows():
        px, py = _merc(p["lon"], p["lat"])
        ax.scatter(px, py, c=COLORS["patient"], s=78, zorder=4, edgecolor="white", linewidth=1.1)
        ax.annotate(
            f'{p["patient_id"].split("_")[0]}',
            (px, py),
            textcoords="offset points",
            xytext=(5, -3),
            fontsize=7.5,
            color=COLORS["casing"],
            fontweight="bold",
        )
    ax.set_title(
        f"Mapa operativo — {DEPOT_NAME} · San Ramón (Día {day})\n{CITY_AREA}",
        fontsize=11,
    )
    ax.legend(
        handles=[
            mpatches.Patch(color=COLORS["depot"], label="Hospital Padre Hurtado (depósito único)"),
            mpatches.Patch(color=COLORS["patient"], label="Paciente (red vial)"),
        ],
        loc="upper left",
        framealpha=0.94,
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _draw_road_leg(ax, lat1, lon1, lat2, lon2, color, cache_key):
    geom = route_geometry(lat1, lon1, lat2, lon2, cache_key=cache_key)
    if len(geom) < 2:
        geom = [(lat1, lon1), (lat2, lon2)]
    xs, ys = zip(*[_merc(lon, lat) for lat, lon in geom])
    ax.plot(xs, ys, color=COLORS["casing"], linewidth=5.6, alpha=0.85, zorder=3, solid_capstyle="round")
    ax.plot(xs, ys, color=color, linewidth=3.3, alpha=0.98, zorder=4, solid_capstyle="round")
    ax.annotate(
        "",
        xy=(xs[-1], ys[-1]),
        xytext=(xs[max(0, len(xs) - 3)], ys[max(0, len(ys) - 3)]),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, mutation_scale=13),
        zorder=5,
    )


def plot_solution_map(
    df_day_it,
    df_day,
    teams_df,
    day,
    save_path=None,
    title_prefix="RL",
    cache_prefix="rl",
):
    if df_day_it is None or len(df_day_it) == 0:
        return
    fig, ax = _basemap_axes(figsize=(10.8, 9.2))
    coords = loc_coord_map(df_day, teams_df)
    depot = teams_df.iloc[0]
    team_type = {r["team_id"]: r["team_type"] for _, r in teams_df.iterrows()}
    team_ids = sorted(df_day_it["team_id"].unique())

    for i, tid in enumerate(team_ids):
        color = COLORS["teams"][i % len(COLORS["teams"])]
        visits = df_day_it[df_day_it["team_id"] == tid].sort_values("order_in_day_for_team")
        stops = _team_stops(tid, visits)
        for a, b in zip(stops[:-1], stops[1:]):
            lat1, lon1 = coords[a]
            lat2, lon2 = coords[b]
            key = f"{cache_prefix}_d{day}_{a}_{b}".replace(":", "_")
            _draw_road_leg(ax, lat1, lon1, lat2, lon2, color, key)
        for _, v in visits.iterrows():
            lat, lon = coords[v["patient_id"]]
            x, y = _merc(lon, lat)
            ax.annotate(
                str(int(v["order_in_day_for_team"])),
                (x, y),
                textcoords="offset points",
                xytext=(-12, 9),
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="circle,pad=0.22", fc=color, ec="white", lw=0.8),
                zorder=8,
            )

    bx, by = _merc(float(depot["base_lon"]), float(depot["base_lat"]))
    ax.scatter(bx, by, marker="s", s=280, color=COLORS["depot"], zorder=7, edgecolor="white", linewidth=1.6)
    ax.scatter(bx, by, marker="s", s=340, facecolors="none", edgecolors=COLORS["casing"], linewidth=1.3, zorder=6)

    visit_meta = df_day_it.set_index("patient_id")
    for _, p in df_day.iterrows():
        pid = p["patient_id"]
        x, y = _merc(p["lon"], p["lat"])
        if pid not in visit_meta.index:
            ax.scatter(x, y, c="#4B5563", s=90, zorder=6, edgecolor="white", linewidth=1.0)
            continue
        meta = visit_meta.loc[pid]
        if isinstance(meta, pd.DataFrame):
            meta = meta.iloc[0]
        color = COLORS["in_window"] if bool(meta["is_in_window"]) else COLORS["out_window"]
        hora = minutes_to_hhmm(meta["arrival_time"])
        ax.scatter(x, y, c=color, s=115, zorder=6, edgecolor="white", linewidth=1.2)
        ax.annotate(
            f'{pid.split("_")[0]} · {hora}\n{meta["team_id"]} · {p["window_start"]}-{p["window_end"]}',
            (x, y),
            textcoords="offset points",
            xytext=(8, -8),
            fontsize=6.6,
            color=COLORS["accent"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#111827", alpha=0.92, lw=0.6),
        )

    ax.set_title(
        f"{title_prefix} — rutas sobre red vial · {DEPOT_NAME} (Día {day})",
        fontsize=12,
    )
    legend_handles = [
        mpatches.Patch(color=COLORS["depot"], label="Hospital Padre Hurtado"),
        mpatches.Patch(color=COLORS["in_window"], label="Visita en ventana"),
        mpatches.Patch(color=COLORS["out_window"], label="Visita fuera de ventana"),
        Line2D([0], [0], color=COLORS["casing"], lw=4.0, label="Ruta por calles (OSM)"),
    ]
    for i, tid in enumerate(team_ids):
        legend_handles.append(
            mpatches.Patch(
                color=COLORS["teams"][i % len(COLORS["teams"])],
                label=f"Ruta {tid} (tipo {team_type[tid]})",
            )
        )
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.94)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compose_readme_maps(day_map: Path, solution_map: Path, save_path: Path):
    """Side-by-side operational + RL solution maps for the README."""
    left = Image.open(day_map).convert("RGB")
    right = Image.open(solution_map).convert("RGB")
    height = max(left.height, right.height)

    def _resize(im):
        if im.height == height:
            return im
        width = int(round(im.width * (height / im.height)))
        return im.resize((width, height), Image.Resampling.LANCZOS)

    left, right = _resize(left), _resize(right)
    gap = 18
    canvas = Image.new("RGB", (left.width + right.width + gap, height), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + gap, 0))
    canvas.save(save_path, format="PNG", optimize=True)
    return save_path


def _folium_base():
    m = folium.Map(location=list(MAP_CENTER), zoom_start=13, tiles="OpenStreetMap")
    m.fit_bounds([[BBOX["south"], BBOX["west"]], [BBOX["north"], BBOX["east"]]])
    return m


def write_day_html(df_day, teams_df, day, save_path: Path):
    m = _folium_base()
    depot = teams_df.iloc[0]
    folium.Marker(
        [depot["base_lat"], depot["base_lon"]],
        tooltip=f'{DEPOT_NAME} · depósito único',
        popup=f'{DEPOT_NAME}<br>Esperanza 2150, San Ramón<br>E1–E4 parten y regresan aquí',
        icon=folium.Icon(color="purple", icon="plus-sign"),
    ).add_to(m)
    for _, p in df_day.iterrows():
        folium.CircleMarker(
            [p["lat"], p["lon"]],
            radius=7,
            color="#111111",
            fill=True,
            fill_color="#FF1744",
            fill_opacity=0.95,
            weight=2,
            tooltip=f'{p["patient_id"]} · {p["window_start"]}-{p["window_end"]} · tipo {p["required_team_type"]}',
        ).add_to(m)
    title = folium.Element(
        f'<div style="position:fixed;top:12px;left:50px;z-index:9999;background:white;'
        f'padding:8px 12px;border:1px solid #111;font-family:sans-serif;font-size:13px;">'
        f"HHC {DEPOT_NAME} — mapa operativo día {day}</div>"
    )
    m.get_root().html.add_child(title)
    m.save(str(save_path))
    return save_path


def write_solution_html(
    df_day_it,
    df_day,
    teams_df,
    day,
    save_path: Path,
    title_prefix="RL",
    cache_prefix="rl",
):
    m = _folium_base()
    coords = loc_coord_map(df_day, teams_df)
    team_ids = sorted(df_day_it["team_id"].unique()) if len(df_day_it) else []
    visit_meta = df_day_it.set_index("patient_id") if len(df_day_it) else pd.DataFrame()

    for i, tid in enumerate(team_ids):
        color = COLORS["teams"][i % len(COLORS["teams"])]
        visits = df_day_it[df_day_it["team_id"] == tid].sort_values("order_in_day_for_team")
        stops = _team_stops(tid, visits)
        for a, b in zip(stops[:-1], stops[1:]):
            lat1, lon1 = coords[a]
            lat2, lon2 = coords[b]
            key = f"{cache_prefix}_d{day}_{a}_{b}".replace(":", "_")
            geom = route_geometry(lat1, lon1, lat2, lon2, cache_key=key)
            folium.PolyLine(
                geom, color="#111111", weight=8, opacity=0.55, tooltip=f"{tid}: {a} → {b}"
            ).add_to(m)
            folium.PolyLine(
                geom, color=color, weight=5, opacity=0.95, tooltip=f"{tid}: {a} → {b}"
            ).add_to(m)

    depot = teams_df.iloc[0]
    folium.Marker(
        [depot["base_lat"], depot["base_lon"]],
        tooltip=f"{DEPOT_NAME} · depósito único",
        icon=folium.Icon(color="purple", icon="home"),
    ).add_to(m)

    for _, p in df_day.iterrows():
        pid = p["patient_id"]
        if pid in getattr(visit_meta, "index", []):
            meta = visit_meta.loc[pid]
            if isinstance(meta, pd.DataFrame):
                meta = meta.iloc[0]
            in_w = bool(meta["is_in_window"])
            color = "#00B050" if in_w else "#FF1744"
            hora = minutes_to_hhmm(meta["arrival_time"])
            ret = str(meta.get("return_before", "") or "")
            popup = (
                f"{pid}<br>{meta['team_id']} · llegada {hora}<br>"
                f"ventana {p['window_start']}-{p['window_end']}<br>"
                f"{'en ventana' if in_w else 'fuera de ventana'}"
                + (f"<br>retorno previo: {ret}" if ret and ret.lower() not in {"nan", "none"} else "")
            )
        else:
            color = "#4B5563"
            popup = pid
        folium.CircleMarker(
            [p["lat"], p["lon"]],
            radius=8,
            color="#111111",
            fill=True,
            fill_color=color,
            fill_opacity=0.95,
            weight=2,
            tooltip=pid.split("_")[0],
            popup=popup,
        ).add_to(m)

    title = folium.Element(
        f'<div style="position:fixed;top:12px;left:50px;z-index:9999;background:white;'
        f'padding:8px 12px;border:1px solid #111;font-family:sans-serif;font-size:13px;">'
        f"{title_prefix} — rutas viales {DEPOT_NAME} · día {day}</div>"
    )
    m.get_root().html.add_child(title)
    m.save(str(save_path))
    return save_path
