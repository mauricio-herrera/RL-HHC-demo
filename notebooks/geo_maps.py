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
from pyproj import Transformer

from geo_routing import (
    BBOX,
    CITY_AREA,
    CITY_NAME,
    FIG_DIR,
    MAP_CENTER,
    loc_coord_map,
    route_geometry,
)

COLORS = {
    "teams": ["#264653", "#2A9D8F", "#E9C46A", "#F4A261"],
    "in_window": "#2A9D8F",
    "out_window": "#E76F51",
    "accent": "#264653",
}

_TO_MERC = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
TILE_HEADERS = {
    "User-Agent": "RL-HHC-demo/1.0 (academic hospital-at-home routing; OSM attribution)",
}


def minutes_to_hhmm(m):
    return f"{int(m // 60):02d}:{int(m % 60):02d}"


def _merc(lon, lat):
    return _TO_MERC.transform(lon, lat)


def _basemap_axes(figsize=(10.2, 8.6)):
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


def plot_day_map(df_day, teams_df, day, save_path=None):
    fig, ax = _basemap_axes()
    for _, t in teams_df.iterrows():
        x, y = _merc(t["base_lon"], t["base_lat"])
        ax.scatter(x, y, marker="s", s=170, c="#264653", zorder=5, edgecolor="white", linewidth=0.8)
        ax.annotate(
            t["team_id"],
            (x, y),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
            color="#102027",
            fontweight="bold",
        )
    for _, p in df_day.iterrows():
        x, y = _merc(p["lon"], p["lat"])
        ax.scatter(x, y, c="#E76F51", s=55, zorder=4, edgecolor="white", linewidth=0.5)
        ax.annotate(
            f'{p["patient_id"].split("_")[0]}',
            (x, y),
            textcoords="offset points",
            xytext=(5, -3),
            fontsize=7,
            color="#1F2933",
        )
    ax.set_title(
        f"Mapa operativo — {CITY_NAME} · bases hospitalarias y pacientes (Día {day})\n{CITY_AREA}",
        fontsize=11,
    )
    ax.legend(
        handles=[
            mpatches.Patch(color="#264653", label="Base hospitalaria"),
            mpatches.Patch(color="#E76F51", label="Paciente (red vial)"),
        ],
        loc="upper left",
        framealpha=0.92,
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
    ax.plot(xs, ys, color=color, linewidth=2.4, alpha=0.9, zorder=3, solid_capstyle="round")
    # Direction hint near the end of the leg
    ax.annotate(
        "",
        xy=(xs[-1], ys[-1]),
        xytext=(xs[max(0, len(xs) - 3)], ys[max(0, len(ys) - 3)]),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=11),
        zorder=4,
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
    fig, ax = _basemap_axes(figsize=(10.6, 9.0))
    coords = loc_coord_map(df_day, teams_df)
    bases = {r["team_id"]: (float(r["base_lat"]), float(r["base_lon"])) for _, r in teams_df.iterrows()}
    team_type = {r["team_id"]: r["team_type"] for _, r in teams_df.iterrows()}
    team_ids = sorted(df_day_it["team_id"].unique())

    for i, tid in enumerate(team_ids):
        color = COLORS["teams"][i % len(COLORS["teams"])]
        visits = df_day_it[df_day_it["team_id"] == tid].sort_values("order_in_day_for_team")
        stops = [f"BASE:{tid}"] + visits["patient_id"].tolist() + [f"BASE:{tid}"]
        for a, b in zip(stops[:-1], stops[1:]):
            lat1, lon1 = coords[a]
            lat2, lon2 = coords[b]
            key = f"{cache_prefix}_d{day}_{a}_{b}".replace(":", "_")
            _draw_road_leg(ax, lat1, lon1, lat2, lon2, color, key)
        bx, by = _merc(bases[tid][1], bases[tid][0])
        ax.scatter(bx, by, marker="s", s=190, color=color, zorder=6, edgecolor="white", linewidth=0.8)
        for _, v in visits.iterrows():
            lat, lon = coords[v["patient_id"]]
            x, y = _merc(lon, lat)
            ax.annotate(
                str(int(v["order_in_day_for_team"])),
                (x, y),
                textcoords="offset points",
                xytext=(-11, 8),
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="circle,pad=0.18", fc=color, ec="white"),
                zorder=7,
            )

    visit_meta = df_day_it.set_index("patient_id")
    for _, p in df_day.iterrows():
        pid = p["patient_id"]
        x, y = _merc(p["lon"], p["lat"])
        if pid not in visit_meta.index:
            ax.scatter(x, y, c="#94A3B8", s=80, zorder=5, edgecolor="white")
            continue
        meta = visit_meta.loc[pid]
        if isinstance(meta, pd.DataFrame):
            meta = meta.iloc[0]
        color = COLORS["in_window"] if bool(meta["is_in_window"]) else COLORS["out_window"]
        hora = minutes_to_hhmm(meta["arrival_time"])
        ax.scatter(x, y, c=color, s=95, zorder=5, edgecolor="white", linewidth=0.6)
        ax.annotate(
            f'{pid.split("_")[0]} · {hora}\n{meta["team_id"]} · {p["window_start"]}-{p["window_end"]}',
            (x, y),
            textcoords="offset points",
            xytext=(8, -8),
            fontsize=6.5,
            color=COLORS["accent"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CFD8E3", alpha=0.9, lw=0.6),
        )

    ax.set_title(
        f"{title_prefix} — rutas sobre red vial · {CITY_NAME} (Día {day})",
        fontsize=12,
    )
    legend_handles = [
        mpatches.Patch(color=COLORS["in_window"], label="Visita en ventana"),
        mpatches.Patch(color=COLORS["out_window"], label="Visita fuera de ventana"),
        Line2D([0], [0], color="#6B7280", lw=2.4, label="Ruta por calles (OSM)"),
    ]
    for i, tid in enumerate(team_ids):
        legend_handles.append(
            mpatches.Patch(
                color=COLORS["teams"][i % len(COLORS["teams"])],
                label=f"Ruta {tid} (tipo {team_type[tid]})",
            )
        )
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.93)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _folium_base():
    m = folium.Map(location=list(MAP_CENTER), zoom_start=13, tiles="OpenStreetMap")
    m.fit_bounds([[BBOX["south"], BBOX["west"]], [BBOX["north"], BBOX["east"]]])
    return m


def write_day_html(df_day, teams_df, day, save_path: Path):
    m = _folium_base()
    for _, t in teams_df.iterrows():
        folium.Marker(
            [t["base_lat"], t["base_lon"]],
            tooltip=f'{t["team_id"]} · {t.get("base_name", "Base")}',
            popup=f'{t["team_id"]} tipo {t["team_type"]}<br>{t.get("base_name", "")}',
            icon=folium.Icon(color="darkblue", icon="plus-sign"),
        ).add_to(m)
    for _, p in df_day.iterrows():
        folium.CircleMarker(
            [p["lat"], p["lon"]],
            radius=6,
            color="#E76F51",
            fill=True,
            fill_opacity=0.9,
            tooltip=f'{p["patient_id"]} · {p["window_start"]}-{p["window_end"]} · tipo {p["required_team_type"]}',
        ).add_to(m)
    title = folium.Element(
        f'<div style="position:fixed;top:12px;left:50px;z-index:9999;background:white;'
        f'padding:8px 12px;border:1px solid #ccc;font-family:sans-serif;font-size:13px;">'
        f"HHC {CITY_NAME} — mapa operativo día {day}</div>"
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
        stops = [f"BASE:{tid}"] + visits["patient_id"].tolist() + [f"BASE:{tid}"]
        for a, b in zip(stops[:-1], stops[1:]):
            lat1, lon1 = coords[a]
            lat2, lon2 = coords[b]
            key = f"{cache_prefix}_d{day}_{a}_{b}".replace(":", "_")
            geom = route_geometry(lat1, lon1, lat2, lon2, cache_key=key)
            folium.PolyLine(geom, color=color, weight=4, opacity=0.85, tooltip=f"{tid}: {a} → {b}").add_to(m)

    for _, t in teams_df.iterrows():
        folium.Marker(
            [t["base_lat"], t["base_lon"]],
            tooltip=f'{t["team_id"]} · {t.get("base_name", "Base")}',
            icon=folium.Icon(color="darkblue", icon="home"),
        ).add_to(m)

    for _, p in df_day.iterrows():
        pid = p["patient_id"]
        if pid in getattr(visit_meta, "index", []):
            meta = visit_meta.loc[pid]
            if isinstance(meta, pd.DataFrame):
                meta = meta.iloc[0]
            in_w = bool(meta["is_in_window"])
            color = "green" if in_w else "red"
            hora = minutes_to_hhmm(meta["arrival_time"])
            popup = (
                f"{pid}<br>{meta['team_id']} · llegada {hora}<br>"
                f"ventana {p['window_start']}-{p['window_end']}<br>"
                f"{'en ventana' if in_w else 'fuera de ventana'}"
            )
        else:
            color = "gray"
            popup = pid
        folium.CircleMarker(
            [p["lat"], p["lon"]],
            radius=7,
            color=color,
            fill=True,
            fill_opacity=0.95,
            tooltip=pid.split("_")[0],
            popup=popup,
        ).add_to(m)

    title = folium.Element(
        f'<div style="position:fixed;top:12px;left:50px;z-index:9999;background:white;'
        f'padding:8px 12px;border:1px solid #ccc;font-family:sans-serif;font-size:13px;">'
        f"{title_prefix} — rutas viales {CITY_NAME} · día {day}</div>"
    )
    m.get_root().html.add_child(title)
    m.save(str(save_path))
    return save_path
