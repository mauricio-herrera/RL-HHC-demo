# Road-network travel cache

- City: **Santiago de Chile** — Santiago Centro y comunas aledañas (Santiago, Providencia, Independencia, Recoleta, Ñuñoa, Estación Central)
- Backend: `osrm`
- Files `day_XX_minutes.json` / `day_XX_meters.json` are directed matrices.
- Node order is `day_XX_ids.json`: four hospital bases then the day's patients.
- Rebuild with `python geo_routing.py --force` from `notebooks/`.
