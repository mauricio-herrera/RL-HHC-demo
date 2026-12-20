# Road-network travel cache

- City: **Santiago de Chile** — San Ramón y comunas aledañas (San Ramón, La Granja, La Pintana norte, La Cisterna, San Joaquín sur, El Bosque oriente)
- Depot: **Hospital Padre Hurtado**, Esperanza 2150, San Ramón, Región Metropolitana, Chile (sector Paradero 28 de Santa Rosa)
- Backend: `osrm`
- Files `day_XX_minutes.json` / `day_XX_meters.json` are directed matrices.
- Node order is `day_XX_ids.json`: shared depot `BASE:HPH` then the day's patients.
- Rebuild with `python geo_routing.py --force` from `notebooks/`.
