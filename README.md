# OSMH — Open Space Micro-Hotspots

OSMH finds hotspots and placements for observers, such as surveillance cameras in an area. It lays a grid of candidate positions over the area, computes what an observer at each position can see and cover (blocked by buildings), counts the historical occurences, for example crimes in that view, and then selects observers one by one so that every selected observer covers crimes no earlier observer covers.

No database is needed: buildings come from a GeoParquet file and crimes from CSV files.

## Requirements

- Python (tested with 3.14)
- The packages in `requirements.txt`
- Three kinds of input data, described under [Data](#data)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Data

**Buildings** — a GeoParquet file with the building footprints (polygons) in a declared CRS (no CRS means WGS84 lon/lat, as the GeoParquet standard says). Default path: `buildings/sweden.parquet`, or pass `--buildings FILE`. The file is read tile by tile, so it should have a per-building `bbox` column (GeoParquet 1.1 covering) and its rows should be sorted by location; then a query for a small area touches only a small part of the file. To prepare a file from GeoJSON:

```python
import geopandas as gpd
gdf = gpd.read_file("buildings.geojson")
gdf = gdf.iloc[gdf.geometry.hilbert_distance().argsort()]      # sort by location
gdf.to_parquet("buildings.parquet", write_covering_bbox=True)
```

**Crimes** — one or more CSV files with the columns `year`, `latitude`, `longitude` (WGS84). Default: all `*.csv` in the folder `crimes/`, or pass `--crimes PATH [PATH ...]` (files, globs or folders). The files have no id column, so each crime gets the id `<file name>:<row number>`, which is stable between runs.

**Input area** — a CSV for `--hotspot`, in one of two forms (WGS84):

Polygon, one row (`wkt` column):
```
wkt
POLYGON((13.0 55.6, 13.1 55.6, 13.1 55.7, 13.0 55.7, 13.0 55.6))
```

Hotspot centroids (`latitude` and `longitude` columns, and an optional `rank` column):
```
latitude,longitude,rank
55.6050,13.0038,1
55.6071,13.0102,2
```
If `rank` is present, the result CSV gets a `hotspot_rank` column (see below).

A polygon in SWEREF99 (EPSG:3006) coordinates is detected by its out-of-range values and reprojected to WGS84 automatically.

---

## Modes

### 1. Generate — candidate grid, viewsheds, greedy selection

```bash
python main.py --generate --hotspot <file.csv> [options]
```

**Two kinds of input**
- **One polygon.** Candidate observers may be anywhere inside it, and PAI is measured against it.
- **A list of centroids.** Candidates exist only inside a circle of `--distance` metres around each centroid. PAI is measured against a reference polygon, the one the centroids were made from, which you must give with `--polygon FILE`. That makes PAI comparable with a run on the polygon itself.

**How it works**
1. The area is cut into square tiles (`--tile_size`). Each tile is handled independently, in parallel.
2. A tile reads only the buildings and crimes in its own box plus a margin of `--distance`, so memory per worker does not depend on the size of the area. Crimes are grouped by location (rounded to 6 decimals; every crime at a location still counts), and crimes recorded inside a building are dropped.
3. In each tile, lattice points (every `--grid_size` metres) inside the area and outside buildings are the candidates. A point needs at least `--prefilter_min_crimes` crimes within `--distance`, otherwise it could never see enough crimes.
4. For each candidate, rays are cast from the observer to every building corner within reach (plus evenly spaced rays), giving its viewshed. The score is the number of crimes in it. A candidate must see at least 2 crimes.
5. Observers are selected greedily: the candidate that sees the most crimes not yet seen by an earlier observer (then the smallest total distance) is taken. A candidate that shares crimes with earlier observer stays in the race with its reduced count, so every crime is counted once, for the first observer that covers it. Selection stops at `--top_n` observers, or when no candidate adds at least 2 new crimes, so without `--top_n` the result can be shorter than the list of scored candidates.

**Options**

| Flag | Default | Description |
|------|---------|-------------|
| `--hotspot FILE` | — | Input CSV (one polygon, or centroids) |
| `--hotspots FILE ...` | — | Several input files; each is run on its own and gets its own output |
| `--polygon FILE` | — | CSV with the reference polygon (**required** for a list of centroids; ignored for a polygon input) |
| `--buildings FILE` | `buildings/sweden.parquet` | GeoParquet file with the building footprints |
| `--crimes PATH ...` | `crimes` | Crime CSV files, globs or folders |
| `--year YYYY` | `all` | Only use crimes from this year |
| `--distance N` | `100` | Observer visibility radius in metres |
| `--grid_size N` | `10` | Spacing between candidate grid points in metres |
| `--tile_size N` | `1000` | Tile side in metres (a multiple of `--grid_size`); it does not change the result, only memory and speed |
| `--prefilter_min_crimes N` | `2` | A candidate point needs at least N crimes within `--distance`. 2 only drops points that could never score, so the result equals 1 but is faster; higher values change the result |
| `--top_n N` | all | Keep only the top N observers |
| `--crs CRS` | auto | Metric CRS for distances, areas and the grid, e.g. `EPSG:32618`; must use metres. Default: EPSG:3006 inside Sweden, otherwise the UTM zone of the area's centre. Use the same value for runs you want to compare |
| `--workers N` | CPU count − 1 | Parallel worker processes |
| `--time` | — | Print elapsed time |

**Examples**
```bash
# one polygon
python main.py --generate --hotspot area.csv --year 2018 --top_n 500 --time

# centroids made from that polygon
python main.py --generate --hotspot centroids.csv --polygon area.csv --year 2018 --top_n 500

# other building and crime files
python main.py --generate --hotspot ny_area.csv --buildings buildings/newyork.parquet --crimes crimes_ny
```

**Output** saved to `output/`, named `COPS_<input name>[_<year>][_top<N>]`:
- `.csv` — ranked observer positions
- `_meta.csv` — run metadata: analysis name, timestamp, elapsed time, peak memory (total and main process), `distance`, `grid_size`, `year`, `workers`, the metric CRS, and the PAI reference area and crime count (`tile_size`, `prefilter_min_crimes`, `top_n` and the input paths are not recorded)

**Result CSV columns**

| Column | Description |
|--------|-------------|
| `cam_latitude` / `cam_longitude` | Observer position (WGS84) |
| `polygon` | Visibility polygon as WKT |
| `unique_crimes` | JSON list of the ids of the new crimes it adds |
| `area` | Visibility area in m² |
| `pai` | Predictive Accuracy Index: (share of the polygon's crimes the observer adds) ÷ (share of the polygon's area it sees), both measured inside the reference polygon. Crimes within 1 m of the polygon's edge count as inside |
| `crime_count` | Number of new crimes the observer adds, i.e. not seen by a higher ranked observer (equals the number of ids in `unique_crimes`) |
| `total_distance_m` | Sum of the geodesic distances from the observer to all crimes in its view, each at least 1 m (used to break ties) |
| `hotspot_rank` | Only when the centroid CSV has a `rank` column: the lowest rank among the centroid circles (radius `--distance`) that contain the observer, i.e. the hotspots that generated it |

---

### 2. Coverage — visibility area for existing observer positions

Computes the visibility polygon (viewshed) for each observer position in the input file. No crime scoring or selection — just what each observer can see. Several files can be given with `--hotspots`; each gets its own output.

```bash
python main.py --coverage --hotspot <file.csv> [options]
```

**Input CSV** (`latitude` and `longitude` columns; a `wkt` column also works, and the centroid of each polygon is used as the observer position):
```
latitude,longitude
55.6050,13.0038
55.6071,13.0102
```

If an observer position is within 5 metres of a building corner, it is snapped to that corner's exterior angle bisector (0.5 m offset outward) so the viewshed covers both adjacent walls. A position inside a building is then moved to the nearest point outside it (searching up to 50 m).

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--distance N` | `100` | Observer visibility radius in metres |
| `--buildings FILE` | `buildings/sweden.parquet` | GeoParquet file with the building footprints |
| `--crs CRS` | auto | Metric CRS, as above |
| `--workers N` | CPU count − 1 | Parallel worker processes |
| `--time` | — | Print elapsed time |

**Output** saved to `output/main/`:
- `<name>_coverage_<distance>m.html` — interactive MapLibre map
- `<name>_coverage_<distance>m.csv` — the input columns, then `cam_latitude`, `cam_longitude`, `polygon_wkt` and `area_m2`
- `<name>_coverage_<distance>m.gpkg` — GeoPackage in WGS84
- `<name>_coverage_<distance>m_sweref99.gpkg` — GeoPackage in the metric CRS (EPSG:3006; for another CRS the file is named `_epsg<code>.gpkg`)

---

### 3. Visualise a result CSV as an interactive map

Renders a `--generate` result CSV as an interactive MapLibre map (greyscale OpenStreetMap Germany tiles, no API key) with the observers, their coverage polygons, a rank slider and an optional crime layer. The crimes are looked up by id in the crime CSV files.

```bash
python visualize_csv.py <result.csv> [--top N] [--crimes PATH ...] [--no-crimes] [--color rank|linear]
```

| Argument | Description |
|----------|-------------|
| `<result.csv>` | Path to a COPS result CSV |
| `--top N` | Only show the top N observers |
| `--crimes PATH ...` | The crime CSV files used for the run (default: `crimes`) |
| `--no-crimes` | Skip looking up and plotting crime locations |
| `--color rank\|linear` | Colour of the viewsheds. `rank` (default) spreads the colours evenly over all observers by the rank of their crime count. `linear` scales between the smallest and the largest count, so a few very high counts turn all the others blue |

Output: `<result>.html` saved next to the input CSV.

---

## Coordinate systems

All input coordinates (WKT polygons, latitude/longitude columns, crime coordinates) must be **WGS84 (EPSG:4326)**. Distances, buffers, areas and the candidate grid are calculated in a metric CRS (see `--crs`). Viewing distances in the result (`total_distance_m`) are geodesic distances on the ellipsoid.
