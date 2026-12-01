"""File-based data access: buildings from a GeoParquet file, crimes from CSV files.

Used by the tiled pipeline and by --coverage. Nothing here needs a database.

Buildings: a GeoParquet file in WGS84 with a per-row `bbox` covering column (GeoParquet 1.1 or
later). The geometry column can have any name (`geom`, `geometry`, ...); it is read from the file's
own GeoParquet metadata. geopandas uses the covering to read only the row groups that can overlap
the requested box, so a tile-sized query touches a small part of a national file.

Crimes: CSV files with the columns `year`, `latitude`, `longitude`. The files have no id column,
so each crime gets the id "<file name>:<row number>", which is stable between runs.
"""

import glob
import json
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from pyproj import CRS, Transformer

from modules import projection

CRIME_PRECISION = 6  # crime locations are grouped after rounding to this many decimals
# A rectangle in the metric CRS is a slightly skewed shape in the file's CRS, so the query box gets
# a margin: about 50 m, in degrees for a lon/lat file and in metres for a projected one.
_PAD_DEGREES = 0.0005
_PAD_METRES = 50.0


def expand_paths(paths):
    """Expand globs and folders into a sorted list of files."""
    files = []
    for p in paths:
        if Path(p).is_dir():
            files += glob.glob(str(Path(p) / "*.csv"))
        else:
            files += glob.glob(p) or [p]
    return sorted(set(files))


@lru_cache(maxsize=None)
def geometry_column(path):
    """Name of the geometry column of a GeoParquet file, from its GeoParquet metadata."""
    metadata = pq.read_schema(path).metadata or {}
    geo = metadata.get(b"geo")
    if geo is None:
        raise ValueError(f"{path} has no GeoParquet metadata, so its geometry column is unknown")
    return json.loads(geo)["primary_column"]


@lru_cache(maxsize=None)
def file_crs(path):
    """CRS declared in the file's GeoParquet metadata. No CRS means lon/lat (OGC:CRS84), by the
    GeoParquet standard."""
    metadata = pq.read_schema(path).metadata or {}
    geo = json.loads(metadata[b"geo"]) if b"geo" in metadata else {}
    crs = geo.get("columns", {}).get(geo.get("primary_column"), {}).get("crs")
    return CRS.from_json_dict(crs) if crs else CRS.from_epsg(4326)


@lru_cache(maxsize=None)
def _transformer(from_wkt, to_wkt):
    return Transformer.from_crs(CRS.from_wkt(from_wkt), CRS.from_wkt(to_wkt), always_xy=True)


def _query_box(bounds, crs):
    """The box `bounds` (in the metric CRS) as a bounding box in `crs`, the CRS of the file."""
    minx, miny, maxx, maxy = bounds
    t = np.linspace(0.0, 1.0, 11)  # points along all four edges, not just the corners
    xs = np.r_[minx + t * (maxx - minx), np.full(11, maxx), minx + t * (maxx - minx), np.full(11, minx)]
    ys = np.r_[np.full(11, miny), miny + t * (maxy - miny), np.full(11, maxy), miny + t * (maxy - miny)]
    fx, fy = _transformer(projection.metric_crs().to_wkt(), crs.to_wkt()).transform(xs, ys)
    pad = _PAD_DEGREES if crs.is_geographic else _PAD_METRES
    return (min(fx) - pad, min(fy) - pad, max(fx) + pad, max(fy) + pad)


def read_buildings(path, bounds):
    """Footprints intersecting `bounds` = (minx, miny, maxx, maxy) in the metric CRS, returned as
    geometries in the metric CRS. The file may use any CRS it declares."""
    minx, miny, maxx, maxy = bounds
    crs = file_crs(path)
    gdf = gpd.read_parquet(path, bbox=_query_box(bounds, crs), columns=[geometry_column(path)])
    if gdf.empty:
        return np.array([], dtype=object)
    if gdf.crs is None:
        gdf = gdf.set_crs(crs)
    geoms = gdf.geometry.to_crs(projection.metric_crs()).values
    geoms = np.asarray(geoms, dtype=object)
    # The file also holds a few buildings mapped as single points (no footprint). They cannot
    # block a view, and mixing them in turns the union into a GeometryCollection, so drop them.
    polygonal = np.isin(shapely.get_type_id(geoms), (3, 6)) & ~shapely.is_empty(geoms)
    keep = polygonal & shapely.intersects(geoms, shapely.box(minx, miny, maxx, maxy))
    return geoms[keep]


def load_crimes(paths, year="all"):
    """Read the crime CSVs and group them by location (rounded to CRIME_PRECISION decimals).

    Returns a dict with arrays over unique locations: lons, lats, counts, and ids (list of lists).
    """
    frames = []
    for p in expand_paths(paths):
        df = pd.read_csv(p, usecols=["year", "latitude", "longitude"])
        stem = Path(p).stem
        df["crime_id"] = [f"{stem}:{i}" for i in range(len(df))]
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no crime CSV files found for {paths}")

    df = pd.concat(frames, ignore_index=True).dropna(subset=["latitude", "longitude"])
    if year != "all":
        df = df[df["year"] == int(year)]

    df["lon"] = df["longitude"].astype(float).round(CRIME_PRECISION)
    df["lat"] = df["latitude"].astype(float).round(CRIME_PRECISION)
    grouped = df.groupby(["lon", "lat"], sort=False).agg(
        count=("crime_id", "size"), ids=("crime_id", list)
    )
    lons = grouped.index.get_level_values("lon").to_numpy(dtype=float)
    lats = grouped.index.get_level_values("lat").to_numpy(dtype=float)
    return {
        "lons": lons,
        "lats": lats,
        "counts": grouped["count"].to_numpy(dtype=np.int64),
        "ids": grouped["ids"].tolist(),
    }
