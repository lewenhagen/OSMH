"""
Visualize a COPS result CSV on a MapLibre GL map (OpenStreetMap tiles, greyscale, no API key).

Usage:
    python visualize_csv.py <csv_file> [--top N] [--crimes PATH ...] [--no-crimes]

Arguments:
    csv_file     Path to the result CSV (columns: cam_latitude, cam_longitude,
                 polygon, unique_crimes, area, pai, crime_count)
    --top N      Only show the top N rows (default: all rows)
    --crimes     Crime CSV files, globs or folders (default: crimes). The same files the
                 result was generated from; IDs in the result are <file name>:<row number>
    --no-crimes  Skip looking up and plotting crime locations

Output:
    <csv_stem>.html  saved next to the input CSV
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkt as shapely_wkt

from modules.file_data import CRIME_PRECISION, expand_paths
from modules.maplibre_map import Camera, ExtraLayer, score_color, write_map


# ---------------------------------------------------------------------------
# Crime fetching
# ---------------------------------------------------------------------------
def fetch_crime_locations(crime_ids: list, crime_paths: list) -> list:
    """Look up (lat, lon) for each crime ID in the crime CSVs.

    IDs are "<file name without .csv>:<row number>", as made by modules.file_data.load_crimes.
    Returns one (lat, lon) per ID found; IDs that do not match a file or row are skipped.
    """
    if not crime_ids:
        return []

    files = {Path(p).stem: p for p in expand_paths(crime_paths)}
    rows_by_stem = {}
    skipped = 0
    for cid in crime_ids:
        stem, _, row = str(cid).rpartition(":")
        if stem in files and row.isdigit():
            rows_by_stem.setdefault(stem, []).append(int(row))
        else:
            skipped += 1
    if skipped:
        print(f"Warning: {skipped} crime IDs do not match a file in {crime_paths} (wrong --crimes?).")

    locations = []
    for stem, rows in rows_by_stem.items():
        df = pd.read_csv(files[stem], usecols=["latitude", "longitude"])
        rows = [r for r in rows if r < len(df)]
        picked = df.iloc[rows].dropna()
        locations += [
            (round(float(lat), CRIME_PRECISION), round(float(lon), CRIME_PRECISION))
            for lat, lon in zip(picked["latitude"], picked["longitude"])
        ]
    return locations


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Visualize a COPS result CSV")
    parser.add_argument("csv_file",    help="Path to the result CSV")
    parser.add_argument("--top",       type=int, default=None, help="Only show top N rows")
    parser.add_argument("--crimes",    type=str, nargs="+", default=["crimes"],
                        help="Crime CSV files, globs or folders the result was generated from")
    parser.add_argument("--no-crimes", action="store_true",    help="Skip crime location plotting")
    parser.add_argument("--color",     choices=["rank", "linear"], default="rank",
                        help="Colour of the viewsheds: by rank of the crime count, which spreads the colours evenly "
                        "over all cameras (default), or linear between the smallest and the largest count "
                        "(a few very high counts then turn all the others blue)")
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        return

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if args.top:
        df = df.head(args.top)

    if df.empty:
        print("No rows to visualize.")
        return

    lats = df["cam_latitude"].tolist()
    lons = df["cam_longitude"].tolist()

    crime_counts = df["crime_count"].tolist()
    vmin, vmax = min(crime_counts), max(crime_counts)
    if args.color == "rank" and len(df) > 1:
        # 0 = fewest crimes ... 1 = most; cameras with the same count share a colour
        shade = ((df["crime_count"].rank(method="average") - 1) / (len(df) - 1)).tolist()
    else:
        shade = [(c - vmin) / (vmax - vmin) if vmax > vmin else 0.5 for c in crime_counts]

    # --- Camera markers and coverage polygons ---
    cameras = []
    for rank, row in enumerate(df.itertuples(index=False), start=1):
        lat        = row.cam_latitude
        lon        = row.cam_longitude
        count      = row.crime_count
        pai        = row.pai
        area       = row.area
        total_dist = getattr(row, "total_distance_m", None)
        color      = score_color(shade[rank - 1], 0, 1)

        try:
            unique_crimes = json.loads(row.unique_crimes)
        except Exception:
            unique_crimes = []

        popup = (
            f"<b>Rank {rank}</b><br>"
            f"Crime count: {count}<br>"
            f"PAI: {pai:.4f}<br>"
            f"Area: {area:.1f} m²<br>"
            f"Unique crimes: {len(unique_crimes)}<br>"
            + (f"Total distance: {total_dist:,.0f} m" if total_dist is not None else "")
        )

        geometry = None
        try:
            polygon = shapely_wkt.loads(row.polygon)
            if not polygon.is_empty:
                geometry = polygon.__geo_interface__
        except Exception:
            pass

        cameras.append(Camera(
            rank=rank, lat=lat, lon=lon, popup_html=popup, color=color,
            polygon=geometry,
        ))

    # --- Crime locations ---
    extra_layers = []
    if not args.no_crimes:
        all_ids = set()
        for row in df.itertuples(index=False):
            try:
                all_ids.update(json.loads(row.unique_crimes))
            except Exception:
                pass

        print(f"Looking up {len(all_ids)} crimes in {args.crimes}...")
        locations  = fetch_crime_locations(list(all_ids), args.crimes)
        loc_counts = Counter(locations)
        print(f"Plotting {len(loc_counts)} unique crime locations.")

        extra_layers.append(ExtraLayer(
            name="Crimes", kind="circle", color="#d62728", visible=True,
            fill_opacity=0.3, z_index=450,
            features=[
                {
                    "type": "Feature",
                    "properties": {"count": cnt, "radius": 3 + min(cnt, 8)},
                    "geometry": {"type": "Point", "coordinates": [lon, lat]},
                }
                for (lat, lon), cnt in loc_counts.items()
            ],
        ))

    stem = csv_path.stem
    if args.top:
        stem += f"_top{args.top}"
    out_path = csv_path.parent / f"{stem}.html"
    write_map(
        str(out_path),
        cameras,
        title=stem,
        center=[float(np.mean(lons)), float(np.mean(lats))],
        zoom=16,
        legend={"caption": ("Crime count by rank (blue = fewest, red = most)" if args.color == "rank"
                            else "Crime count (blue = low, red = high)"),
                "vmin": vmin, "vmax": vmax, "colors": ["#0000ff", "#ff0000"]},
        extra_layers=extra_layers,
    )
    print(f"Saved {out_path} ({len(df)} cameras)")


if __name__ == "__main__":
    main()
