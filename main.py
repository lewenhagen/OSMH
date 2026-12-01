import argparse
import os
import time
from pathlib import Path

import pandas as pd

from modules.coverage import run_coverage
from modules import projection
from modules.manage_result import PeakMemoryMonitor, save_results_csv, save_run_metadata
from modules.tiled_pipeline import run_tiled_selection


def coverage(args):
    run_coverage(args)


def _ensure_wgs84(wkt_str):
    """Reproject WKT to WGS84 if it looks like SWEREF99 (EPSG:3006)."""
    from shapely import wkt as shapely_wkt
    import geopandas as gpd

    geom = shapely_wkt.loads(wkt_str)
    x, y = geom.centroid.x, geom.centroid.y
    if abs(x) > 180 or abs(y) > 90:
        gdf = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:3006")
        geom = gdf.to_crs("EPSG:4326").geometry.iloc[0]
        print(f"  Reprojected WKT from SWEREF99 to WGS84")
    return geom.wkt


def generate(args):
    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    hotspot_files = args.hotspots if args.hotspots else [args.hotspot]

    for hotspot_file in hotspot_files:
        start = time.perf_counter()
        memory = PeakMemoryMonitor().start()
        safe_name = Path(hotspot_file).stem.replace(" ", "_")
        print(f"\nGenerating results for {hotspot_file}...")

        df = pd.read_csv(hotspot_file, encoding="utf-8-sig")
        if "wkt" in df.columns:
            coord_list = [
                _ensure_wgs84(w)
                for w in df["wkt"].str.strip().str.strip('"').str.strip("'").dropna()
            ]
            area = True
        elif "latitude" in df.columns and "longitude" in df.columns:
            coord_list = df.apply(
                lambda r: f"{r.latitude},{r.longitude}", axis=1
            ).tolist()
            area = False
        else:
            raise ValueError(
                f"{hotspot_file}: CSV must have 'wkt' or 'latitude'/'longitude' columns"
            )

        # PAI is measured against a reference polygon: the input polygon itself, or for a list of
        # centroids the polygon they were made from, so PAI is comparable between the two modes.
        if area:
            if len(coord_list) != 1:
                raise SystemExit("--generate supports one polygon, or a list of centroids")
            if args.polygon:
                print("Note: --polygon is ignored for a polygon input; it is its own PAI reference.")
            polygon_str, centroids, reference_polygon = coord_list[0], None, None
            centroid_ranks = None
        else:
            if not args.polygon:
                raise SystemExit(
                    "A list of centroids needs --polygon FILE, the polygon the centroids were "
                    "made from (PAI is measured against it)"
                )
            ref_df = pd.read_csv(args.polygon, encoding="utf-8-sig")
            reference_polygon = _ensure_wgs84(
                ref_df["wkt"].str.strip().str.strip('"').str.strip("'").dropna().iloc[0]
            )
            polygon_str = None
            centroids = [tuple(map(float, c.split(","))) for c in coord_list]
            centroid_ranks = df["rank"].tolist() if "rank" in df.columns else None

        # The metric projection (distances, areas, grid) is set from the study area unless given:
        # EPSG:3006 inside Sweden, otherwise the UTM zone of the area's centre.
        from shapely import wkt as shapely_wkt

        centre = shapely_wkt.loads(polygon_str or reference_polygon).centroid
        projection.configure(args.crs or projection.choose_crs(centre.x, centre.y))
        print(f"Metric projection: {projection.metric_crs().name} "
              f"({projection.metric_crs().to_string()})", flush=True)

        tiled = dict(
            distance=args.distance,
            grid_size=args.grid_size,
            tile_size=args.tile_size,
            max_workers=args.workers,
            year=args.year,
            centroids=centroids,
            centroid_ranks=centroid_ranks,
            reference_polygon=reference_polygon,
            prefilter_min_crimes=args.prefilter_min_crimes,
        )
        flat = run_tiled_selection(
            polygon_str, args.buildings, args.crimes, top_n=args.top_n, **tiled
        )
        results = [flat]
        results = [h for h in results if h]

        if not results:
            memory.stop()
            print(f"No results for {hotspot_file}, skipping.")
            continue

        if args.top_n:
            flat = flat[: args.top_n]

        year_tag = f"_{args.year}" if args.year != "all" else ""
        suffix = f"_top{args.top_n}" if args.top_n else ""
        csv_path = os.path.join(out_dir, f"COPS_{safe_name}{year_tag}{suffix}.csv")
        save_results_csv(csv_path, [flat])

        # One wall-clock time for the whole run on this file (read CSV -> fetch -> score ->
        # claim -> result CSV written), measured the same way in polygon and hotspot-list mode.
        elapsed = time.perf_counter() - start
        memory.stop()
        save_run_metadata(
            os.path.join(out_dir, f"COPS_{safe_name}{year_tag}{suffix}_meta.csv"),
            elapsed,
            safe_name,
            args,
            memory=memory,
            extra={
                "metric_crs": projection.metric_crs().to_string(),
                **({
                    "pai_reference_area_m2": round(flat[0]["reference_area"], 1),
                    "pai_reference_crimes": flat[0]["reference_total_crimes"],
                } if flat and flat[0].get("reference_area") is not None else {}),
            },
        )
        print(f"Saved {csv_path}")

        if args.time:
            print(f"[{safe_name}] Generation time: {elapsed:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="COPS: camera placement from buildings (GeoParquet) and crimes (CSV)")

    # Mode
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument(
        "--generate",
        action="store_true",
        help="Run pipeline and save scored grid points to CSV",
    )
    mode.add_argument(
        "--coverage",
        action="store_true",
        help="Generate coverage area map without crime scoring",
    )

    # Generate args
    parser.add_argument("--hotspots", type=str, nargs="+")
    parser.add_argument("--hotspot", type=str, default=None)
    parser.add_argument("--crs", type=str, default=None,
                        help="Metric CRS for distances, areas and the grid, e.g. EPSG:32618. "
                        "Must use metres. Default: EPSG:3006 inside Sweden, otherwise the UTM zone of the area")
    parser.add_argument("--buildings", type=str, default="buildings/sweden.parquet",
                        help="GeoParquet file with building footprints")
    parser.add_argument("--crimes", type=str, nargs="+", default=["crimes"],
                        help="Crime CSV files, globs or folders")
    parser.add_argument("--prefilter_min_crimes", type=int, default=2,
                        help="A candidate point is kept only if at least this many crimes lie within --distance "
                        "of it. 2 (default) only drops points that could never see the 2 crimes "
                        "a camera needs, so the result is the same as 1 but faster; higher values change the result")
    parser.add_argument("--tile_size", type=int, default=1000,
                        help="Tile side in metres, a multiple of --grid_size")
    parser.add_argument(
        "--polygon",
        type=str,
        default=None,
        help="CSV with a 'wkt' polygon used as the PAI reference (area and crimes inside it). "
        "Pass the polygon the hotspot centroids were created from to make PAI comparable with "
        "a run on the polygon itself. Default: a polygon input is its own reference.",
    )
    parser.add_argument("--grid_size", type=int, default=10)
    parser.add_argument(
        "--year",
        type=str,
        default="all",
        help="Only use crimes from this year, e.g. 2023 (default: all years)",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=None,
        help="Save only the top N camera positions (default: all)",
    )

    parser.add_argument("--workers", type=int, default=os.cpu_count() - 1)

    # Shared
    parser.add_argument("--distance", type=int, default=100)
    parser.add_argument("--time", action="store_true")

    args = parser.parse_args()

    overall_start = time.time()

    if args.coverage:
        coverage(args)
    else:
        generate(args)

    if args.time:
        print(f"\nTotal time: {time.time() - overall_start:.2f}s")


if __name__ == "__main__":
    main()
