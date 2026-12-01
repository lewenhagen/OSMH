from modules import projection
from modules.file_data import read_buildings
from modules.generate_coverage import generate_coverage
from modules.projection import project_polygon

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union
from shapely import wkt as shapely_wkt
from tqdm import tqdm

import pandas as pd
import os, sys, time



def _snap_outside_buildings(pt_lon, pt_lat, building_union):
    from shapely.geometry import Point
    import numpy as np

    transformer = projection.to_metric()
    transformer_back = projection.from_metric()

    cx, cy = transformer.transform(pt_lon, pt_lat)
    if building_union is None or not building_union.contains(Point(cx, cy)):
        return pt_lon, pt_lat

    # Try increasing distances until we escape the building
    for step_m in np.arange(0.5, 50.0, 0.5):
        for deg in range(0, 360, 5):
            rad = np.radians(deg)
            candidate = Point(cx + step_m * np.cos(rad), cy + step_m * np.sin(rad))
            if not building_union.contains(candidate):
                snapped_lon, snapped_lat = transformer_back.transform(candidate.x, candidate.y)
                return snapped_lon, snapped_lat

    return pt_lon, pt_lat  # fallback


def _snap_to_building_corner(pt_lon, pt_lat, building_geoms, snap_distance=5.0, offset_m=0.5):
    """
    If pt is within snap_distance metres of a building corner, relocate it
    offset_m outside that corner along the exterior angle bisector so the
    camera has the widest viewshed along both adjacent walls.
    Building geometries are already in the metric CRS (modules.projection); only the camera
    position needs projecting.
    """
    import numpy as np

    if not building_geoms:
        return pt_lon, pt_lat

    transformer = projection.to_metric()
    transformer_back = projection.from_metric()

    cx, cy = transformer.transform(pt_lon, pt_lat)

    best_dist = float("inf")
    best_pos = None

    for b in building_geoms:
        geom = shape(b["geometry"]) if isinstance(b, dict) and "geometry" in b else shape(b)
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            # Coordinates are already in the metric CRS — no re-projection needed
            coords = list(poly.exterior.coords)
            n = len(coords) - 1  # closed ring: last == first

            for i in range(n):
                vx, vy = coords[i]
                dist = np.hypot(vx - cx, vy - cy)

                if dist >= best_dist or dist > snap_distance:
                    continue

                prev_x, prev_y = coords[(i - 1) % n]
                next_x, next_y = coords[(i + 1) % n]

                v1 = np.array([prev_x - vx, prev_y - vy])
                v2 = np.array([next_x - vx, next_y - vy])
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 == 0 or n2 == 0:
                    continue

                # Interior bisector points into the building; negate for exterior
                bisector = -(v1 / n1 + v2 / n2)
                nb = np.linalg.norm(bisector)
                if nb == 0:
                    continue

                best_dist = dist
                best_pos = np.array([vx, vy]) + offset_m * (bisector / nb)

    if best_pos is not None:
        return transformer_back.transform(best_pos[0], best_pos[1])

    return pt_lon, pt_lat


def _buildings_near(buildings_path, pt_lon, pt_lat, distance):
    """The buildings in the box of 2 x distance around a position, read from the building file, and
    that box as a WGS84 polygon (the region the view is clipped to)."""
    to_metric, from_metric = projection.to_metric(), projection.from_metric()
    cx, cy = to_metric.transform(pt_lon, pt_lat)
    min_x, min_y, max_x, max_y = Point(cx, cy).buffer(distance * 2).bounds
    corners = [from_metric.transform(x, y) for x, y in
               [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]]
    bounding_box = box(
        min(c[0] for c in corners), min(c[1] for c in corners),
        max(c[0] for c in corners), max(c[1] for c in corners),
    )
    return list(read_buildings(buildings_path, (min_x, min_y, max_x, max_y))), bounding_box


def _coverage_worker(args):
    coord, distance, area, row_data, buildings_path = args

    if area:
        geom = shapely_wkt.loads(coord)
        centroid = geom.centroid
        pt_lon, pt_lat = centroid.x, centroid.y
        coord_str = f"{pt_lat},{pt_lon}"
    else:
        pt_lon, pt_lat = coord
        coord_str = f"{pt_lat},{pt_lon}"

    buildings, bounding_box = _buildings_near(buildings_path, pt_lon, pt_lat, distance)
    building_union = unary_union(buildings) if buildings else None

    pt_lon, pt_lat = _snap_to_building_corner(pt_lon, pt_lat, buildings)
    pt_lon, pt_lat = _snap_outside_buildings(pt_lon, pt_lat, building_union)

    coverage_poly = generate_coverage(
        building_union, bounding_box, pt_lon, pt_lat, distance
    )

    if not coverage_poly.is_valid:
        coverage_poly = coverage_poly.buffer(0)

    return {
        "grid_point":       Point(pt_lon, pt_lat),
        "score":            0.0,
        "totalDistance":    0.0,
        "polygon":          coverage_poly,
        "connectedCrimes":  0,
        "pai":              0.0,
        "crimes_raw":       {},
        "bounding_box":     bounding_box,
        "bounding_polygon": coverage_poly,
        "coverage_area":    project_polygon(coverage_poly).area,
        "row_data":         row_data,
    }


def run_coverage(args):
    out_dir = "output/main"
    os.makedirs(out_dir, exist_ok=True)

    hotspot_files = args.hotspots if args.hotspots else [args.hotspot]

    for hotspot_file in hotspot_files:
        start = time.time()
        safe_name = Path(hotspot_file).stem.replace(" ", "_")
        print(f"\nGenerating coverage for {hotspot_file}...")

        df = pd.read_csv(hotspot_file, encoding="utf-8-sig")
        if "wkt" in df.columns:
            df = df.dropna(subset=["wkt"]).reset_index(drop=True)
            coords = df["wkt"].str.strip().str.strip('"').str.strip("'").tolist()
            area = True
        elif "latitude" in df.columns and "longitude" in df.columns:
            total = len(df)
            df = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
            dropped = total - len(df)
            if dropped:
                print(f"  Skipping {dropped} rows with missing latitude/longitude.")
            coords = df.apply(lambda r: (r.longitude, r.latitude), axis=1).tolist()
            area = False
        else:
            raise ValueError(f"{hotspot_file}: CSV must have 'wkt' or 'latitude'/'longitude' columns")

        if not Path(args.buildings).exists():
            raise SystemExit(f"Building file not found: {args.buildings} (give it with --buildings)")

        # The metric projection (distances, areas) is set from where the cameras are, unless given:
        # EPSG:3006 inside Sweden, otherwise the UTM zone of their centre.
        if area:
            centre = shapely_wkt.loads(coords[0]).centroid
            centre_lon, centre_lat = centre.x, centre.y
        else:
            centre_lon = sum(c[0] for c in coords) / len(coords)
            centre_lat = sum(c[1] for c in coords) / len(coords)
        projection.configure(args.crs or projection.choose_crs(centre_lon, centre_lat))
        print(f"Metric projection: {projection.metric_crs().name} ({projection.metric_crs().to_string()})")

        row_dicts = df.to_dict(orient="records")
        worker_args = [
            (coord, args.distance, area, row_dicts[i], args.buildings)
            for i, coord in enumerate(coords)
        ]

        results_flat = [None] * len(coords)
        # workers start fresh, so each one is told which metric CRS to use
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=projection.configure,
            initargs=(projection.metric_crs().to_wkt(),),
        ) as executor:
            futures = {
                executor.submit(_coverage_worker, w): i
                for i, w in enumerate(worker_args)
            }
            for f in tqdm(as_completed(futures), total=len(futures), desc="Generating coverage", file=sys.stderr):
                idx = futures[f]
                try:
                    results_flat[idx] = f.result()
                except Exception as e:
                    print(f"Warning: coord {idx} failed: {e}", file=sys.stderr)

        results = [[cam] for cam in results_flat if cam is not None]

        if not results:
            print(f"No results for {hotspot_file}, skipping.")
            continue

        file_name = f"{safe_name}_coverage_{args.distance}m"
        map_path  = os.path.join(out_dir, f"{file_name}.html")
        csv_path  = os.path.join(out_dir, f"{file_name}.csv")

        visualize_coverage(
            results,
            filename=map_path,
            zoom_start=16,
        )

        save_coverage_csv(csv_path, results)
        print(f"Saved {map_path} and {csv_path} ({len(results)} locations)")

        shp_path = os.path.join(out_dir, f"{file_name}.shp")
        save_coverage_shapefile(shp_path, results)

        if args.time:
            print(f"[{safe_name}] Coverage time: {time.time() - start:.2f}s")



def visualize_coverage(results, filename, zoom_start=17):
    import numpy as np

    from modules.maplibre_map import Camera, write_map

    valid_results = [res for res in results if res]
    if not valid_results:
        print("No valid results to visualize")
        return

    all_cameras = [cam for hotspot in valid_results for cam in hotspot]

    lats = [cam["grid_point"].y for cam in all_cameras if cam.get("grid_point")]
    lons = [cam["grid_point"].x for cam in all_cameras if cam.get("grid_point")]

    if not lats:
        print("No valid coordinates found in results")
        return

    # one layer toggle per camera, but only while the list stays usable
    toggle_groups = len(valid_results) <= 15

    cameras = []
    rank = 0
    for i, hotspot in enumerate(valid_results):
        for cam in hotspot:
            pt = cam.get("grid_point")
            if not pt:
                continue
            rank += 1
            polygon = cam.get("polygon")
            cameras.append(Camera(
                rank=rank,
                lat=pt.y,
                lon=pt.x,
                popup_html=(
                    f"<b>Camera {i + 1}</b><br>"
                    f"Lat: {pt.y:.6f}<br>"
                    f"Lon: {pt.x:.6f}<br>"
                    f"Coverage Area: {cam.get('coverage_area', 0):.1f} m²"
                ),
                color="#0000ff",
                polygon=polygon.__geo_interface__ if polygon and not polygon.is_empty else None,
                group=f"Camera {i + 1}" if toggle_groups else "",
            ))

    write_map(
        filename,
        cameras,
        title="COPS coverage",
        center=[float(np.mean(lons)), float(np.mean(lats))],
        zoom=zoom_start,
        slider=False,
    )




def save_coverage_csv(csv_path, results):
    import csv

    # Collect input column names from the first result that has row_data
    input_cols = []
    for hotspot in results:
        for cam in hotspot:
            if cam.get("row_data"):
                input_cols = list(cam["row_data"].keys())
                break
        if input_cols:
            break

    fieldnames = input_cols + ["cam_latitude", "cam_longitude", "polygon_wkt", "area_m2"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for hotspot in results:
            for cam in hotspot:
                pt = cam["grid_point"]
                writer.writerow({
                    **(cam.get("row_data") or {}),
                    "cam_latitude":  pt.y,
                    "cam_longitude": pt.x,
                    "polygon_wkt":   cam["polygon"].wkt if cam.get("polygon") is not None else "",
                    "area_m2":       round(cam.get("coverage_area", 0), 1),
                })


def save_coverage_shapefile(shp_path, results):
    import geopandas as gpd
    from shapely.geometry import Point

    rows = []
    for cam_idx, hotspot in enumerate(results):
        for cam in hotspot:
            pt = cam["grid_point"]
            row = {**(cam.get("row_data") or {})}
            row["cam_latitude"]  = pt.y
            row["cam_longitude"] = pt.x
            row["area_m2"]       = round(cam.get("coverage_area", 0), 1)
            row["geometry"]      = cam["polygon"]
            rows.append(row)
    gpkg_path = shp_path.replace(".shp", ".gpkg")
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    gdf.to_file(gpkg_path, driver="GPKG")  # WGS84 for sharing
    
    # the same layer in the metric CRS used for the calculations (EPSG:3006 keeps its old file name)
    crs = projection.metric_crs()
    code = crs.to_epsg()
    suffix = "sweref99" if code == 3006 else (f"epsg{code}" if code else "metric")
    gdf.to_crs(crs).to_file(gpkg_path.replace(".gpkg", f"_{suffix}.gpkg"), driver="GPKG")

    print(f"Saved {gpkg_path}")