"""Tiled, file-based version of the --generate pipeline for one large polygon.

The polygon is cut into square tiles. A worker handles one tile at a time and only ever loads
the buildings and crimes that can matter for it: the tile plus a margin of `distance`, because a
camera sees at most `distance` around itself. Memory per worker therefore depends on the tile
size, not on the size of the study area.

Two kinds of input, same machinery:
  * one polygon: candidates anywhere inside it, and PAI is measured against it;
  * a list of centroids (hotspots): candidates inside a circle of `distance` around each centroid,
    and PAI is measured against a reference polygon (the one the centroids were made from), so
    PAI is comparable with a run on the polygon itself.

Method: viewshed by ray casting, score = crimes in view, PAI measured against the reference
polygon. What follows from tiling:
  * the candidate grid and the crime-in-building filter are built per tile;
  * the grid pre-filter only drops candidates that cannot see 2 crimes, so it never changes a result;
  * PAI needs the polygon's total crime count, which is the sum of what each tile counts inside its
    own core, so PAI is completed in the main process after all tiles are done.
"""

import heapq
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import shapely
from pyproj import Geod
from shapely.geometry import Point, box, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree
from tqdm import tqdm

from modules import projection
from modules.file_data import load_crimes, read_buildings
from modules.generate_coverage import _extract_geometry, generate_coverage
from modules.projection import project_polygon

# Crimes count as inside the study area if they lie within this many metres of the polygon
# (boundary included). A hull built from crime locations has crimes exactly on its edge, and an
# edge that is straight in lon/lat is a slightly different line in the metric CRS (up to a few
# decimetres on a city-sized hull), so a strict "inside" test would drop them. Only crime
# membership uses this; the polygon area and the candidate grid use the polygon itself.
EDGE_TOLERANCE_M = 1.0

# The metric CRS comes from modules.projection (configured by main; workers configure it in the
# pool initializer below).
geod = Geod(ellps="WGS84")


def _load_polygon(coord_str):
    from shapely import wkt as shapely_wkt

    try:
        return shapely_wkt.loads(coord_str)
    except Exception:
        return shape(json.loads(coord_str))


def _read_tile_buildings(buildings_src, x0, y0, size, distance):
    """Buildings that can block a view from this tile, or hide a crime inside it, and their union.

    `buildings_src` is the path of the building file (read per tile), or the buildings themselves.
    """
    x1, y1 = x0 + size, y0 + size
    if isinstance(buildings_src, str):
        buildings = read_buildings(
            buildings_src, (x0 - distance, y0 - distance, x1 + distance, y1 + distance)
        )
    else:
        buildings = buildings_src
    return buildings, (unary_union(buildings) if len(buildings) else None)


def _building_geometry(building_union):
    """Wall and corner arrays, and the whole parts of the union, built once per tile."""
    segs, verts = _extract_geometry(building_union)
    parts = None
    if building_union is not None and not building_union.is_empty:
        arr = np.array(list(getattr(building_union, "geoms", [building_union])), dtype=object)
        parts = (arr, STRtree(arr))
    return segs, verts, parts


def _coverage(union, geometry, bounding_polygon, region_proj, region_prepared, distance, lon, lat):
    """The view polygon (WGS84) of a camera. One code path for every use, so a camera's polygon is
    the same whenever and wherever it is computed."""
    segs, verts, parts = geometry
    return generate_coverage(
        union, bounding_polygon, lon, lat, distance,
        segs=segs, verts=verts, clip_proj=region_proj, clip_prepared=region_prepared,
        building_parts=parts,
    )


def _pai(ref_hits, inter_area, ref_total, ref_area):
    """PAI against the reference polygon: (crimes seen / crimes in polygon) / (area seen / area)."""
    if ref_total > 0 and inter_area > 0:
        return (ref_hits / ref_total) / (inter_area / ref_area)
    return 0.0


def _inter_area(coverage_proj, coverage_area, ref_prepared, ref_proj):
    """The part of the view that lies inside the reference polygon."""
    return coverage_area if ref_prepared.contains(coverage_proj) else coverage_proj.intersection(ref_proj).area


def _lattice_in_area(x0, y0, size, step, grid_area):
    """Lattice points (multiples of `step`) in the tile's core that lie inside the candidate area."""
    xs = np.arange(x0, x0 + size, step)
    ys = np.arange(y0, y0 + size, step)
    xx, yy = np.meshgrid(xs, ys)
    gx, gy = xx.ravel(), yy.ravel()
    ok = shapely.contains_xy(grid_area, gx, gy)
    return gx[ok], gy[ok]


def _crime_filter(gx, gy, c_x, c_y, c_count, distance, prefilter_min):
    """Which points have at least `prefilter_min` crimes (every crime at a location counts) within
    `distance`. With 2 or less this drops only points that could never see the 2 crimes a camera
    needs, so no result changes."""
    pairs = STRtree(shapely.points(c_x, c_y)).query(
        shapely.points(gx, gy), predicate="dwithin", distance=distance
    )
    if prefilter_min <= 1:
        ok = np.zeros(len(gx), dtype=bool)
        ok[pairs[0]] = True
        return ok
    return np.bincount(pairs[0], weights=c_count[pairs[1]], minlength=len(gx)) >= prefilter_min


def _tile_candidates(args):
    """The steps shared by every kind of tile pass: buildings, crimes in view range, reference
    count and the candidate lattice after the pre-filter."""
    (
        x0, y0, size, grid_area, ref_proj, crime_poly, region_proj, bounding_polygon, buildings_path,
        distance, step, c_lon, c_lat, c_x, c_y, c_count, c_ids, prefilter_min,
    ) = args
    x1, y1 = x0 + size, y0 + size

    buildings, building_union = _read_tile_buildings(buildings_path, x0, y0, size, distance)

    # Crimes recorded inside a building cannot be seen from outside
    if len(buildings) and len(c_x):
        tree = STRtree(buildings)
        inside = np.unique(tree.query(shapely.points(c_x, c_y), predicate="within")[0])
        if len(inside):
            keep = np.ones(len(c_x), dtype=bool)
            keep[inside] = False
            c_lon, c_lat, c_x, c_y, c_count = (
                c_lon[keep], c_lat[keep], c_x[keep], c_y[keep], c_count[keep]
            )
            c_ids = [ids for ids, k in zip(c_ids, keep) if k]

    # This tile's share of the polygon's crime total (each location belongs to one tile core)
    in_poly = shapely.intersects_xy(crime_poly, c_x, c_y)
    in_core = (c_x >= x0) & (c_x < x1) & (c_y >= y0) & (c_y < y1)
    ref_crimes = int(c_count[in_poly & in_core].sum())

    # Candidate grid: lattice points (multiples of `step`) in the core, inside the candidate area
    # (the polygon, or the circles around the centroids), outside buildings
    gx, gy = _lattice_in_area(x0, y0, size, step, grid_area)
    n_lattice = len(gx)
    if building_union is not None and len(gx):
        ok = ~shapely.contains_xy(building_union, gx, gy)
        gx, gy = gx[ok], gy[ok]
    n_no_buildings = len(gx)

    # A camera only sees `distance`, and a camera must see at least 2 crimes to count, so a point
    # needs at least `prefilter_min` crimes (counting every crime at a location) within `distance`
    if len(gx) and len(c_x):
        ok = _crime_filter(gx, gy, c_x, c_y, c_count, distance, prefilter_min)
        gx, gy = gx[ok], gy[ok]
    else:
        gx, gy = gx[:0], gy[:0]

    return dict(
        building_union=building_union, c_lon=c_lon, c_lat=c_lat, c_count=c_count, c_ids=c_ids,
        in_poly=in_poly, ref_crimes=ref_crimes, gx=gx, gy=gy,
        n_lattice=n_lattice, n_no_buildings=n_no_buildings,
    )


def score_tile_lean(args):
    """Lean pass: only what the selection needs, as arrays. No view polygons are kept (they are
    recomputed for the selected cameras afterwards), so memory per candidate is a few dozen bytes.

    The crime ids in `c_ids` are integers that follow the order of the id strings, so sorting them
    gives the same order as sorting the strings.
    """
    (_, _, _, _, _, _, region_proj, bounding_polygon, _, distance, _, *_) = args
    t = _tile_candidates(args)
    building_union, c_lon, c_lat, c_count, c_ids = (
        t["building_union"], t["c_lon"], t["c_lat"], t["c_count"], t["c_ids"]
    )
    gx, gy = t["gx"], t["gy"]

    lon, lat, dist, lens, ids, in_ref_flags = [], [], [], [], [], []
    if len(gx):
        glon, glat = projection.from_metric().transform(gx, gy)
        crime_tree = STRtree(shapely.points(c_lon, c_lat))
        in_ref = t["in_poly"]
        region_prepared = prep(region_proj)
        geometry = _building_geometry(building_union)

        for pt_lon, pt_lat in zip(glon, glat):
            coverage = _coverage(building_union, geometry, bounding_polygon, region_proj,
                                 region_prepared, distance, pt_lon, pt_lat)
            hits = crime_tree.query(coverage, predicate="intersects")
            counts = c_count[hits]
            if counts.sum() < 2:
                continue

            _, _, distances = geod.inv(
                np.full(len(hits), pt_lon), np.full(len(hits), pt_lat), c_lon[hits], c_lat[hits]
            )
            distances = np.maximum(distances, 1.0)

            lon.append(pt_lon)
            lat.append(pt_lat)
            dist.append(float(distances.sum()))
            cam_ids = np.concatenate([c_ids[i] for i in hits.tolist()])
            cam_flags = np.concatenate([np.full(len(c_ids[i]), in_ref[i]) for i in hits.tolist()])
            by_id = np.argsort(cam_ids, kind="stable")
            ids.append(cam_ids[by_id])
            in_ref_flags.append(cam_flags[by_id])
            lens.append(len(cam_ids))

    packed = dict(
        lon=np.array(lon, dtype=np.float64), lat=np.array(lat, dtype=np.float64),
        dist=np.array(dist, dtype=np.float64), lens=np.array(lens, dtype=np.int64),
        ids=np.concatenate(ids).astype(np.int32) if ids else np.empty(0, dtype=np.int32),
        in_ref=np.concatenate(in_ref_flags) if in_ref_flags else np.empty(0, dtype=bool),
    )
    stats = dict(lattice=t["n_lattice"], no_buildings=t["n_no_buildings"], candidates=len(gx))
    return packed, t["ref_crimes"], stats


def rescore_tile(args):
    """Recompute the view polygon, its area and its part inside the reference polygon for chosen
    cameras of one tile. It rebuilds the tile's buildings exactly as the first pass did, so every
    polygon comes out identical to the one the candidate had when it was scored."""
    x0, y0, size, ref_proj, region_proj, bounding_polygon, buildings_path, distance, lons, lats = args
    _, building_union = _read_tile_buildings(buildings_path, x0, y0, size, distance)
    ref_prepared = prep(ref_proj)
    region_prepared = prep(region_proj)
    geometry = _building_geometry(building_union)
    out = []
    for pt_lon, pt_lat in zip(lons, lats):
        coverage = _coverage(building_union, geometry, bounding_polygon, region_proj,
                             region_prepared, distance, pt_lon, pt_lat)
        coverage_proj = project_polygon(coverage)
        coverage_area = coverage_proj.area
        out.append((coverage, coverage_area, _inter_area(coverage_proj, coverage_area, ref_prepared, ref_proj)))
    return out


def _setup(polygon_str, crime_paths, distance, grid_size, tile_size, year, centroids, reference_polygon):
    """Study area, crimes and tiles. None if there are no crimes anywhere near the area."""
    if tile_size % grid_size:
        raise ValueError(f"tile_size ({tile_size}) must be a multiple of grid_size ({grid_size})")

    if centroids is not None:
        if reference_polygon is None:
            raise ValueError("centroid input needs a reference polygon for PAI (--polygon)")
        ref_proj = project_polygon(_load_polygon(reference_polygon))
        points = [projection.to_metric().transform(lon, lat) for lat, lon in centroids]
        # each hotspot's grid is a circle of `distance` around its centroid
        grid_area = unary_union([Point(x, y).buffer(distance) for x, y in points])
    else:
        ref_proj = project_polygon(_load_polygon(polygon_str))
        grid_area = ref_proj

    region_proj = grid_area.buffer(distance)  # candidate area buffered by `distance`
    bounding_polygon = transform(projection.from_metric().transform, region_proj)
    ref_area = ref_proj.area
    crime_poly = ref_proj.buffer(EDGE_TOLERANCE_M)  # study area for crime membership

    # Crimes are few, so they are loaded once; each tile gets the ones near it
    print("Loading crimes...", flush=True, file=sys.stderr)
    crimes = load_crimes(crime_paths, year)
    cx, cy = projection.to_metric().transform(crimes["lons"], crimes["lats"])
    cx, cy = np.asarray(cx), np.asarray(cy)
    # crimes can matter for a camera (inside region_proj) or for the PAI total (inside the reference)
    rminx, rminy, rmaxx, rmaxy = unary_union([region_proj, ref_proj]).bounds
    in_region = (cx >= rminx) & (cx <= rmaxx) & (cy >= rminy) & (cy <= rmaxy)
    if not in_region.any():
        return None
    sel = np.nonzero(in_region)[0]

    # Tiles whose core touches the candidate area or the reference polygon (the latter only counts
    # crimes for the PAI total)
    cover = unary_union([grid_area, ref_proj])
    minx, miny, maxx, maxy = cover.bounds
    poly_prepared = prep(cover)
    tiles = [
        (x, y)
        for x in np.arange(math.floor(minx / tile_size) * tile_size, maxx, tile_size)
        for y in np.arange(math.floor(miny / tile_size) * tile_size, maxy, tile_size)
        if poly_prepared.intersects(box(x, y, x + tile_size, y + tile_size))
    ]
    print(f"{len(tiles)} tiles of {tile_size} m", flush=True, file=sys.stderr)

    return dict(
        ref_proj=ref_proj, grid_area=grid_area, region_proj=region_proj, bounding_polygon=bounding_polygon,
        ref_area=ref_area, crime_poly=crime_poly, tiles=tiles,
        lons=crimes["lons"][sel], lats=crimes["lats"][sel], cx=cx[sel], cy=cy[sel],
        counts=crimes["counts"][sel], ids=[crimes["ids"][i] for i in sel],
    )


def _tile_args(S, x, y, tile_size, buildings_path, distance, grid_size, ids, prefilter_min):
    """The task for one tile: the geometry plus the crimes within `distance` of its core."""
    near = (
        (S["cx"] >= x - distance) & (S["cx"] < x + tile_size + distance)
        & (S["cy"] >= y - distance) & (S["cy"] < y + tile_size + distance)
    )
    idx = np.nonzero(near)[0]
    return (
        float(x), float(y), float(tile_size), S["grid_area"], S["ref_proj"], S["crime_poly"], S["region_proj"],
        S["bounding_polygon"], buildings_path, distance, grid_size,
        S["lons"][idx], S["lats"][idx], S["cx"][idx], S["cy"][idx], S["counts"][idx], [ids[i] for i in idx],
        prefilter_min,
    )


def _pool(max_workers):
    # workers start fresh, so each one is told which metric CRS to use
    return ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=projection.configure,
        initargs=(projection.metric_crs().to_wkt(),),
    )


def select_greedy(dist, lens, ids, top_n=None):
    """Greedy selection on arrays: each round takes the candidate that sees the most crimes not yet
    seen by an earlier pick, ties by the smallest total distance, then arrival order. A candidate
    that shares crimes with earlier picks stays in the race with its reduced count.

    The counts only ever decrease, so a lazy priority queue is enough: a candidate's count is
    recomputed when it reaches the top, and it is put back if it has dropped. The initial order is
    one sorted array; only re-queued candidates go into the heap.

    dist, lens: per candidate; ids: all crime ids, candidate after candidate (integers).
    Returns the picked candidate indices in selection order, and for each pick a boolean mask over
    its crimes that marks the new ones. Stops at `top_n` picks or when no candidate adds 2 crimes.
    """
    n = len(lens)
    starts = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lens, out=starts[1:])
    order = np.argsort(dist, kind="stable")
    order = order[np.argsort(-lens[order], kind="stable")]  # most crimes, then smallest distance, then arrival

    claimed = np.zeros(int(ids.max()) + 1 if len(ids) else 1, dtype=bool)
    limit = top_n or n
    heap, pos = [], 0
    picks, masks = [], []
    while len(picks) < limit:
        # the best stored entry: the next one in the sorted array or the top of the heap
        fresh = (-int(lens[order[pos]]), float(dist[order[pos]]), int(order[pos])) if pos < n else None
        if heap and (fresh is None or heap[0] < fresh):
            entry = heapq.heappop(heap)
        elif fresh is not None:
            entry = fresh
            pos += 1
        else:
            break
        stored, d, p = -entry[0], entry[1], entry[2]
        if stored < 2:
            break  # no candidate can add two new crimes any more
        new = ~claimed[ids[starts[p]:starts[p + 1]]]
        current = int(new.sum())
        if current != stored:
            if current >= 2:
                heapq.heappush(heap, (-current, d, p))
            continue
        claimed[ids[starts[p]:starts[p + 1]]] = True
        picks.append(p)
        masks.append(new)
    return picks, masks


def run_tiled_selection(
    polygon_str, buildings_path, crime_paths, distance=100, grid_size=10, tile_size=1000,
    max_workers=8, year="all", *, centroids=None, reference_polygon=None, top_n=None, prefilter_min_crimes=2,
    centroid_ranks=None,
):
    """The selected cameras, best first. Each camera's crimes are the ones it adds: crimes already
    seen by an earlier camera are not counted again.

    With `centroid_ranks` (one per centroid), each camera gets "hotspot_rank": the best (lowest) rank
    among the centroids whose circle (radius `distance`) contains the camera's grid point, i.e. the
    ones that generated it.

    Workers keep only compact arrays per candidate. After the selection, the view polygon and area
    are recomputed for the selected cameras only.
    """
    S = _setup(polygon_str, crime_paths, distance, grid_size, tile_size, year, centroids, reference_polygon)
    if S is None:
        return []

    # Crime ids as integers that follow the order of the id strings (so sorting them gives the same
    # order as sorting the strings); id_strings maps them back.
    flat = np.array([cid for ids_ in S["ids"] for cid in ids_])
    rank = np.empty(len(flat), dtype=np.int32)
    by_string = np.argsort(flat, kind="stable")
    rank[by_string] = np.arange(len(flat), dtype=np.int32)
    id_strings = flat[by_string]
    cuts = np.cumsum([len(ids_) for ids_ in S["ids"]])[:-1]
    uid_lists = np.split(rank, cuts)

    tiles = S["tiles"]
    tasks = [_tile_args(S, x, y, tile_size, buildings_path, distance, grid_size, uid_lists, prefilter_min_crimes)
             for x, y in tiles]

    ref_total = 0
    funnel = dict(lattice=0, no_buildings=0, candidates=0)
    packed = {}
    with _pool(max_workers) as executor:
        futures = {executor.submit(score_tile_lean, t): i for i, t in enumerate(tasks)}
        for f in tqdm(as_completed(futures), total=len(futures), desc="Scoring tiles", file=sys.stderr):
            tile_packed, tile_ref, tile_stats = f.result()
            packed[futures[f]] = tile_packed
            ref_total += tile_ref
            for key in funnel:
                funnel[key] += tile_stats[key]
        n_candidates = funnel["candidates"]

        # merge in tile order, so the arrival order of tied candidates is the same on every run
        order = sorted(packed)
        cat = lambda key: np.concatenate([packed[i][key] for i in order])
        lon, lat, dist, lens, ids, in_ref = (cat(k) for k in ("lon", "lat", "dist", "lens", "ids", "in_ref"))
        tile_of = np.concatenate([np.full(len(packed[i]["lon"]), i, dtype=np.int32) for i in order])
        del packed
        print(f"Candidate grid points: {funnel['lattice']:,} in the area -> {funnel['no_buildings']:,} outside buildings -> "
              f"{n_candidates:,} after the crime filter -> {len(lon):,} scored (saw at least 2 crimes)",
              flush=True, file=sys.stderr)

        picks, new_masks = select_greedy(dist, lens, ids, top_n)

        # recompute the view of the selected cameras, tile by tile
        by_tile = {}
        for k, p in enumerate(picks):
            by_tile.setdefault(int(tile_of[p]), []).append(k)
        futures = {}
        for t, ks in by_tile.items():
            x, y = tiles[t]
            args = (float(x), float(y), float(tile_size), S["ref_proj"], S["region_proj"], S["bounding_polygon"],
                    buildings_path, distance, lon[[picks[k] for k in ks]], lat[[picks[k] for k in ks]])
            futures[executor.submit(rescore_tile, args)] = ks
        views = [None] * len(picks)
        for f, ks in futures.items():
            for k, view in zip(ks, f.result()):
                views[k] = view

    starts = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=starts[1:])
    if centroid_ranks is not None and picks:
        to_metric = projection.to_metric()
        cen = np.array([to_metric.transform(lo, la) for la, lo in centroids])
        cam = np.array([to_metric.transform(lon[p], lat[p]) for p in picks])
        d2 = ((cam[:, None, :] - cen[None, :, :]) ** 2).sum(axis=2)
        ranks = np.asarray(centroid_ranks, dtype=float)
        # 1 cm slack for the lon/lat round trip; a point is always inside at least one circle
        owner = np.argmin(np.where(d2 <= (distance + 0.01) ** 2, ranks[None, :], np.inf), axis=1)
    cameras = []
    for k, p in enumerate(picks):
        coverage, coverage_area, inter_area = views[k]
        crime_ids = id_strings[ids[starts[p]:starts[p + 1]][new_masks[k]]].tolist()
        new_in_ref = int(in_ref[starts[p]:starts[p + 1]][new_masks[k]].sum())
        cameras.append({
            "grid_point": Point(lon[p], lat[p]),
            "score": float(len(crime_ids)),
            "totalDistance": float(dist[p]),
            "polygon": coverage,
            "connectedCrimes": len(crime_ids),
            "unique_crimes": crime_ids,
            "coverage_area": coverage_area,
            "pai": _pai(new_in_ref, inter_area, ref_total, S["ref_area"]),
            "reference_area": S["ref_area"],
            "reference_total_crimes": ref_total,
            **({"hotspot_rank": centroid_ranks[owner[k]]} if centroid_ranks is not None else {}),
        })
    return cameras
