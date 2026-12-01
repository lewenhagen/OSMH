from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.ops import transform, unary_union
import numpy as np
import shapely
from modules import projection
from modules.projection import project_polygon

# ------------------------
# Globals
# ------------------------
# The metric projection is not fixed here: modules.projection holds the current one.
_BACKGROUND_RAYS   = 36  # evenly-spaced fallback rays (every 10°)
_MAX_VERTEX_ANGLES = 360  # cap on unique vertex angles; avoids N×E blowup in dense scenes

_EPS_U = 1e-9  # tolerance on segment-fraction validity (dimensionless, [0,1])
_EPS_T = 1e-6  # tolerance on ray-distance validity (metres)


def _extract_geometry(building_union):
    """Extract edge segments and vertex coordinates from building_union.

    Returns
    -------
    segs  : float64 (E, 4) — edge segments as (ax, ay, bx, by), or None
    verts : float64 (V, 2) — deduplicated vertex coordinates, or None

    Call once per scoring chunk (building_union is shared across all cameras)
    and pass both arrays to generate_coverage via segs= and verts=.
    """
    segs_list  = []
    verts_list = []

    def _add_ring(coords):
        c = list(coords)
        for i in range(len(c) - 1):
            segs_list.append((c[i][0], c[i][1], c[i + 1][0], c[i + 1][1]))
            verts_list.append((c[i][0], c[i][1]))

    if building_union is None or building_union.is_empty:
        return None, None

    geoms = (
        building_union.geoms
        if building_union.geom_type == "MultiPolygon"
        else [building_union]
    )
    for poly in geoms:
        _add_ring(poly.exterior.coords)
        for ring in poly.interiors:
            _add_ring(ring.coords)

    segs  = np.array(segs_list,  dtype=np.float64) if segs_list  else None
    verts = np.unique(np.array(verts_list, dtype=np.float64), axis=0) if verts_list else None
    return segs, verts


def _polygonal_only(geom):
    """Reduce a GEOS result down to just its polygon area, with holes
    stripped to match this module's solid-polygon convention.

    intersection()/difference() can occasionally return a GeometryCollection
    mixing a real polygon with a degenerate, zero-area artifact (e.g. a
    single duplicated-point "line") where two shapes touch exactly along an
    edge. Left unhandled, that raw GeometryCollection gets saved as the
    camera's coverage shape and is rejected by strict GeoJSON consumers.
    Returns an empty Polygon if nothing
    polygonal survives.
    """
    if geom.geom_type == "Polygon":
        polys = [] if geom.is_empty else [geom]
    elif geom.geom_type == "MultiPolygon":
        polys = [g for g in geom.geoms if not g.is_empty]
    elif geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and not g.is_empty]
    else:
        polys = []

    if not polys:
        return Polygon()
    return unary_union([Polygon(p.exterior) for p in polys])


def _vertex_angles(cx, cy, verts, distance):
    """
    Compute cast angles using vectorized numpy operations.

    Casts one ray per building corner within `distance` (exact angle, no epsilon offset)
    so the ray hits the corner itself and does not peek around it.
    Adds _BACKGROUND_RAYS evenly-spaced fallback angles for open areas.
    Caps unique vertex angles at _MAX_VERTEX_ANGLES to bound N×E in dense scenes.
    """
    background = np.linspace(-np.pi, np.pi, _BACKGROUND_RAYS, endpoint=False)

    if verts is None or len(verts) == 0:
        return background

    # Vectorized distance filter
    dv = verts - np.array([cx, cy])          # (V, 2)
    within = (dv[:, 0]**2 + dv[:, 1]**2) <= distance * distance

    if not within.any():
        return background

    raw = np.unique(np.arctan2(dv[within, 1], dv[within, 0]))  # sorted, deduplicated

    # Cap to avoid O(N*E) blowup with very complex building geometry
    if len(raw) > _MAX_VERTEX_ANGLES:
        idx = np.round(np.linspace(0, len(raw) - 1, _MAX_VERTEX_ANGLES)).astype(int)
        raw = raw[np.unique(idx)]

    return np.unique(np.concatenate([background, raw]))


def _cast_rays(cx, cy, angles, segs, distance):
    """
    Vectorized ray-segment intersection.
    Returns (N, 2) hit coordinates (or perimeter point where no building blocks).

    Segments are AABB-filtered per camera before building the N×E matrix so
    compute and memory scale with nearby geometry only.

    Parametric form:
        ray:     P + t*D        (t in [0, distance])
        segment: A + u*(B-A)   (u in [0, 1])

        denom = Dx*(By-Ay) - Dy*(Bx-Ax)
        t     = (qx*(By-Ay) - qy*(Bx-Ax)) / denom   where q = A - P
        u     = (qx*Dy - qy*Dx) / denom
    """
    dx = np.cos(angles)  # (N,)
    dy = np.sin(angles)  # (N,)

    if segs is None or len(segs) == 0:
        return np.column_stack([cx + dx * distance, cy + dy * distance])

    ax, ay = segs[:, 0], segs[:, 1]
    bx, by = segs[:, 2], segs[:, 3]

    # AABB filter: drop segments whose bounding box cannot intersect the camera circle
    nearby = (
        (np.minimum(ax, bx) <= cx + distance) &
        (np.maximum(ax, bx) >= cx - distance) &
        (np.minimum(ay, by) <= cy + distance) &
        (np.maximum(ay, by) >= cy - distance)
    )
    if not nearby.any():
        return np.column_stack([cx + dx * distance, cy + dy * distance])

    ax, ay = ax[nearby], ay[nearby]
    bx, by = bx[nearby], by[nearby]
    sbx = bx - ax  # (E',)
    sby = by - ay  # (E',)
    qx  = ax - cx  # (E',)
    qy  = ay - cy  # (E',)

    # (N, E') intersection parameters
    denom = dx[:, None] * sby[None, :] - dy[:, None] * sbx[None, :]
    num_t = qx * sby - qy * sbx   # (E',) — ray-independent numerator

    with np.errstate(divide="ignore", invalid="ignore"):
        t = num_t[None, :] / denom                                               # (N, E')
        u = (qx[None, :] * dy[:, None] - qy[None, :] * dx[:, None]) / denom    # (N, E')

    # Rays are cast at exact corner angles (see _vertex_angles), so u is
    # frequently meant to land exactly on 0 or 1 -- floating-point rounding
    # can push it just outside that range depending on the segment's
    # coordinate order, which differs depending on which union produced the
    # polygon. A tiny epsilon keeps corner hits stable regardless of that
    # incidental ordering.
    valid = (
        np.isfinite(t)
        & (t >= -_EPS_T) & (t <= distance + _EPS_T)
        & (u >= -_EPS_U) & (u <= 1 + _EPS_U)
    )
    t[~valid] = np.inf

    t_min     = t.min(axis=1)
    t_clamped = np.clip(np.where(np.isfinite(t_min), t_min, distance), 0.0, distance)

    return np.column_stack([cx + dx * t_clamped, cy + dy * t_clamped])


def generate_coverage(
    building_union,
    clip_region,
    center_lon,
    center_lat,
    distance,
    n_rays=None,
    prepped_buildings=None,
    clip_proj=None,
    clip_prepared=None,
    segs=None,
    verts=None,
    building_parts=None,
):
    """Generate the visibility polygon for a camera at (center_lon, center_lat).

    Parameters
    ----------
    clip_region : shapely geometry (WGS84) | None
        The view is limited by distance, the buildings and this region. Callers pass the area the
        candidate cameras live in, buffered by `distance`, so a camera on the edge of that area
        still sees a full `distance` around it.
    clip_proj : clip_region in the metric CRS (modules.projection), to avoid re-projecting per call.
    clip_prepared : shapely.prepared version of clip_proj; lets calls skip the intersection when
        the view already lies inside the region (the usual case).
    segs  : np.ndarray (E, 4) | None
    verts : np.ndarray (V, 2) | None
        Pre-extracted geometry from _extract_geometry(building_union).
        Pass both when looping over many cameras sharing the same building_union
        to avoid re-extracting on every call.  If either is None, both are
        re-derived here (correct but slower for tight loops).
    n_rays, prepped_buildings : ignored, kept for API compatibility.
    """
    cx, cy = projection.to_metric().transform(center_lon, center_lat)

    # Snap center outside buildings
    if building_union is not None and not building_union.is_empty:
        if building_union.contains(Point(cx, cy)):
            step_m = 0.5
            for deg in range(-180, 181):
                rad = np.radians(deg)
                candidate = Point(cx + step_m * np.cos(rad), cy + step_m * np.sin(rad))
                if not building_union.contains(candidate):
                    cx, cy = candidate.x, candidate.y
                    break

    if segs is None or verts is None:
        segs, verts = _extract_geometry(building_union)

    angles = _vertex_angles(cx, cy, verts, distance)
    pts    = _cast_rays(cx, cy, angles, segs, distance)

    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)

    # Clip to the allowed region (grid area buffered by `distance`)
    if clip_region is not None:
        if clip_proj is None:
            region_shape = clip_region if isinstance(clip_region, (Polygon, MultiPolygon)) else shape(clip_region)
            clip_proj = project_polygon(region_shape)
        if clip_prepared is None or not clip_prepared.contains(poly):
            clipped = poly.intersection(clip_proj)
            if not clipped.is_empty:
                clipped = _polygonal_only(clipped)
                poly = clipped if not clipped.is_empty else poly

    # Subtract buildings
    if building_union is not None and not building_union.is_empty and not poly.is_empty:
        if building_parts is not None:
            # Only parts of the union that touch the view can change it. The parts are used whole
            # (never cut), so every edge is exactly the one in building_union.
            parts, tree = building_parts
            near = parts[tree.query(shapely.box(*poly.bounds))]
            poly = poly.difference(shapely.multipolygons(near) if len(near) else shapely.Polygon())
        else:
            poly = poly.difference(building_union)
        if poly.is_empty:
            return Point(center_lon, center_lat).buffer(0.00001)

        poly = _polygonal_only(poly)
        if poly.is_empty:
            return Point(center_lon, center_lat).buffer(0.00001)

    if poly.is_empty:
        return Point(center_lon, center_lat).buffer(0.00001)

    return projection.transform_geometry(poly, projection.from_metric())
