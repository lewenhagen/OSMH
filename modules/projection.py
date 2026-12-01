"""The metric projection used for distances, areas, buffers and the candidate grid.

Everything is stored and exchanged in WGS84 (lon/lat). Calculations run in a projected CRS whose
unit is the metre. Which one is a setting: `configure()` selects it, `choose_crs()` picks a sensible
one for a study area, and every module asks this module for the current transformers instead of
building its own. The default is EPSG:3006 (SWEREF99 TM, the Swedish national grid), the original
behaviour.

Worker processes start fresh and do not inherit the setting from the main process, so a process
pool must call `configure(...)` in each worker (`ProcessPoolExecutor(initializer=configure, ...)`).
"""

import numpy as np
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import Point

WGS84 = CRS.from_epsg(4326)
DEFAULT_CRS = "EPSG:3006"

# Study areas inside this box (lon_min, lat_min, lon_max, lat_max) use the Swedish national grid
_SWEDEN = (10.5, 55.0, 24.5, 69.5)

_crs = None
_to = None
_from = None


def configure(crs=DEFAULT_CRS):
    """Select the metric CRS. Accepts anything pyproj understands (EPSG code, WKT, CRS object)."""
    global _crs, _to, _from
    crs = CRS.from_user_input(crs)
    unit = crs.axis_info[0].unit_name.lower() if crs.axis_info else ""
    if crs.is_geographic or unit not in ("metre", "meter"):
        raise ValueError(
            f"the metric CRS must be projected and use metres, but {crs.name} uses '{unit or 'degrees'}'"
        )
    _crs = crs
    _to = Transformer.from_crs(WGS84, crs, always_xy=True)
    _from = Transformer.from_crs(crs, WGS84, always_xy=True)


def choose_crs(lon, lat):
    """A metric CRS for a study area centred on (lon, lat): the Swedish national grid for Sweden,
    otherwise the UTM zone of the centre (accurate to about 0.04% inside one zone)."""
    lon_min, lat_min, lon_max, lat_max = _SWEDEN
    if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
        return CRS.from_user_input(DEFAULT_CRS)
    zone = min(60, max(1, int((lon + 180) // 6) + 1))
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def metric_crs():
    return _crs


def to_metric():
    """Transformer WGS84 (lon, lat) -> metric (x, y)."""
    return _to


def from_metric():
    """Transformer metric (x, y) -> WGS84 (lon, lat)."""
    return _from


def project_point(point):
    x, y = _to.transform(point.x, point.y)
    return Point(x, y)


def transform_geometry(geometry, transformer):
    """Apply a pyproj transformer to every coordinate of a geometry in one vectorized call.

    Gives the same coordinates as shapely.ops.transform (the same pyproj calculation on the same
    numbers), but hands pyproj whole coordinate arrays instead of rebuilding the geometry in Python.
    """
    def apply(coords):
        x, y = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack((x, y))

    return shapely.transform(geometry, apply)


def project_polygon(polygon):
    return transform_geometry(polygon, _to)


def unproject_point(point):
    x, y = _from.transform(point.x, point.y)
    return Point(x, y)


configure()  # default: EPSG:3006
