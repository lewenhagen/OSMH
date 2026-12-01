"""Self-contained MapLibre GL JS map writer shared by all COPS HTML outputs.

No API key: the basemap is OpenStreetMap Germany raster tiles, drawn greyscale with MapLibre's
`raster-saturation` paint property. Attribution is shown through MapLibre's attribution control.

Callers build plain Python data (see `Camera`) and call `write_map`. The page holds all data as
embedded JSON; the rank slider filters features inside the map (no DOM tagging).
"""

import json
from dataclasses import dataclass, field

MAPLIBRE_VERSION = "5.24.0"
MAPLIBRE_JS = f"https://unpkg.com/maplibre-gl@{MAPLIBRE_VERSION}/dist/maplibre-gl.js"
MAPLIBRE_CSS = f"https://unpkg.com/maplibre-gl@{MAPLIBRE_VERSION}/dist/maplibre-gl.css"

TILE_URL = "https://tile.openstreetmap.de/{z}/{x}/{y}.png"
TILE_ATTRIBUTION = (
    '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> '
    'contributors, tiles by <a href="https://www.openstreetmap.de/" target="_blank">'
    "OpenStreetMap Germany</a>"
)


@dataclass
class Camera:
    rank: int
    lat: float
    lon: float
    popup_html: str
    color: str = "#3388ff"
    polygon: dict | None = None  # GeoJSON geometry (WGS84) of the coverage polygon
    group: str = ""  # layer-toggle group, e.g. "Hotspot 2"


@dataclass
class ExtraLayer:
    """An optional layer the user can toggle (crimes, grid points, bounding polygons)."""

    name: str
    kind: str  # "circle" or "line"
    features: list = field(default_factory=list)  # GeoJSON features
    color: str = "#d62728"
    visible: bool = False
    fill_opacity: float = 0.6  # circle layers only
    # Leaflet-style stacking: below 400 the layer is drawn under the coverage polygons (just above
    # the basemap), otherwise over them. Camera dots are always on top.
    z_index: int = 450


def score_color(value, vmin, vmax, low=(0, 0, 255), high=(255, 0, 0)):
    """Linear blue -> red colour for `value` in [vmin, vmax], as a hex string."""
    t = 0.5 if vmax == vmin else min(max((value - vmin) / (vmax - vmin), 0.0), 1.0)
    r, g, b = (round(lo + t * (hi - lo)) for lo, hi in zip(low, high))
    return f"#{r:02x}{g:02x}{b:02x}"


def _feature_collection(features):
    return {"type": "FeatureCollection", "features": features}


def write_map(
    path,
    cameras,
    title="COPS map",
    center=None,
    zoom=15,
    legend=None,
    slider=True,
    extra_layers=(),
):
    """Write the HTML map to `path`.

    legend: optional dict {"caption": str, "vmin": float, "vmax": float, "colors": [low, high]}.
    slider: show the "Cameras: n / N" slider (filters by rank).
    """
    cams = sorted(cameras, key=lambda c: c.rank)
    if center is None:
        center = [sum(c.lon for c in cams) / len(cams), sum(c.lat for c in cams) / len(cams)]

    polygons, points = [], []
    groups = {}
    for c in cams:
        props = {"rank": c.rank, "color": c.color, "group": c.group}
        if c.polygon:
            polygons.append({"type": "Feature", "properties": props, "geometry": c.polygon})
        points.append(
            {
                "type": "Feature",
                "properties": {**props, "popup": c.popup_html},
                "geometry": {"type": "Point", "coordinates": [c.lon, c.lat]},
            }
        )
        if c.group:
            groups[c.group] = True

    payload = {
        "title": title,
        "center": center,
        "zoom": zoom,
        "tiles": TILE_URL,
        "attribution": TILE_ATTRIBUTION,
        "polygons": _feature_collection(polygons),
        "points": _feature_collection(points),
        "groups": list(groups),
        "total": len(cams),
        "slider": slider,
        "legend": legend,
        "extra": [
            {
                "name": e.name,
                "kind": e.kind,
                "color": e.color,
                "visible": e.visible,
                "fillOpacity": e.fill_opacity,
                "zIndex": e.z_index,
                "data": _feature_collection(e.features),
            }
            for e in extra_layers
        ],
    }

    html = (
        _TEMPLATE.replace("__TITLE__", _escape(title))
        .replace("__CSS__", MAPLIBRE_CSS)
        .replace("__JS__", MAPLIBRE_JS)
        # "</" inside a script block would end it early
        .replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def _escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="__CSS__">
<script src="__JS__"></script>
<style>
  html, body, #map { margin: 0; height: 100%; font-family: Arial, sans-serif; }
  .panel { position: absolute; background: white; border-radius: 8px; padding: 8px 12px;
           box-shadow: 0 2px 8px rgba(0,0,0,.3); font-size: 13px; z-index: 5; }
  #slider-panel { bottom: 40px; left: 50%; transform: translateX(-50%); display: flex;
                  align-items: center; gap: 12px; min-width: 320px; }
  #slider-panel input { flex: 1; cursor: pointer; }
  #legend { bottom: 100px; left: 10px; }
  #legend .bar { height: 12px; width: 200px; margin: 4px 0; border-radius: 2px; }
  #legend .ticks { display: flex; justify-content: space-between; font-size: 11px; }
  #layers { top: 10px; right: 50px; }
  #layers label { display: block; cursor: pointer; }
  #measure-panel { top: 10px; left: 50px; }
  #measure-panel button { cursor: pointer; }
</style>
</head>
<body>
<div id="map"></div>
<script>
var D = __DATA__;

var map = new maplibregl.Map({
  container: "map",
  center: D.center,
  zoom: D.zoom,
  attributionControl: false,
  style: {
    version: 8,
    sources: {
      osm: { type: "raster", tiles: [D.tiles], tileSize: 256, maxzoom: 19,
             attribution: D.attribution }
    },
    layers: [{ id: "osm", type: "raster", source: "osm",
               paint: { "raster-saturation": -1, "raster-contrast": 0.05 } }]
  }
});
map.addControl(new maplibregl.AttributionControl({ compact: false }), "bottom-right");
map.addControl(new maplibregl.NavigationControl(), "top-right");
map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");

var maxRank = D.total;
var hiddenGroups = {};
var panelsTop = [];

function rankFilter() {
  var f = ["all", ["<=", ["get", "rank"], maxRank]];
  Object.keys(hiddenGroups).forEach(function (g) {
    if (hiddenGroups[g]) f.push(["!=", ["get", "group"], g]);
  });
  return f;
}

function applyFilters() {
  ["coverage-fill", "coverage-line", "cameras"].forEach(function (id) {
    map.setFilter(id, rankFilter());
  });
}

map.on("load", function () {
  map.addSource("polygons", { type: "geojson", data: D.polygons });
  map.addSource("cameras", { type: "geojson", data: D.points });

  map.addLayer({ id: "coverage-fill", type: "fill", source: "polygons",
                 paint: { "fill-color": ["get", "color"], "fill-opacity": 0.2 } });
  map.addLayer({ id: "coverage-line", type: "line", source: "polygons",
                 paint: { "line-color": ["get", "color"], "line-width": 1 } });

  map.addLayer({ id: "cameras", type: "circle", source: "cameras",
                 paint: { "circle-radius": 4, "circle-color": "#000000" } });

  // extra layers are slotted in by z_index: under the coverage polygons, or under the cameras
  D.extra.forEach(function (e, i) {
    map.addSource("extra" + i, { type: "geojson", data: e.data });
    var layer = { id: "extra" + i, source: "extra" + i,
                  layout: { visibility: e.visible ? "visible" : "none" } };
    if (e.kind === "circle") {
      layer.type = "circle";
      layer.paint = { "circle-color": e.color, "circle-opacity": e.fillOpacity,
                      "circle-stroke-opacity": 1,
                      "circle-radius": ["coalesce", ["get", "radius"], 3],
                      "circle-stroke-width": 1, "circle-stroke-color": e.color };
    } else {
      layer.type = "line";
      layer.paint = { "line-color": e.color, "line-width": 1 };
    }
    map.addLayer(layer, e.zIndex < 400 ? "coverage-fill" : "cameras");
  });

  // clicking a circle from an extra layer (e.g. crimes) shows how many are at that spot
  var countPopup = new maplibregl.Popup({ maxWidth: "200px" });
  D.extra.forEach(function (e, i) {
    if (e.kind !== "circle") return;
    map.on("click", "extra" + i, function (ev) {
      var f = ev.features[0];
      if (f.properties.count === undefined) return;
      countPopup.setLngLat(f.geometry.coordinates)
                .setHTML("<b>" + f.properties.count + "</b> at this location").addTo(map);
    });
    map.on("mouseenter", "extra" + i, function () { map.getCanvas().style.cursor = "pointer"; });
    map.on("mouseleave", "extra" + i, function () { map.getCanvas().style.cursor = ""; });
  });

  var popup = new maplibregl.Popup({ maxWidth: "260px" });
  map.on("click", "cameras", function (e) {
    popup.setLngLat(e.features[0].geometry.coordinates)
         .setHTML(e.features[0].properties.popup).addTo(map);
  });
  map.on("mouseenter", "cameras", function () { map.getCanvas().style.cursor = "pointer"; });
  map.on("mouseleave", "cameras", function () { map.getCanvas().style.cursor = ""; });

  // ---- rank slider ----
  if (D.slider && D.total > 0) {
    var p = document.createElement("div");
    p.id = "slider-panel"; p.className = "panel";
    p.innerHTML = '<b>Cameras:</b><input type="range" min="1" max="' + D.total +
                  '" value="' + D.total + '"><span id="slider-value" style="min-width:70px;' +
                  'text-align:right">' + D.total + " / " + D.total + "</span>";
    document.body.appendChild(p);
    p.querySelector("input").addEventListener("input", function () {
      maxRank = +this.value;
      document.getElementById("slider-value").textContent = maxRank + " / " + D.total;
      applyFilters();
    });
  }

  // ---- layer toggles ----
  if (D.groups.length > 1 || D.extra.length) {
    var lp = document.createElement("div");
    lp.id = "layers"; lp.className = "panel";
    if (D.groups.length > 1) {
      D.groups.forEach(function (g) {
        var l = document.createElement("label");
        l.innerHTML = '<input type="checkbox" checked> ' + g;
        l.firstChild.addEventListener("change", function () {
          hiddenGroups[g] = !this.checked; applyFilters();
        });
        lp.appendChild(l);
      });
    }
    D.extra.forEach(function (e, i) {
      var l = document.createElement("label");
      l.innerHTML = '<input type="checkbox"' + (e.visible ? " checked" : "") + "> " + e.name;
      l.firstChild.addEventListener("change", function () {
        map.setLayoutProperty("extra" + i, "visibility", this.checked ? "visible" : "none");
      });
      lp.appendChild(l);
    });
    document.body.appendChild(lp);
  }

  // ---- colour legend ----
  if (D.legend) {
    var lg = document.createElement("div");
    lg.id = "legend"; lg.className = "panel";
    lg.innerHTML = "<div>" + D.legend.caption + '</div><div class="bar" style="background:' +
      "linear-gradient(to right," + D.legend.colors[0] + "," + D.legend.colors[1] + ')"></div>' +
      '<div class="ticks"><span>' + D.legend.vmin + "</span><span>" + D.legend.vmax + "</span></div>";
    document.body.appendChild(lg);
  }

  // ---- distance measure (click points on the map) ----
  var mp = document.createElement("div");
  mp.id = "measure-panel"; mp.className = "panel";
  mp.innerHTML = '<button id="m-toggle">Measure</button> <button id="m-clear">Clear</button> ' +
                 '<span id="m-out"></span>';
  document.body.appendChild(mp);
  var measuring = false, mpts = [];
  map.addSource("measure", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  map.addLayer({ id: "measure-line", type: "line", source: "measure",
                 paint: { "line-color": "#000", "line-width": 2, "line-dasharray": [2, 1] } });
  map.addLayer({ id: "measure-pts", type: "circle", source: "measure",
                 filter: ["==", "$type", "Point"],
                 paint: { "circle-radius": 4, "circle-color": "#fff",
                          "circle-stroke-color": "#000", "circle-stroke-width": 2 } });
  function haversine(a, b) {
    var R = 6371008.8, r = Math.PI / 180;
    var dLat = (b[1] - a[1]) * r, dLon = (b[0] - a[0]) * r;
    var h = Math.sin(dLat / 2) ** 2 +
            Math.cos(a[1] * r) * Math.cos(b[1] * r) * Math.sin(dLon / 2) ** 2;
    return 2 * R * Math.asin(Math.sqrt(h));
  }
  function drawMeasure() {
    var feats = mpts.map(function (c) {
      return { type: "Feature", properties: {}, geometry: { type: "Point", coordinates: c } };
    });
    if (mpts.length > 1) {
      feats.push({ type: "Feature", properties: {},
                   geometry: { type: "LineString", coordinates: mpts } });
    }
    map.getSource("measure").setData({ type: "FeatureCollection", features: feats });
    var total = 0;
    for (var i = 1; i < mpts.length; i++) total += haversine(mpts[i - 1], mpts[i]);
    document.getElementById("m-out").textContent =
      mpts.length > 1 ? (total >= 1000 ? (total / 1000).toFixed(2) + " km" : total.toFixed(1) + " m") : "";
  }
  document.getElementById("m-toggle").onclick = function () {
    measuring = !measuring;
    this.style.fontWeight = measuring ? "bold" : "normal";
    map.getCanvas().style.cursor = measuring ? "crosshair" : "";
  };
  document.getElementById("m-clear").onclick = function () { mpts = []; drawMeasure(); };
  map.on("click", function (e) {
    if (!measuring) return;
    mpts.push([e.lngLat.lng, e.lngLat.lat]);
    drawMeasure();
  });
});
</script>
</body>
</html>
"""
