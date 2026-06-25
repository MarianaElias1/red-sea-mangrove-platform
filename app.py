"""
Mangrove Monitoring Platform – Red Sea
Hexagon (historical ~1970s) vs Planet (2024-2025)
Layout: Site Overview (col left) + Detail Comparator (col right)
Sidebar: Site selector + Quality Audit
"""

import base64
import json
import os
import re
import numpy as np
import folium
import pandas as pd
import streamlit as st
import streamlit.components.v1 as st_components
import leafmap.foliumap as leafmap
from datetime import datetime
from io import BytesIO
from PIL import Image
from streamlit_folium import st_folium
from drive_utils import cloud_has_both, download_site_cogs, load_drive_ids

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Red Sea Mangroves | Hexagon vs Planet",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUTS_DIR    = os.path.dirname(os.path.abspath(__file__))
CSV_PATH       = os.path.join(OUTPUTS_DIR, "sitios_metadata.csv")
AUDIT_FILE     = os.path.join(OUTPUTS_DIR, "auditoria_calidad.txt")
DRIVE_IDS_FILE = os.path.join(OUTPUTS_DIR, "drive_ids.json")

_ESRI_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services"
    "/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)

OVERVIEW_MAP_HEIGHT = 700   # Site Overview (left column)
DETAIL_MAP_HEIGHT   = 850   # Site Detail comparator (right column)

# ── Platform detection ────────────────────────────────────────────────────────
# On Windows, leafmap's to_streamlit() → to_html() writes a temp file and reads
# it back with the system's cp1252 encoding, crashing on non-ASCII bytes (e.g.
# bullets in legend HTML).  get_root().render() stays in-memory and avoids this.
# On Linux (Streamlit Cloud), to_streamlit() is preferred for compatibility.
# COG imagery is now embedded as base64 PNG (ImageOverlay), so no localtileserver
# tile URLs appear in the HTML — this fix works on both platforms.
_IS_WINDOWS = os.name == "nt"

# ── Render helper ─────────────────────────────────────────────────────────────
def render_map(m, height=600, layer_control=True):
    if layer_control:
        m.add_layer_control()
    if _IS_WINDOWS:
        html = m.get_root().render()
        return st_components.html(html, height=height, scrolling=False)
    else:
        return m.to_streamlit(height=height)

# ── COG → embedded PNG ───────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=3600)
def _cog_to_png(tif_path: str, band_indexes, max_dim: int = 800):
    """
    Read COG at overview resolution → (base64_png_str, [[S,W],[N,E]]).

    Replaces the localtileserver approach for cloud deployment:
    - localtileserver serves tiles at http://localhost:PORT — unreachable from
      a remote browser on Streamlit Cloud.
    - This embeds the raster directly as a base64 PNG in the folium HTML,
      so no tile server or extra network port is needed.

    band_indexes: tuple e.g. (6, 4, 2) for Planet RGB, or None for grayscale.
    Must be a tuple (not list) so @st.cache_data can hash it.
    """
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.crs import CRS
    from rasterio.enums import Resampling

    with rasterio.open(tif_path) as src:
        wgs84    = CRS.from_epsg(4326)
        b        = transform_bounds(src.crs, wgs84, *src.bounds)
        ratio    = min(max_dim / src.width, max_dim / src.height)
        out_w    = max(int(src.width  * ratio), 1)
        out_h    = max(int(src.height * ratio), 1)
        nodata_v = src.nodata  # None if not set in the file

        if band_indexes:
            data = src.read(
                list(band_indexes),
                out_shape=(3, out_h, out_w),
                resampling=Resampling.average,
            )
        else:
            gray = src.read(1, out_shape=(out_h, out_w),
                            resampling=Resampling.average)
            data = np.stack([gray, gray, gray])

    # Alpha mask: NoData pixels → fully transparent (alpha=0)
    # Treat 0 as nodata when the file doesn't declare one (common for satellite imagery).
    if nodata_v is not None and not (isinstance(nodata_v, float) and np.isnan(nodata_v)):
        nodata_mask = np.all(data == nodata_v, axis=0)
    else:
        nodata_mask = np.all(data == 0, axis=0)

    # 2-98 percentile stretch on valid pixels only → uint8
    data = data.astype(np.float32)
    for i in range(3):
        v = data[i][~nodata_mask]
        lo, hi = (np.percentile(v, [2, 98]) if v.size else (0.0, 1.0))
        data[i] = np.clip(
            (data[i] - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255
        )

    rgb   = np.moveaxis(data.astype(np.uint8), 0, -1)       # (H, W, 3)
    alpha = np.where(nodata_mask, 0, 255).astype(np.uint8)   # (H, W) transparent where NoData
    rgba  = np.dstack([rgb, alpha])                           # (H, W, 4) RGBA

    buf = BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()

    return b64, [[b[1], b[0]], [b[3], b[2]]]  # base64 str, [[S,W],[N,E]]


def _build_split_html(lat, lon, zoom, hex_b64, hex_bounds, planet_b64, planet_bounds, height):
    """
    Standalone Leaflet HTML with a custom split slider.

    Why not split_map() or leaflet-side-by-side plugin:
    - split_map() uses localtileserver → serves tiles on http://localhost:PORT
      → unreachable from a remote browser on Streamlit Cloud.
    - leaflet-side-by-side calls layer.getContainer(), which is undefined on
      L.imageOverlay → clip is applied to null → silent no-op.

    This implementation clips Leaflet panes directly via CSS `clip` using a
    custom draggable slider div — no CDN plugin, no getContainer() call.
    Each image lives in its own named pane so clip is fully independent.
    """
    hb = json.dumps(hex_bounds)
    pb = json.dumps(planet_bounds)
    return f"""<!DOCTYPE html>
<html><head>
  <meta charset="utf-8"/>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <style>
    html,body{{margin:0;padding:0;height:100%;}}
    #wrap{{position:relative;height:{height}px;width:100%;overflow:hidden;}}
    #map {{height:100%;width:100%;}}
    #div-line{{
      position:absolute;top:0;bottom:0;left:50%;
      width:3px;margin-left:-1px;
      background:rgba(255,255,255,0.92);
      box-shadow:0 0 6px rgba(0,0,0,0.55);
      cursor:ew-resize;z-index:1000;
    }}
    #div-knob{{
      position:absolute;top:50%;left:50%;
      transform:translate(-50%,-50%);
      width:38px;height:38px;border-radius:50%;
      background:#fff;box-shadow:0 0 7px rgba(0,0,0,0.4);
      display:flex;align-items:center;justify-content:center;
      font-size:17px;color:#444;user-select:none;
    }}
    .lbl{{
      position:absolute;bottom:18px;z-index:900;
      background:rgba(0,0,0,0.65);color:#fff;
      padding:4px 11px;border-radius:4px;font-size:12px;
      pointer-events:none;font-family:sans-serif;
    }}
    #lbl-l{{left:14px;}}
    #lbl-r{{right:14px;}}
  </style>
</head><body>
  <div id="wrap">
    <div id="map"></div>
    <div id="div-line"><div id="div-knob">&#8942;</div></div>
    <div class="lbl" id="lbl-l">Hexagon (60s&#8211;70s)</div>
    <div class="lbl" id="lbl-r">PlanetScope (2025)</div>
  </div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    var map = L.map('map', {{zoomControl:true}}).setView([{lat},{lon}],{zoom});

    L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
      {{attribution:'Tiles &copy; Esri &mdash; Esri, Maxar, Earthstar Geographics'}}
    ).addTo(map);

    // Each image in its own named pane → CSS clip is fully independent
    map.createPane('hexPane');    map.getPane('hexPane').style.zIndex    = 450;
    map.createPane('planetPane'); map.getPane('planetPane').style.zIndex  = 450;

    var hexLayer = L.imageOverlay(
      'data:image/png;base64,{hex_b64}', {hb}, {{pane:'hexPane', opacity:1.0}}
    ).addTo(map);
    var planetLayer = L.imageOverlay(
      'data:image/png;base64,{planet_b64}', {pb}, {{pane:'planetPane', opacity:1.0}}
    ).addTo(map);

    // Zoom to the Planet image (precisely cropped to mangrove site)
    map.fitBounds(planetLayer.getBounds(), {{padding:[30,30]}});

    // ── Custom draggable split slider ────────────────────────────────────────
    // applyClip must use containerPointToLayerPoint so the CSS clip rect is
    // expressed in LAYER space (which accounts for Leaflet's internal CSS
    // transform on the MapPane). Without this conversion the clip boundary
    // appears offset from the slider handle whenever the map has been panned.
    var divLine  = document.getElementById('div-line');
    var wrap     = document.getElementById('wrap');
    var split    = 50;
    var dragging = false;

    function applyClip(pct) {{
      split = Math.max(0, Math.min(100, pct));
      // Convert container corners to layer (transformed) coordinates
      var nw    = map.containerPointToLayerPoint([0, 0]);
      var se    = map.containerPointToLayerPoint(map.getSize());
      var clipX = nw.x + (split / 100) * (se.x - nw.x);
      map.getPane('hexPane').style.clip =
        'rect(' + nw.y + 'px,' + clipX + 'px,' + se.y + 'px,' + nw.x + 'px)';
      map.getPane('planetPane').style.clip =
        'rect(' + nw.y + 'px,' + se.x + 'px,' + se.y + 'px,' + clipX + 'px)';
      divLine.style.left = split + '%';
    }}

    applyClip(50);
    // Recalculate on every pan/zoom/resize so clip stays in sync with the map
    map.on('move zoom resize', function() {{ applyClip(split); }});

    divLine.addEventListener('mousedown',  function(e) {{ e.preventDefault(); dragging = true; }});
    document.addEventListener('mouseup',   function()  {{ dragging = false; }});
    document.addEventListener('mousemove', function(e) {{
      if (!dragging) return;
      var r = wrap.getBoundingClientRect();
      applyClip((e.clientX - r.left) / r.width * 100);
    }});

    divLine.addEventListener('touchstart',  function(e) {{ e.preventDefault(); dragging = true; }});
    document.addEventListener('touchend',   function()  {{ dragging = false; }});
    document.addEventListener('touchmove',  function(e) {{
      if (!dragging) return;
      var r = wrap.getBoundingClientRect();
      applyClip((e.touches[0].clientX - r.left) / r.width * 100);
    }});
  </script>
</body></html>"""


# ── Load and filter metadata ──────────────────────────────────────────────────
@st.cache_data
def load_metadata():
    df = pd.read_csv(CSV_PATH)
    df["has_hexagon"] = df["hexagon_cog"].apply(
        lambda p: bool(p and str(p).strip() and os.path.exists(str(p).strip()))
    )
    df["has_planet"] = df["planet_cog"].apply(
        lambda p: bool(p and str(p).strip() and os.path.exists(str(p).strip()))
    )
    complete = df[df["has_hexagon"] & df["has_planet"]].reset_index(drop=True)

    # Cloud mode: no local COG files found → filter by drive_ids.json instead
    if len(complete) == 0 and os.path.exists(DRIVE_IDS_FILE):
        drive_ids   = load_drive_ids()
        cloud_sites = {k for k, v in drive_ids.items()
                       if v.get("hexagon") and v.get("planet")}
        complete = df[df["site_name"].isin(cloud_sites)].copy()
        complete["has_hexagon"] = True
        complete["has_planet"]  = True
        complete = complete.reset_index(drop=True)

    return complete

df         = load_metadata()
site_names = df["site_name"].tolist()

# ── Display-name mapping ──────────────────────────────────────────────────────
# Strip leading "NN_" prefix, replace underscores with spaces, sort A→Z.
# original_to_display / display_to_original maintain bidirectional lookup so
# the selectbox can show clean names while all data queries use the original key.
def _clean_name(raw):
    return re.sub(r'^\d+_', '', raw).replace("_", " ")

original_to_display = {s: _clean_name(s) for s in site_names}
display_to_original = {v: k for k, v in original_to_display.items()}
display_names       = sorted(display_to_original.keys())

# ── Session state ─────────────────────────────────────────────────────────────
# "site_select" is the widget key (managed by Streamlit's selectbox).
# "pending_site" is the staging variable set by the map-click handler.
# Streamlit rule: st.session_state[widget_key] can only be written
# BEFORE the widget is instantiated in a given run — never after.
# We apply pending_site here, at the top of the script, before the sidebar
# selectbox is rendered, so no StreamlitAPIException is ever raised.

if "site_select" not in st.session_state:
    st.session_state.site_select = display_names[0]
if "pending_site" not in st.session_state:
    st.session_state.pending_site = None
if "last_map_click" not in st.session_state:
    st.session_state.last_map_click = None

# Apply pending map-click navigation before the widget is instantiated
if st.session_state.pending_site is not None:
    st.session_state.site_select = st.session_state.pending_site
    st.session_state.pending_site = None

# Guard: make sure site_select is a valid display name after filter
if st.session_state.site_select not in display_names:
    st.session_state.site_select = display_names[0]

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.title("🌿 Red Sea Mangroves")
st.sidebar.caption("Mangrove Monitoring Platform – KAUST")
st.sidebar.markdown("---")

# key="site_select" lets Streamlit auto-sync the widget value into
# st.session_state.site_select on each user interaction.
# We NEVER set st.session_state.site_select after this point in the run.
selected_site = st.sidebar.selectbox(
    "Select a site:",
    display_names,          # sorted, clean names shown to the user
    key="site_select",
)

original_name = display_to_original[selected_site]
row           = df[df["site_name"] == original_name].iloc[0]
lat        = float(row["lat"])        if pd.notna(row["lat"])        else 22.0
lon        = float(row["lon"])        if pd.notna(row["lon"])        else 38.0
hex_cog    = str(row["hexagon_cog"]).strip() if pd.notna(row["hexagon_cog"]) else ""
planet_cog = str(row["planet_cog"]).strip()  if pd.notna(row["planet_cog"])  else ""
has_hex    = bool(row["has_hexagon"])
has_planet = bool(row["has_planet"])

# Cloud mode: COG paths from CSV are Windows-local and don't exist on the server.
# Download the selected site's files from Google Drive on first access.
IS_CLOUD = has_hex and not os.path.exists(hex_cog)
if IS_CLOUD:
    with st.spinner(f"Downloading imagery for **{selected_site}** from Google Drive…"):
        hex_cog, planet_cog = download_site_cogs(original_name)
    has_hex    = bool(hex_cog)
    has_planet = bool(planet_cog)

st.sidebar.markdown(f"**Coordinates:** {lat:.4f} N,  {lon:.4f} E")
st.sidebar.markdown(f"- Hexagon:  {'Available' if has_hex    else 'Missing'}")
st.sidebar.markdown(f"- Planet:   {'Available' if has_planet else 'Missing'}")
st.sidebar.caption(f"Showing {len(df)} complete sites (both images available)")

# ── Quality Audit form ────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("Quality Control")

with st.sidebar.form(key="audit_form", clear_on_submit=True):
    decision = st.radio(
        "Decision for this site:",
        options=["Include", "Discard", "Pending Review"],
        index=2,
    )
    comments = st.text_area(
        "Comments:",
        placeholder="Image quality, overlap, clouds, artifacts, etc.",
        height=100,
    )
    submitted = st.form_submit_button("Save Audit", use_container_width=True)

if submitted:
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"[{ts}] SITE: {original_name} | "
        f"DECISION: {decision} | "
        f"COMMENTS: {comments.strip()}\n"
    )
    with open(AUDIT_FILE, "a", encoding="utf-8") as f:
        f.write(entry)
    st.sidebar.success("Audit entry saved to auditoria_calidad.txt")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA — two columns [0.8 overview | 1.6 detail]
# ══════════════════════════════════════════════════════════════════════════════
col1, col2 = st.columns([1, 2.2])

# ─────────────────────────────────────────────────────────────────────────────
# LEFT COLUMN — Overview / Locator map (bidirectional via st_folium)
# ─────────────────────────────────────────────────────────────────────────────
with col1:
    st.subheader("Site Overview")
    st.caption("Click a marker to load its imagery in the comparator.")

    m_global = leafmap.Map(center=[22.5, 38.8], zoom=5, google_map="SATELLITE")

    for _, site_row in df.iterrows():
        slat = site_row["lat"]
        slon = site_row["lon"]
        if pd.isna(slat) or pd.isna(slon):
            continue

        is_sel     = site_row["site_name"] == original_name
        site_label = site_row["site_name"].replace("_", " ")

        if is_sel:
            folium.CircleMarker(
                location=[slat, slon],
                radius=11,
                color="#FF6B00",
                weight=2,
                fill=True,
                fill_color="#FF6B00",
                fill_opacity=0.92,
                tooltip=site_row["site_name"],   # exact name → click matching
                popup=folium.Popup(
                    f"<b>{site_label}</b><br>Lat: {slat:.4f} | Lon: {slon:.4f}",
                    max_width=220,
                ),
            ).add_to(m_global)
        else:
            folium.CircleMarker(
                location=[slat, slon],
                radius=7,
                color="#00BCD4",
                weight=1,
                fill=True,
                fill_color="#00BCD4",
                fill_opacity=0.78,
                tooltip=site_row["site_name"],
                popup=folium.Popup(site_label, max_width=200),
            ).add_to(m_global)

    # HTML entities instead of Unicode bullets → avoids any encoding edge-cases
    m_global.get_root().html.add_child(folium.Element("""
    <div style="position:fixed;bottom:16px;left:16px;z-index:1000;
                background:rgba(255,255,255,0.90);border-radius:8px;
                padding:8px 14px;font-size:12px;line-height:1.8;
                box-shadow:0 2px 8px rgba(0,0,0,0.22);">
      <b>Legend</b><br>
      <span style="color:#FF6B00;font-size:15px;">&#9679;</span> Selected site<br>
      <span style="color:#00BCD4;font-size:15px;">&#9679;</span> Available site
    </div>
    """))

    # st_folium provides bidirectional communication (click events → Python)
    map_output = st_folium(
        m_global,
        height=OVERVIEW_MAP_HEIGHT,
        use_container_width=True,
        key="global_map",
        returned_objects=["last_object_clicked_tooltip"],
    )

    # ── Map click → update sidebar selection ──
    # Rules:
    #  1. clicked must be a valid site name
    #  2. must differ from current selection (avoid no-op rerun)
    #  3. must differ from last processed click (avoid stale-click loops)
    # Markers emit original site_name as tooltip; convert to display name for sync.
    clicked_orig = (map_output or {}).get("last_object_clicked_tooltip")
    if clicked_orig and clicked_orig in original_to_display:
        clicked_display = original_to_display[clicked_orig]
        if (
            clicked_display != selected_site
            and clicked_display != st.session_state.last_map_click
        ):
            st.session_state.last_map_click = clicked_display
            st.session_state.pending_site = clicked_display
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT COLUMN — Detail comparator: satellite basemap + split_map slider
# ─────────────────────────────────────────────────────────────────────────────
with col2:
    st.subheader(f"Site Detail: {selected_site}")
    st.caption(
        f"Lat: {lat:.6f} | Lon: {lon:.6f} | "
        f"Hexagon: {'OK' if has_hex else 'Missing'} | "
        f"Planet: {'OK' if has_planet else 'Missing'}"
    )

    if has_hex and has_planet:
        st.info(
            "Drag the center bar to compare "
            "Hexagon (left, 60s/70s) with PlanetScope (right, 2025)."
        )

        with st.spinner("Rendering imagery for comparison…"):
            hex_b64,    hex_bounds    = _cog_to_png(hex_cog,    None)
            planet_b64, planet_bounds = _cog_to_png(planet_cog, (6, 4, 2))

        st_components.html(
            _build_split_html(
                lat, lon, 14,
                hex_b64, hex_bounds,
                planet_b64, planet_bounds,
                DETAIL_MAP_HEIGHT,
            ),
            height=DETAIL_MAP_HEIGHT,
            scrolling=False,
        )

    else:
        avail_path = hex_cog if has_hex else planet_cog
        label      = "Hexagon (historical)" if has_hex else "Planet (current)"
        missing    = "Planet" if has_hex else "Hexagon"
        band_tuple = None if has_hex else (6, 4, 2)
        st.warning(
            f"Only **{label}** image available (missing: {missing}). "
            "Simple view active."
        )
        m_detail = leafmap.Map(center=[lat, lon], zoom=14)
        m_detail.add_tile_layer(
            url=_ESRI_URL,
            name="Esri Satellite",
            attribution="Esri, Maxar, Earthstar Geographics",
        )
        with st.spinner("Rendering imagery…"):
            b64, bounds = _cog_to_png(avail_path, band_tuple)
        folium.raster_layers.ImageOverlay(
            image=f"data:image/png;base64,{b64}",
            bounds=bounds,
            name=label,
            opacity=1.0,
        ).add_to(m_detail)
        render_map(m_detail, height=DETAIL_MAP_HEIGHT, layer_control=False)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "**Red Sea Mangrove Monitoring Platform** | "
    "Developed by **Mariana Elías-Lara** with Claude & Gemini ([HALO Lab] · KAUST)  \n"
    "Historical Hexagon KH-9 (USGS) & Modern PlanetScope AnalyticMS SR (8-band) Data Auditing Tool"
)
