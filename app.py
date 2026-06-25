"""
Mangrove Monitoring Platform – Red Sea
Hexagon (historical ~1970s) vs Planet (2024-2025)
Layout: Site Overview (col left) + Detail Comparator (col right)
Sidebar: Site selector + Quality Audit
"""

import json
import os
import re
import folium
import pandas as pd
import streamlit as st
import streamlit.components.v1 as st_components
import leafmap.foliumap as leafmap
from datetime import datetime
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

OVERVIEW_MAP_HEIGHT = 700   # Site Overview (left column)
DETAIL_MAP_HEIGHT   = 850   # Site Detail comparator (right column)

# ── Platform detection ────────────────────────────────────────────────────────
# On Windows, leafmap's to_streamlit() → to_html() reads a temp file with the
# system's cp1252 encoding, crashing on any non-ASCII byte (e.g. bullets in
# legend HTML).  get_root().render() stays in-memory and avoids this.
# On Linux (Streamlit Cloud), to_streamlit() must be used instead: it sets up
# the localtileserver proxy URL so the remote browser can reach COG tiles that
# are served from the container's localhost.  get_root().render() embeds raw
# "http://localhost:PORT/..." tile URLs that the remote browser cannot reach.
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

        # Plain map (no basemap arg) so the default OSM tile doesn't compete.
        m_detail = leafmap.Map(center=[lat, lon], zoom=14)

        # Explicitly inject Google Satellite as a persistent TileLayer BEFORE
        # split_map() — this ensures it survives the SideBySideLayers plugin.
        m_detail.add_tile_layer(
            url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            name="Esri Satellite",
            attribution="Esri, Maxar, Earthstar Geographics",
        )

        m_detail.split_map(
            left_layer=hex_cog,
            right_layer=planet_cog,
            left_args={"layer_name": "Hexagon (60s/70s)"},
            right_args={
                "layer_name": "PlanetScope (2025)",
                "indexes": [6, 4, 2],
            },
            left_label="Hexagon (60s/70s)",
            right_label="PlanetScope (2025)",
            left_position="bottomleft",
            right_position="bottomright",
        )

        # layer_control=False: prevents LayerControl from treating all TileLayers
        # as mutually exclusive base layers, which would break the split slider.
        render_map(m_detail, height=DETAIL_MAP_HEIGHT, layer_control=False)

    else:
        avail_path = hex_cog if has_hex else planet_cog
        label      = "Hexagon (historical)" if has_hex else "Planet (current)"
        missing    = "Planet" if has_hex else "Hexagon"
        st.warning(
            f"Only **{label}** image available (missing: {missing}). "
            "Simple view active."
        )
        m_detail = leafmap.Map(center=[lat, lon], zoom=14)
        m_detail.add_tile_layer(
            url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            name="Esri Satellite",
            attribution="Esri, Maxar, Earthstar Geographics",
        )
        if not has_hex:
            m_detail.add_raster(avail_path, indexes=[6, 4, 2],
                                layer_name=label, zoom_to_layer=True)
        else:
            m_detail.add_raster(avail_path, layer_name=label, zoom_to_layer=True)
        render_map(m_detail, height=DETAIL_MAP_HEIGHT, layer_control=False)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "**Red Sea Mangrove Monitoring Platform** | "
    "Developed by **Mariana Elías-Lara** with Claude & Gemini ([HALO Lab] · KAUST)  \n"
    "Historical Hexagon KH-9 (USGS) & Modern PlanetScope AnalyticMS SR (8-band) Data Auditing Tool"
)
