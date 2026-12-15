import os
import glob
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import streamlit as st
import tifffile as tiff

# ==========================================
# 1. PAGE CONFIGURATION & CUSTOM CSS
# ==========================================
st.set_page_config(
    page_title="Spatio-Temporal Urban Resilience Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { background-color: #0e1117; }
    .stApp { color: #fafafa; }
    div[data-testid="stSidebar"] { background-color: #161b22; }
    
    .metric-card {
        background-color: #1f2937;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #3b82f6;
        margin-bottom: 12px;
    }
    
    .index-box {
        background-color: #1f2937;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #374151;
        margin-bottom: 8px;
    }
    
    .index-box-active {
        background-color: #1e3a8a;
        padding: 12px;
        border-radius: 8px;
        border: 2px solid #60a5fa;
        margin-bottom: 8px;
    }

    /* ---------------------------------------------------- */
    /* DROPDOWN CURSOR STYLING RULES                         */
    /* ---------------------------------------------------- */
    
    /* 1. INPUT AREA: Keep I-beam text cursor so users can type */
    div[data-baseweb="select"] input {
        cursor: text !important;
    }
    div[data-baseweb="select"] [data-aria-hidden="true"] {
        cursor: text !important;
    }
    
    /* 2. DROPDOWN ARROW: Show hand pointer on hover */
    div[data-baseweb="select"] svg {
        cursor: pointer !important;
    }
    
    /* 3. MENU OPTIONS: Show hand pointer when hovering over items */
    ul[role="listbox"] li,
    div[role="option"] {
        cursor: pointer !important;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 2. SIDEBAR CONTROLS
# ==========================================
st.sidebar.title("Control Panel")
st.sidebar.markdown("---")

selected_year = st.sidebar.selectbox(
    "Select Horizon Year", options=[str(y) for y in range(2016, 2031)], index=0
)

months_map = {
    "January": "01",
    "February": "02",
    "March": "03",
    "April": "04",
    "May": "05",
    "June": "06",
    "July": "07",
    "August": "08",
    "September": "09",
    "October": "10",
    "November": "11",
    "December": "12",
}
selected_month_name = st.sidebar.selectbox(
    "Select Month", list(months_map.keys()), index=0
)
selected_month_code = months_map[selected_month_name]

index_options = {
    "NDVI (Vegetation Index)": "NDVI",
    "NDBI (Built-Up Index)": "NDBI",
    "NDWI (Water Index)": "NDWI",
    "BSI (Bare Soil Index)": "BSI",
    "True Color (Sentinel-2 RGB)": "RGB",
}
selected_index_label = st.sidebar.selectbox(
    "Select Index / View", list(index_options.keys()), index=0
)
selected_index_code = index_options[selected_index_label]

st.sidebar.markdown("---")
if int(selected_year) <= 2025:
  st.sidebar.info(
      f"**Data Source:** Sentinel-2 Historical Observation ({selected_year})"
  )
else:
  st.sidebar.success(
      f"**Data Source:** U-Net Predictive Forecast ({selected_year})"
  )

# ==========================================
# 3. MAIN DASHBOARD HEADER
# ==========================================
st.title("Spatio-Temporal Urban Resilience Dashboard")
st.subheader("Hyderabad Regional Growth & Ecological Monitoring")
st.markdown(
    f"Visualizing **{selected_index_label}** — {selected_month_name}"
    f" {selected_year}"
)

# ==========================================
# 4. FILE RESOLUTION ENGINE
# ==========================================
MAPS_DIR = os.path.join(".", "Forecast_Maps")
DATA_DIR = os.path.join(".", "Data")

LAT_MIN, LAT_MAX = 17.2000, 17.6500
LON_MIN, LON_MAX = 78.2000, 78.7000


# Locates 'True_color.tiff' inside dated subdirectories (e.g. Data/2016-01-10/)
def find_true_color_file(year, month_code):
  target_prefix = f"{year}-{month_code}"
  if os.path.exists(DATA_DIR):
    for folder in os.listdir(DATA_DIR):
      if folder.startswith(target_prefix):
        folder_path = os.path.join(DATA_DIR, folder)
        if os.path.isdir(folder_path):
          for f in os.listdir(folder_path):
            if "true_color" in f.lower() or "tci" in f.lower():
              return os.path.join(folder_path, f)
  return None


# Resolve image path dynamically based on active filter
if selected_index_code == "RGB":
  file_path = find_true_color_file(selected_year, selected_month_code)
else:
  expected_filename = (
      f"Forecast_{selected_year}_{selected_month_code}_{selected_index_code}.png"
  )
  file_path = os.path.join(MAPS_DIR, expected_filename)

data_file_path = os.path.join(
    MAPS_DIR, f"Data_{selected_year}_{selected_month_code}.npy"
)


# Reads exact raw float values from the saved .npy matrix
def get_exact_index_values(py, px_coord):
  if os.path.exists(data_file_path):
    raw_matrix = np.load(data_file_path)
    ch_vals = raw_matrix[py, px_coord]
    return {
        "NDVI": round(float(ch_vals[0]), 3),
        "NDBI": round(float(ch_vals[1]), 3),
        "NDWI": round(float(ch_vals[2]), 3),
        "BSI": round(float(ch_vals[3]), 3),
    }
  return {"NDVI": "N/A", "NDBI": "N/A", "NDWI": "N/A", "BSI": "N/A"}


# ==========================================
# 5. DASHBOARD RENDERING LOGIC
# ==========================================
if selected_index_code == "RGB" and int(selected_year) > 2025:
  st.warning(
      "**True Color (RGB) is an optical satellite observation"
      " (2016–2025).**\n\n"
      "The U-Net model forecasts ecological spectral dynamics (**NDVI, NDBI,"
      f" NDWI, BSI**) for **{selected_year}**. "
      "Please select a spectral index from the sidebar to view predictive"
      " forecast maps."
  )
elif file_path and os.path.exists(file_path):
  # Load image array (handles GeoTIFFs and standard PNGs)
  if file_path.endswith((".tiff", ".tif")):
    img_np = tiff.imread(file_path)
    if img_np.ndim == 3 and img_np.shape[0] in [3, 4]:
      img_np = np.transpose(img_np[:3], (1, 2, 0))
    elif img_np.ndim == 3 and img_np.shape[2] == 4:
      img_np = img_np[:, :, :3]

    if img_np.dtype != np.uint8:
      img_np = np.clip((img_np / np.max(img_np)) * 255, 0, 255).astype(
          np.uint8
      )
  else:
    img = Image.open(file_path)
    img_np = np.array(img)

  img_height, img_width = img_np.shape[:2]

  map_col, info_col = st.columns([0.68, 0.32])

  with map_col:
    fig = go.Figure()

    fig.add_trace(go.Image(z=img_np, hoverinfo="skip"))

    grid_x, grid_y = np.meshgrid(
        np.linspace(0, img_width - 1, 100, dtype=int),
        np.linspace(0, img_height - 1, 100, dtype=int),
    )

    fig.add_trace(
        go.Scatter(
            x=grid_x.flatten(),
            y=grid_y.flatten(),
            mode="markers",
            marker=dict(size=12, color="rgba(0,0,0,0)"),
            hovertemplate=(
                "<b>Pixel X:</b> %{x}<br><b>Pixel Y:</b> %{y}<extra></extra>"
            ),
            name="",
        )
    )

    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=680,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(showgrid=False, visible=False, range=[0, img_width]),
        yaxis=dict(showgrid=False, visible=False, range=[img_height, 0]),
        dragmode="pan",
        showlegend=False,
    )

    plot_config = {
        "scrollZoom": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": [
            "autoScale2d",
            "toggleSpikelines",
            "hoverClosestCartesian",
            "hoverCompareCartesian",
            "select2d",
            "lasso2d",
        ],
    }

    event_data = st.plotly_chart(
        fig,
        use_container_width=True,
        config=plot_config,
        on_select="rerun",
        selection_mode="points",
    )

  # Inspector Panel
  with info_col:
    st.markdown("### Location Inspector")

    selected_points = (
        event_data.get("selection", {}).get("points", []) if event_data else []
    )

    if selected_points:
      point = selected_points[0]
      pixel_x = int(point["x"])
      pixel_y = int(point["y"])

      calc_lat = LAT_MAX - (pixel_y / img_height) * (LAT_MAX - LAT_MIN)
      calc_lon = LON_MIN + (pixel_x / img_width) * (LON_MAX - LON_MIN)

      st.success("**Point Selected**")

      st.markdown(
          f"""
                <div class="metric-card">
                    <b>Latitude:</b> {calc_lat:.4f}° N<br>
                    <b>Longitude:</b> {calc_lon:.4f}° E<br>
                    <b>Pixel Grid (X, Y):</b> ({pixel_x}, {pixel_y})
                </div>
            """,
          unsafe_allow_html=True,
      )

      st.markdown("#### All Spectral Index Values")

      extracted_vals = get_exact_index_values(pixel_y, pixel_x)
      index_codes = ["NDVI", "NDBI", "NDWI", "BSI"]
      index_names_map = {
          "NDVI": "NDVI (Vegetation)",
          "NDBI": "NDBI (Built-Up)",
          "NDWI": "NDWI (Water)",
          "BSI": "BSI (Bare Soil)",
      }

      grid_c1, grid_c2 = st.columns(2)

      for i, code in enumerate(index_codes):
        col = grid_c1 if i % 2 == 0 else grid_c2
        val = extracted_vals[code]

        is_active = code == selected_index_code
        card_style = "index-box-active" if is_active else "index-box"
        active_badge = " (Active)" if is_active else ""

        with col:
          st.markdown(
              f"""
                        <div class="{card_style}">
                            <small style="color: #9ca3af;">{index_names_map[code]}{active_badge}</small><br>
                            <span style="font-size: 20px; font-weight: bold; color: #ffffff;">{val}</span>
                        </div>
                    """,
              unsafe_allow_html=True,
          )

    else:
      st.info(
          "**Click anywhere on the map** to inspect geographic coordinates"
          " and compare all spectral index values."
      )

else:
  st.error(
      f"**True Color File Not Found for {selected_month_name}"
      f" {selected_year}:**\n\n"
      "Please verify that `...True_color.tiff` exists inside"
      f" `./Data/{selected_year}-{selected_month_code}-XX/`."
  )

# ==========================================
# 6. CONTEXT CARDS FOOTER
# ==========================================
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
  st.markdown("**NDVI**")
  st.caption("Monitors vegetation health, forest density, and canopy cover.")

with col2:
  st.markdown("**NDBI**")
  st.caption(
      "Highlights urban footprint, concrete structures, and built-up land."
  )

with col3:
  st.markdown("**NDWI**")
  st.caption(
      "Delineates surface water bodies, lakes, and hydrological features."
  )

with col4:
  st.markdown("**BSI**")
  st.caption(
      "Identifies exposed soil, fallow agricultural land, and bare terrain."
  )