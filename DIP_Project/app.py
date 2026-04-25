import io
from typing import Optional

import cv2
import numpy as np
import streamlit as st

from modules.noise import add_gaussian_noise, add_salt_pepper_noise, add_speckle_noise
from modules.filters import (
    apply_gaussian_blur,
    apply_median_filter,
    apply_bilateral_filter,
    apply_non_local_means_denoising,
)
from modules.enhancement import (
    apply_hist_equalization,
    apply_clahe,
    apply_contrast_stretching,
    apply_sharpening,
)
from modules.metrics import calculate_mse, calculate_psnr
from modules.visualization import (
    plot_histograms_side_by_side,
    create_comparison_grid,
)


def set_page_config() -> None:
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="DIP: Enhancement & Noise Removal",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def inject_ui_styles() -> None:
    """
    Inject lightweight CSS for a more professional UI.

    Notes
    -----
    Streamlit doesn't support full theming from code, but small CSS tweaks
    can improve spacing and readability without affecting functionality.
    """
    st.markdown(
        """
<style>
  /* App background */
  [data-testid="stAppViewContainer"]{
    background:
      radial-gradient(1200px 600px at 10% 0%, rgba(99, 102, 241, 0.18), transparent 55%),
      radial-gradient(900px 500px at 90% 10%, rgba(16, 185, 129, 0.14), transparent 60%),
      radial-gradient(700px 500px at 40% 110%, rgba(244, 63, 94, 0.10), transparent 60%);
  }

  :root{
    --dip-accent: #6D5EF3;
    --dip-accent-2: #10B981;
    --dip-card: rgba(255,255,255,0.72);
    --dip-border: rgba(49, 51, 63, 0.10);
    --dip-text: rgba(49, 51, 63, 0.92);
    --dip-muted: rgba(49, 51, 63, 0.72);
  }

  /* Slightly tighter top padding */
  .block-container { padding-top: 1.0rem; }

  /* Cleaner metric cards */
  [data-testid="stMetric"] {
    background: var(--dip-card);
    border: 1px solid var(--dip-border);
    padding: 12px 14px;
    border-radius: 12px;
    backdrop-filter: blur(10px);
  }

  /* Sidebar spacing */
  section[data-testid="stSidebar"] .block-container { padding-top: 1.0rem; }
  section[data-testid="stSidebar"]{
    background: rgba(255,255,255,0.55);
    border-right: 1px solid rgba(49, 51, 63, 0.08);
    backdrop-filter: blur(10px);
  }

  /* Primary button style */
  div.stButton > button[kind="primary"]{
    background: linear-gradient(90deg, var(--dip-accent), #8B5CF6);
    border: 0px;
    box-shadow: 0 10px 24px rgba(109, 94, 243, 0.25);
  }
  div.stButton > button[kind="primary"]:hover{
    filter: brightness(1.02);
  }

  /* Custom cards */
  .dip-card{
    background: var(--dip-card);
    border: 1px solid var(--dip-border);
    border-radius: 16px;
    padding: 14px 16px;
    backdrop-filter: blur(10px);
  }
  .dip-hero-title{
    font-size: 24px;
    font-weight: 800;
    letter-spacing: 0.2px;
    color: var(--dip-text);
    margin: 0 0 6px 0;
  }
  .dip-hero-sub{
    font-size: 14px;
    color: var(--dip-muted);
    line-height: 1.45;
    margin: 0;
  }
  .dip-chips{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
  }
  .dip-chip{
    font-size: 12px;
    padding: 6px 10px;
    border-radius: 999px;
    border: 1px solid rgba(49, 51, 63, 0.10);
    background: rgba(255,255,255,0.70);
    color: rgba(49, 51, 63, 0.86);
  }
  .dip-chip b{ color: rgba(49, 51, 63, 0.92); }

  /* Hide Streamlit footer/menu for a 'tool-like' look */
  footer { visibility: hidden; }
  #MainMenu { visibility: hidden; }
</style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Render the top page header with a compact overview."""
    st.markdown(
        """
<div class="dip-card" style="
  border-radius: 18px;
  background:
    linear-gradient(135deg, rgba(255,255,255,0.74), rgba(255,255,255,0.55)),
    radial-gradient(900px 280px at 10% 0%, rgba(109,94,243,0.28), transparent 55%),
    radial-gradient(900px 280px at 90% 20%, rgba(16,185,129,0.20), transparent 55%);
">
  <div style="display:flex; align-items:flex-start; justify-content:space-between; gap: 14px;">
    <div>
      <div class="dip-hero-title">Digital Image Processing Dashboard</div>
      <p class="dip-hero-sub">
        A compact mini-tool for your DIP submission: <b>simulate noise</b> → <b>denoise</b> → <b>enhance</b> → <b>compare</b> using histograms and metrics (MSE/PSNR).
      </p>
      <div class="dip-chips">
        <span class="dip-chip"><b>Noise</b>: Gaussian · S&P · Speckle</span>
        <span class="dip-chip"><b>Filters</b>: Gaussian · Median · Bilateral · NLM</span>
        <span class="dip-chip"><b>Enhance</b>: HE · CLAHE · Stretch · Sharpen</span>
        <span class="dip-chip"><b>Analysis</b>: Histogram · MSE · PSNR</span>
      </div>
    </div>
    <div style="
      min-width: 220px;
      padding: 10px 12px;
      border-radius: 14px;
      border: 1px solid rgba(49,51,63,0.10);
      background: rgba(255,255,255,0.55);
      backdrop-filter: blur(10px);
    ">
      <div style="font-size: 12px; color: rgba(49,51,63,0.75); margin-bottom: 4px;">Quick start</div>
      <div style="font-size: 13px; color: rgba(49,51,63,0.92); line-height: 1.35;">
        1) Upload image<br/>
        2) Add noise (optional)<br/>
        3) Choose filter + enhance<br/>
        4) Run processing
      </div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Show a nicer empty-state prompt before image upload."""
    st.markdown(
        """
<div class="dip-card" style="margin-top: 14px;">
  <div style="font-size: 16px; font-weight: 700; color: rgba(49,51,63,0.92); margin-bottom: 6px;">
    Upload an image to begin
  </div>
  <div style="font-size: 13px; color: rgba(49,51,63,0.75); line-height: 1.5;">
    Use the sidebar to upload a JPG/PNG. Then experiment with noise + filters and export the comparison snapshot for your report.
  </div>
  <div class="dip-chips" style="margin-top: 10px;">
    <span class="dip-chip">Best for demo: portraits, landscapes, low-light photos</span>
    <span class="dip-chip">Try: Salt & Pepper + Median filter</span>
    <span class="dip-chip">Try: Gaussian noise + Gaussian blur / NLM</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def cv2_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """
    Convert an OpenCV BGR image to RGB format for correct display.

    Parameters
    ----------
    image_bgr : np.ndarray
        Input image in BGR color space.

    Returns
    -------
    np.ndarray
        Image in RGB color space.
    """
    if len(image_bgr.shape) == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def load_image_bytes_to_cv2(file_bytes: bytes) -> np.ndarray:
    """
    Convert uploaded file bytes to an OpenCV (BGR) image.

    Parameters
    ----------
    file_bytes : bytes
        Raw bytes from uploaded file.

    Returns
    -------
    np.ndarray
        Decoded image in BGR format.
    """
    file_array = np.frombuffer(file_bytes, np.uint8)
    image_bgr = cv2.imdecode(file_array, cv2.IMREAD_COLOR)
    return image_bgr


def auto_resize(image: np.ndarray, max_width: int = 800, max_height: int = 600) -> np.ndarray:
    """
    Resize image while preserving aspect ratio, keeping it within max dimensions.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    max_width : int
        Maximum allowed width.
    max_height : int
        Maximum allowed height.

    Returns
    -------
    np.ndarray
        Resized image.
    """
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    new_width = int(width * scale)
    new_height = int(height * scale)
    if scale < 1.0:
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return resized
    return image


def get_image_metadata(image: np.ndarray, filename: str) -> dict:
    """
    Collect basic image metadata.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    filename : str
        Original file name.

    Returns
    -------
    dict
        Metadata including resolution, channels, and approximate size.
    """
    height, width = image.shape[:2]
    channels = 1 if len(image.shape) == 2 else image.shape[2]
    size_kb = image.nbytes / 1024
    return {
        "File name": filename,
        "Resolution": f"{width} x {height}",
        "Channels": channels,
        "Approx. size": f"{size_kb:.1f} KB",
        "Data type": str(image.dtype),
    }


def add_noise_pipeline(
    image: np.ndarray,
    noise_type: str,
    gaussian_mean: float,
    gaussian_std: float,
    sp_amount: float,
    sp_salt_vs_pepper: float,
    speckle_var: float,
) -> np.ndarray:
    """
    Apply selected noise type to an image.

    Parameters
    ----------
    image : np.ndarray
        Clean input image.
    noise_type : str
        Noise type name.
    gaussian_mean : float
        Mean for Gaussian noise.
    gaussian_std : float
        Standard deviation for Gaussian noise.
    sp_amount : float
        Amount of salt & pepper noise.
    sp_salt_vs_pepper : float
        Ratio of salt to pepper.
    speckle_var : float
        Variance factor for speckle noise.

    Returns
    -------
    np.ndarray
        Noisy image.
    """
    if noise_type == "Gaussian":
        noisy = add_gaussian_noise(image, mean=gaussian_mean, std=gaussian_std)
    elif noise_type == "Salt & Pepper":
        noisy = add_salt_pepper_noise(image, amount=sp_amount, salt_vs_pepper=sp_salt_vs_pepper)
    elif noise_type == "Speckle":
        noisy = add_speckle_noise(image, var=speckle_var)
    else:
        noisy = image.copy()
    return noisy


def denoise_pipeline(
    noisy_image: np.ndarray,
    filter_name: str,
    gaussian_ksize: int,
    gaussian_sigma: float,
    median_ksize: int,
    bilateral_d: int,
    bilateral_sigma_color: float,
    bilateral_sigma_space: float,
    nlm_h: float,
    nlm_template_window: int,
    nlm_search_window: int,
) -> np.ndarray:
    """
    Apply selected denoising filter to a noisy image.

    Parameters
    ----------
    noisy_image : np.ndarray
        Noisy input image.
    filter_name : str
        Name of the selected filter.
    gaussian_ksize : int
        Kernel size for Gaussian blur.
    gaussian_sigma : float
        Sigma for Gaussian blur.
    median_ksize : int
        Kernel size for median filter.
    bilateral_d : int
        Diameter for bilateral filter.
    bilateral_sigma_color : float
        Color sigma for bilateral filter.
    bilateral_sigma_space : float
        Space sigma for bilateral filter.
    nlm_h : float
        Filtering strength for Non-local Means.
    nlm_template_window : int
        Template window size for NLM.
    nlm_search_window : int
        Search window size for NLM.

    Returns
    -------
    np.ndarray
        Denoised image.
    """
    if filter_name == "Gaussian Blur":
        return apply_gaussian_blur(noisy_image, ksize=gaussian_ksize, sigma=gaussian_sigma)
    if filter_name == "Median Filter":
        return apply_median_filter(noisy_image, ksize=median_ksize)
    if filter_name == "Bilateral Filter":
        return apply_bilateral_filter(
            noisy_image,
            d=bilateral_d,
            sigma_color=bilateral_sigma_color,
            sigma_space=bilateral_sigma_space,
        )
    if filter_name == "Non-local Means (NLM)":
        return apply_non_local_means_denoising(
            noisy_image,
            h=nlm_h,
            template_window_size=nlm_template_window,
            search_window_size=nlm_search_window,
        )
    return noisy_image.copy()


def enhancement_pipeline(
    image: np.ndarray,
    enhancement_name: str,
    clahe_clip_limit: float,
    clahe_tile_grid_size: int,
    contrast_low_perc: float,
    contrast_high_perc: float,
    sharpening_amount: float,
) -> np.ndarray:
    """
    Apply selected enhancement operation to an image.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    enhancement_name : str
        Enhancement method name.
    clahe_clip_limit : float
        Clip limit for CLAHE.
    clahe_tile_grid_size : int
        Tile grid size for CLAHE.
    contrast_low_perc : float
        Low percentile for contrast stretching.
    contrast_high_perc : float
        High percentile for contrast stretching.
    sharpening_amount : float
        Sharpening strength.

    Returns
    -------
    np.ndarray
        Enhanced image.
    """
    if enhancement_name == "Histogram Equalization":
        return apply_hist_equalization(image)
    if enhancement_name == "CLAHE":
        return apply_clahe(image, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    if enhancement_name == "Contrast Stretching":
        return apply_contrast_stretching(
            image, low_perc=contrast_low_perc, high_perc=contrast_high_perc
        )
    if enhancement_name == "Sharpening":
        return apply_sharpening(image, amount=sharpening_amount)
    return image.copy()


def convert_to_download_bytes(image_rgb: np.ndarray, file_ext: str = ".png") -> bytes:
    """
    Encode an RGB image to PNG/JPEG bytes for download.

    Parameters
    ----------
    image_rgb : np.ndarray
        Image in RGB format.
    file_ext : str
        Output file extension ('.png' or '.jpg').

    Returns
    -------
    bytes
        Encoded image bytes.
    """
    if file_ext.lower() in {".jpg", ".jpeg"}:
        encode_flag = ".jpg"
    else:
        encode_flag = ".png"

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(encode_flag, image_bgr)
    if not success:
        raise RuntimeError("Failed to encode image for download.")
    return encoded.tobytes()


def main() -> None:
    """Main entry point for the Streamlit app."""
    set_page_config()
    inject_ui_styles()
    render_hero()

    if "results" not in st.session_state:
        st.session_state["results"] = {}

    # Sidebar: input and controls
    st.sidebar.header("Controls")
    st.sidebar.caption("Tip: Start with Noise → Filter → Enhancement, then click **Run Processing**.")

    st.sidebar.subheader("1) Image Input")
    uploaded_file = st.sidebar.file_uploader(
        "Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"]
    )

    st.sidebar.subheader("2) Noise Simulation")
    noise_type = st.sidebar.selectbox(
        "Select Noise Type",
        ["None", "Gaussian", "Salt & Pepper", "Speckle"],
    )

    with st.sidebar.expander("Gaussian Noise Parameters", expanded=noise_type == "Gaussian"):
        gaussian_mean = st.slider("Mean (μ)", -50.0, 50.0, 0.0, step=1.0, key="gaussian_mean")
        gaussian_std = st.slider(
            "Standard Deviation (σ)", 1.0, 50.0, 25.0, step=1.0, key="gaussian_std"
        )

    with st.sidebar.expander("Salt & Pepper Parameters", expanded=noise_type == "Salt & Pepper"):
        sp_amount = st.slider("Noise Amount", 0.0, 0.1, 0.02, step=0.005, key="sp_amount")
        sp_salt_vs_pepper = st.slider(
            "Salt vs Pepper Ratio", 0.0, 1.0, 0.5, step=0.05, key="sp_ratio"
        )

    with st.sidebar.expander("Speckle Parameters", expanded=noise_type == "Speckle"):
        speckle_var = st.slider(
            "Speckle Variance Factor", 0.0, 0.2, 0.05, step=0.01, key="speckle_var"
        )

    st.sidebar.subheader("3) Noise Removal Filter")
    filter_name = st.sidebar.selectbox(
        "Select Filter",
        ["None", "Gaussian Blur", "Median Filter", "Bilateral Filter", "Non-local Means (NLM)"],
    )

    with st.sidebar.expander("Gaussian Blur Parameters", expanded=filter_name == "Gaussian Blur"):
        gaussian_ksize = st.slider("Kernel Size (odd)", 3, 21, 5, step=2, key="gaussian_ksize")
        gaussian_sigma = st.slider("Sigma", 0.0, 50.0, 1.0, step=0.5, key="gaussian_sigma")

    with st.sidebar.expander("Median Filter Parameters", expanded=filter_name == "Median Filter"):
        median_ksize = st.slider("Kernel Size (odd)", 3, 21, 5, step=2, key="median_ksize")

    with st.sidebar.expander("Bilateral Filter Parameters", expanded=filter_name == "Bilateral Filter"):
        bilateral_d = st.slider("Diameter (d)", 1, 25, 9, step=2, key="bilateral_d")
        bilateral_sigma_color = st.slider(
            "Sigma Color", 1.0, 200.0, 75.0, step=1.0, key="bilateral_sigma_color"
        )
        bilateral_sigma_space = st.slider(
            "Sigma Space", 1.0, 200.0, 75.0, step=1.0, key="bilateral_sigma_space"
        )

    with st.sidebar.expander("Non-local Means (NLM)", expanded=filter_name == "Non-local Means (NLM)"):
        nlm_h = st.slider("Filter Strength (h)", 1.0, 30.0, 10.0, step=1.0, key="nlm_h")
        nlm_template_window = st.slider(
            "Template Window Size", 3, 15, 7, step=2, key="nlm_template_window"
        )
        nlm_search_window = st.slider(
            "Search Window Size", 7, 31, 21, step=2, key="nlm_search_window"
        )

    st.sidebar.subheader("4) Enhancement")
    enhancement_name = st.sidebar.selectbox(
        "Select Enhancement",
        ["None", "Histogram Equalization", "CLAHE", "Contrast Stretching", "Sharpening"],
    )

    with st.sidebar.expander("CLAHE Parameters", expanded=enhancement_name == "CLAHE"):
        clahe_clip_limit = st.slider(
            "Clip Limit", 1.0, 10.0, 2.0, step=0.5, key="clahe_clip_limit"
        )
        clahe_tile_grid_size = st.slider(
            "Tile Grid Size", 2, 16, 8, step=2, key="clahe_tile_grid_size"
        )

    with st.sidebar.expander(
        "Contrast Stretching Parameters", expanded=enhancement_name == "Contrast Stretching"
    ):
        contrast_low_perc = st.slider(
            "Low Percentile", 0.0, 10.0, 2.0, step=0.5, key="contrast_low_perc"
        )
        contrast_high_perc = st.slider(
            "High Percentile", 90.0, 100.0, 98.0, step=0.5, key="contrast_high_perc"
        )

    with st.sidebar.expander("Sharpening Parameters", expanded=enhancement_name == "Sharpening"):
        sharpening_amount = st.slider(
            "Sharpening Amount", 0.0, 3.0, 1.0, step=0.1, key="sharpening_amount"
        )

    st.sidebar.subheader("5) Processing")
    auto_update = st.sidebar.toggle("Auto-update results", value=False)
    process_button = st.sidebar.button("Run Processing", use_container_width=True, type="primary")
    clear_button = st.sidebar.button("Clear Results", use_container_width=True)

    # Main area
    if uploaded_file is None:
        render_empty_state()
        return

    # Read and resize image
    file_bytes = uploaded_file.read()
    image_bgr = load_image_bytes_to_cv2(file_bytes)
    image_bgr = auto_resize(image_bgr)
    image_rgb = cv2_to_rgb(image_bgr)

    metadata = get_image_metadata(image_bgr, uploaded_file.name)

    top_left, top_right = st.columns([1.2, 1.8], vertical_alignment="top")
    with top_left:
        st.subheader("Input Preview")
        st.image(image_rgb, use_container_width=True)
        with st.expander("Image metadata", expanded=True):
            for k, v in metadata.items():
                st.write(f"**{k}**: {v}")
    with top_right:
        st.subheader("Workflow Overview")
        st.markdown(
            """
- **Noise simulation**: create controlled degradation (great for academic comparison).
- **Restoration (denoising)**: reduce noise while keeping edges/details.
- **Enhancement**: improve contrast/visibility (may change appearance vs original).
            """
        )
        st.markdown(
            f"""
**Current selection**
- **Noise**: `{noise_type}`
- **Filter**: `{filter_name}`
- **Enhancement**: `{enhancement_name}`
            """
        )

    noisy_rgb: Optional[np.ndarray] = None
    denoised_rgb: Optional[np.ndarray] = None
    enhanced_rgb: Optional[np.ndarray] = None

    if clear_button:
        st.session_state["results"] = {}

    current_config = {
        "noise_type": noise_type,
        "gaussian_mean": gaussian_mean,
        "gaussian_std": gaussian_std,
        "sp_amount": sp_amount,
        "sp_salt_vs_pepper": sp_salt_vs_pepper,
        "speckle_var": speckle_var,
        "filter_name": filter_name,
        "gaussian_ksize": gaussian_ksize,
        "gaussian_sigma": gaussian_sigma,
        "median_ksize": median_ksize,
        "bilateral_d": bilateral_d,
        "bilateral_sigma_color": bilateral_sigma_color,
        "bilateral_sigma_space": bilateral_sigma_space,
        "nlm_h": nlm_h,
        "nlm_template_window": nlm_template_window,
        "nlm_search_window": nlm_search_window,
        "enhancement_name": enhancement_name,
        "clahe_clip_limit": clahe_clip_limit,
        "clahe_tile_grid_size": clahe_tile_grid_size,
        "contrast_low_perc": contrast_low_perc,
        "contrast_high_perc": contrast_high_perc,
        "sharpening_amount": sharpening_amount,
    }

    results = st.session_state.get("results", {})
    last_config = results.get("config")
    results_are_stale = bool(results) and (last_config != current_config)

    if auto_update and uploaded_file is not None:
        process_now = True
    else:
        process_now = process_button

    if results_are_stale and not auto_update:
        st.warning(
            "Settings have changed since the last run. Click **Run Processing** to update outputs.",
            icon="⚠️",
        )

    if process_now:
        with st.spinner("Processing image..."):
            noisy_bgr = add_noise_pipeline(
                image_bgr,
                noise_type,
                gaussian_mean,
                gaussian_std,
                sp_amount,
                sp_salt_vs_pepper,
                speckle_var,
            )
            noisy_rgb = cv2_to_rgb(noisy_bgr)

            denoised_bgr = denoise_pipeline(
                noisy_bgr,
                filter_name,
                gaussian_ksize,
                gaussian_sigma,
                median_ksize,
                bilateral_d,
                bilateral_sigma_color,
                bilateral_sigma_space,
                nlm_h,
                nlm_template_window,
                nlm_search_window,
            )
            denoised_rgb = cv2_to_rgb(denoised_bgr)

            enhanced_rgb = enhancement_pipeline(
                denoised_rgb,
                enhancement_name,
                clahe_clip_limit,
                clahe_tile_grid_size,
                contrast_low_perc,
                contrast_high_perc,
                sharpening_amount,
            )

            mse_noisy = calculate_mse(image_rgb, noisy_rgb)
            psnr_noisy = calculate_psnr(image_rgb, noisy_rgb)
            mse_denoised = calculate_mse(image_rgb, denoised_rgb)
            psnr_denoised = calculate_psnr(image_rgb, denoised_rgb)

            st.session_state["results"] = {
                "noisy_rgb": noisy_rgb,
                "denoised_rgb": denoised_rgb,
                "enhanced_rgb": enhanced_rgb,
                "mse_noisy": mse_noisy,
                "psnr_noisy": psnr_noisy,
                "mse_denoised": mse_denoised,
                "psnr_denoised": psnr_denoised,
                "config": current_config,
            }

        st.success("Processing completed successfully!")

    results = st.session_state.get("results", {})
    if results:
        noisy_rgb = results.get("noisy_rgb", noisy_rgb)
        denoised_rgb = results.get("denoised_rgb", denoised_rgb)
        enhanced_rgb = results.get("enhanced_rgb", enhanced_rgb)

        tab_dash, tab_analysis, tab_export = st.tabs(["Dashboard", "Analysis", "Export"])

        with tab_dash:
            st.subheader("Intelligent Comparison Dashboard")
            st.caption("Goal: compare the same scene at each step of the DIP pipeline.")

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown("**Original**")
                st.image(image_rgb, use_container_width=True)
            with c2:
                st.markdown("**Noisy**")
                st.image(noisy_rgb if noisy_rgb is not None else image_rgb, use_container_width=True)
            with c3:
                st.markdown("**Filtered (Denoised)**")
                st.image(
                    denoised_rgb if denoised_rgb is not None else (noisy_rgb or image_rgb),
                    use_container_width=True,
                )
            with c4:
                st.markdown("**Enhanced**")
                st.image(
                    enhanced_rgb if enhanced_rgb is not None else (denoised_rgb or image_rgb),
                    use_container_width=True,
                )

        with tab_analysis:
            st.subheader("Histogram & Metrics Panel")
            st.caption("Histograms explain contrast; metrics quantify restoration quality.")

            hist_fig = plot_histograms_side_by_side(image_rgb, enhanced_rgb)
            st.pyplot(hist_fig, use_container_width=True)

            mse_noisy = results.get("mse_noisy", float("nan"))
            psnr_noisy = results.get("psnr_noisy", float("nan"))
            mse_denoised = results.get("mse_denoised", float("nan"))
            psnr_denoised = results.get("psnr_denoised", float("nan"))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MSE (Orig vs Noisy)", "—" if not np.isfinite(mse_noisy) else f"{mse_noisy:.2f}")
            m2.metric(
                "PSNR (Orig vs Noisy)",
                "—" if not np.isfinite(psnr_noisy) else f"{psnr_noisy:.2f} dB",
            )
            m3.metric(
                "MSE (Orig vs Filtered)",
                "—" if not np.isfinite(mse_denoised) else f"{mse_denoised:.2f}",
            )
            m4.metric(
                "PSNR (Orig vs Filtered)",
                "—" if not np.isfinite(psnr_denoised) else f"{psnr_denoised:.2f} dB",
            )

            st.info(
                "**Interpretation**: Lower **MSE** and higher **PSNR** generally mean the filtered image is closer to the original."
            )

        with tab_export:
            st.subheader("Export & Downloads")
            st.caption("Download the processed image and a 2×2 comparison snapshot for reports.")

        final_for_download = enhanced_rgb if enhanced_rgb is not None else denoised_rgb
        if final_for_download is not None:
            img_bytes = convert_to_download_bytes(final_for_download, file_ext=".png")
            st.download_button(
                label="📥 Download Processed Image (PNG)",
                data=img_bytes,
                file_name="processed_image.png",
                mime="image/png",
                use_container_width=True,
            )

        if noisy_rgb is not None and denoised_rgb is not None and enhanced_rgb is not None:
            comparison_fig = create_comparison_grid(
                image_rgb, noisy_rgb, denoised_rgb, enhanced_rgb
            )
            buf = io.BytesIO()
            comparison_fig.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            st.download_button(
                label="📥 Download Comparison Snapshot",
                data=buf,
                file_name="comparison_dashboard.png",
                mime="image/png",
                use_container_width=True,
            )
    else:
        st.info("Adjust parameters in the sidebar, then click **Run Processing**.")


if __name__ == "__main__":
    main()

