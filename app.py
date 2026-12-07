from pathlib import Path

import streamlit as st
from PIL import Image
from inference import DefectEnsemble

def _image_bytes(image):
    import io
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"

st.set_page_config(
    page_title="DLGenAI | Surface Defect Detection",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px;}
      h1 {letter-spacing: -0.5px;}
      div[data-testid="stMetric"] {
        background: #f7f9fc;
        border: 1px solid #e7ebf2;
        padding: 12px 16px;
        border-radius: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔬 Industrial Surface Defect Detection")
st.caption(
    "DLGenAI · ResNet34 U-Net + EfficientNet-B0 U-Net ensemble "
    "with horizontal-flip test-time augmentation"
)

@st.cache_resource(show_spinner="Loading the two trained models…")
def load_model():
    # Streamlit Community Cloud uses CPU for this deployment.
    return DefectEnsemble(weights_dir=WEIGHTS_DIR, device="cpu")

with st.sidebar:
    st.header("About this demo")
    st.write("Upload an industrial surface image to visualize predicted defect masks.")
    st.markdown(
        """
        **Input expected by the model**
        - RGB image
        - Resized to 800 × 128 pixels
        - Four defect classes: `defect_a`–`defect_d`
        """
    )
    st.warning(
        "Educational demonstration only. Predictions may be incorrect and must not "
        "be the sole basis for industrial quality-control decisions."
    )

uploaded = st.file_uploader(
    "Upload a surface image",
    type=["png", "jpg", "jpeg", "webp", "bmp"],
    help="Choose an image of an industrial surface.",
)

if uploaded is None:
    st.info("Upload an image to begin.")
else:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error(f"Could not open this image: {exc}")
        st.stop()

    st.subheader("Uploaded image")
    st.image(image, use_container_width=True)

    if st.button("Detect defects", type="primary", use_container_width=True):
        try:
            with st.spinner("Running ensemble inference…"):
                predictor = load_model()
                model_input, overlay, summary = predictor.predict(image)

            st.divider()
            st.header("📊 Segmentation results")
            left, right = st.columns(2, gap="large")
            with left:
                st.subheader("Original model input")
                st.image(
                    model_input,
                    caption="Resized to 800 × 128 pixels",
                    use_container_width=True,
                )
            with right:
                st.subheader("Predicted defects")
                st.image(overlay, use_container_width=True)

            st.subheader("Classification summary")
            for line in summary.splitlines():
                st.write(line)

            st.download_button(
                "Download segmentation overlay",
                data=_image_bytes(overlay),
                file_name="defect_segmentation_overlay.png",
                mime="image/png",
            )
        except FileNotFoundError as exc:
            st.error(
                "The model checkpoint files are missing. Ensure both files are present "
                "in the `weights/` folder in the deployed repository."
            )
            st.code(str(exc))
        except Exception as exc:
            st.error("Inference failed. Check the application logs for details.")
            st.exception(exc)
