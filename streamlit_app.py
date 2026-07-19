from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from omr_reader import DEFAULT_OUTPUT_PATH, process_omr_image


st.set_page_config(
    page_title="OMR Reader",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)


def image_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_uploaded_file(uploaded_file):
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #1f2937 0%, #0f172a 45%, #020617 100%);
            color: #e5eefb;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .hero {
            padding: 1.5rem 1.75rem;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.82));
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.35);
            margin-bottom: 1.25rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 3rem;
            line-height: 1;
            color: #f8fafc;
        }
        .hero p {
            margin-top: 0.75rem;
            max-width: 70ch;
            color: #cbd5e1;
            font-size: 1.02rem;
        }
        .metric-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
        }
        .metric-label {
            color: #94a3b8;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .metric-value {
            color: #f8fafc;
            font-size: 1.6rem;
            font-weight: 700;
            margin-top: 0.25rem;
        }
        .small-note {
            color: #94a3b8;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="hero">
        <h1>OMR Reader</h1>
        <p>Upload a bubble sheet, process it instantly, and inspect the graded result with a clean score summary and answer breakdown.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Controls")
    uploaded_file = st.file_uploader("Upload answer sheet", type=["jpg", "jpeg", "png"])
    use_sample = st.toggle("Use bundled sample image", value=uploaded_file is None)
    st.caption("The sample image is useful for testing the UI without uploading a file.")
    st.divider()
    st.write("Output is also saved to:")
    st.code(str(DEFAULT_OUTPUT_PATH), language="text")


image_source = None
image_name = None

if uploaded_file is not None:
    image_source = decode_uploaded_file(uploaded_file)
    image_name = uploaded_file.name
elif use_sample:
    sample_path = Path(__file__).resolve().parent / "images" / "sample_sheet.jpg"
    image_source = cv2.imread(str(sample_path))
    image_name = sample_path.name


if image_source is None:
    st.info("Upload an image or enable the sample image to start grading.")
else:
    process_button = st.button("Run OMR Grading", width="stretch", type="primary")

    if process_button:
        with st.spinner("Analyzing sheet and grading responses..."):
            try:
                result = process_omr_image(image_source, save_path=DEFAULT_OUTPUT_PATH)
            except Exception as error:
                st.error(str(error))
            else:
                st.session_state["omr_result"] = result
                st.success("Processing complete.")

    result = st.session_state.get("omr_result")

    if result is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.markdown(
            f'<div class="metric-card"><div class="metric-label">Score</div><div class="metric-value">{result["correct_count"]}/{result["total_questions"]}</div></div>',
            unsafe_allow_html=True,
        )
        col2.markdown(
            f'<div class="metric-card"><div class="metric-label">Accuracy</div><div class="metric-value">{result["percentage"]:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
        col3.markdown(
            f'<div class="metric-card"><div class="metric-label">Detected Bubbles</div><div class="metric-value">{result["bubble_count"]}</div></div>',
            unsafe_allow_html=True,
        )
        col4.markdown(
            f'<div class="metric-card"><div class="metric-label">Source</div><div class="metric-value" style="font-size:1rem;">{image_name}</div></div>',
            unsafe_allow_html=True,
        )

        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("Uploaded Sheet")
            st.image(image_to_rgb(result["original"]), width="stretch")
        with right:
            st.subheader("Graded Result")
            st.image(image_to_rgb(result["warped"]), width="stretch")
            st.markdown(f"**{result['score_text']}**")

        with st.expander("Processing pipeline", expanded=False):
            pipeline_cols = st.columns(4)
            pipeline_cols[0].image(image_to_rgb(result["gray"]), caption="Grayscale", width="stretch")
            pipeline_cols[1].image(image_to_rgb(result["blurred"]), caption="Blurred", width="stretch")
            pipeline_cols[2].image(image_to_rgb(cv2.cvtColor(result["edged"], cv2.COLOR_GRAY2BGR)), caption="Edges", width="stretch")
            pipeline_cols[3].image(image_to_rgb(cv2.cvtColor(result["threshold"], cv2.COLOR_GRAY2BGR)), caption="Threshold", width="stretch")

        st.subheader("Answer Breakdown")
        breakdown_rows = []
        for response in result["responses"]:
            breakdown_rows.append(
                {
                    "Question": response["question"],
                    "Selected": "None" if response["selected"] < 0 else chr(ord("A") + response["selected"]),
                    "Correct": chr(ord("A") + response["correct"]),
                    "Status": "Correct" if response["is_correct"] else "Wrong",
                }
            )
        st.dataframe(breakdown_rows, width="stretch", hide_index=True)

        st.download_button(
            "Download graded image",
            data=cv2.imencode(".jpg", result["warped"])[1].tobytes(),
            file_name="omr_result.jpg",
            mime="image/jpeg",
            width="stretch",
        )