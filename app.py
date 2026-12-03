import streamlit as st
from brain.dp_algorithm import generate_synthetic_sample, carve_image
from brain.etl_scraper import extract_metadata_df

st.set_page_config(
    page_title="DAA & Data Engineering | Content-Aware Media Pipeline",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
.hero-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0ea5e9 100%);
    padding: 28px;
    border-radius: 14px;
    color: white;
    margin-bottom: 20px;
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    margin-bottom: 6px;
}
.hero-sub {
    font-size: 1.05rem;
    opacity: 0.92;
}
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.85rem;
    margin-right: 8px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-box">
    <div class="hero-title">⚡ Content-Aware Media Batch Processing & Dynamic Programming Engine</div>
    <div class="hero-sub">
        End-to-End <b>Design & Analysis of Algorithms (DAA)</b> + <b>Foundations of Data Engineering (FDE)</b> Capstone Pipeline
    </div>
    <div>
        <span class="badge">Dynamic Programming O(K·H·W)</span>
        <span class="badge">BeautifulSoup Web ETL</span>
        <span class="badge">Pandas & NumPy Vectorization</span>
        <span class="badge">Data Augmentation & ZIP Export</span>
    </div>
</div>
""", unsafe_allow_html=True)

if "dataset" not in st.session_state:
    st.session_state.dataset = [
        ("sample_landscape.jpg", generate_synthetic_sample("landscape")),
        ("sample_product.jpg", generate_synthetic_sample("product")),
        ("sample_subjects.jpg", generate_synthetic_sample("subjects")),
    ]

if "benchmark_history" not in st.session_state:
    st.session_state.benchmark_history = []

col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("🏗️ End-to-End Pipeline Architecture")
    st.code("""
[ 1. Data Ingestion (ETL) ]   --> BeautifulSoup Web Scraper + Multi-File Upload
            │
[ 2. Data Quality & Schema ]  --> Resolution Filtering + Pandas Metadata Table
            │
[ 3. DAA Core Engine (DP) ]   --> Gradient Energy Map + Min-Cost Seam Backtracking
            │
[ 4. Batch & Augmentation ]   --> Multi-Asset Resizing + Mirror/Contrast + ZIP Export
            │
[ 5. Complexity Analytics ]   --> Empirical O(K·H·W) vs Naive O(3^H) Benchmarks
    """, language="text")

with col_right:
    st.subheader("🚀 Instant Live Demo (Quick Test)")
    sample_choice = st.selectbox("Choose a Sample Image:", ["landscape", "product", "subjects"])
    seams_to_cut = st.slider("Vertical Seams to Remove (Width Reduction):", 10, 120, 50)

    demo_img = generate_synthetic_sample(sample_choice)
    carved_img, _, _, preview_img, elapsed = carve_image(demo_img, seams_to_cut)

    c1, c2 = st.columns(2)
    c1.image(preview_img, caption=f"Original ({demo_img.width}x{demo_img.height}) + Red Seam", use_container_width=True)
    c2.image(carved_img, caption=f"DP Carved ({carved_img.width}x{carved_img.height}) in {elapsed}s", use_container_width=True)

st.divider()
st.subheader("📦 Active Pipeline Dataset Staging Area")
df_meta = extract_metadata_df(st.session_state.dataset)
st.dataframe(df_meta, use_container_width=True)
