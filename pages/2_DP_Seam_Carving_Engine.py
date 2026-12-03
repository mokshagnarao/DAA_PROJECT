import streamlit as st
import plotly.express as px
from brain.dp_algorithm import carve_image, generate_synthetic_sample

st.set_page_config(page_title="2. DP Seam Carving Engine", page_icon="🧠", layout="wide")

st.title("🧠 Stage 2: Dynamic Programming Seam Carving Visualizer")
st.markdown("Inspect how **Gradient Energy Maps** and **Bottom-Up Dynamic Programming** remove low-importance pixels without distorting foreground objects.")

if "dataset" not in st.session_state or not st.session_state.dataset:
    st.session_state.dataset = [("sample_landscape.jpg", generate_synthetic_sample("landscape"))]

if "benchmark_history" not in st.session_state:
    st.session_state.benchmark_history = []

names = [item[0] for item in st.session_state.dataset]
selected_name = st.selectbox("Select Image from Staging Dataset:", names)
selected_img = dict(st.session_state.dataset)[selected_name]

max_cut = max(10, selected_img.width - 40)
num_seams = st.slider("Number of Vertical Seams to Carve:", 5, max_cut, min(45, max_cut))

if st.button("⚡ Execute Dynamic Programming Seam Carving"):
    out_img, energy_map, dp_matrix, seam_preview, elapsed = carve_image(selected_img, num_seams)

    st.session_state.benchmark_history.append({
        "Image": selected_name,
        "Pixels (H*W)": selected_img.width * selected_img.height,
        "Seams (K)": num_seams,
        "DP Time (s)": elapsed
    })

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Width", f"{selected_img.width} px")
    m2.metric("Carved Width", f"{out_img.width} px", f"-{num_seams} px")
    m3.metric("DP Execution Time", f"{elapsed} s")
    m4.metric("Time Complexity", f"O({num_seams} × {selected_img.height} × {selected_img.width})")

    c1, c2, c3 = st.columns(3)
    c1.image(selected_img, caption="1. Original Input Image", use_container_width=True)
    c2.image(seam_preview, caption="2. Minimum-Energy Seam Path (Red)", use_container_width=True)
    c3.image(out_img, caption="3. Content-Aware Carved Output", use_container_width=True)

    st.divider()
    st.subheader("🔬 Internal Algorithmic Matrices (Energy Gradient & Cumulative DP Table)")
    g1, g2 = st.columns(2)
    with g1:
        fig_e = px.imshow(energy_map, color_continuous_scale="Magma", title="Dual-Gradient Pixel Energy Map E(i, j)")
        fig_e.update_layout(height=360)
        st.plotly_chart(fig_e, use_container_width=True)
    with g2:
        fig_dp = px.imshow(dp_matrix, color_continuous_scale="Viridis", title="Cumulative DP Cost Table M(i, j)")
        fig_dp.update_layout(height=360)
        st.plotly_chart(fig_dp, use_container_width=True)

    with st.expander("📐 View Mathematical Recurrence Relation (MIT 6.006 Formulation)"):
        st.latex(r"M(i, j) = E(i, j) + \min\big(M(i-1, j-1),\; M(i-1, j),\; M(i-1, j+1)\big)")
        st.write( "- **Subproblem:** `M(i, j)` represents the minimum cumulative energy of any vertical seam ending at pixel `(i, j)`."
            "- **Time Complexity:** `O(H × W)` per seam, or `O(K × H × W)` to remove `K` seams."
            "- **Space Complexity:** `O(H × W)` to store the energy and backtracking tables."
        )
