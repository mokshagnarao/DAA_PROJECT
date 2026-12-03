import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="4. Complexity & Benchmarks", page_icon="📊", layout="wide")

st.title("📊 Stage 4: DAA Time & Space Complexity Analytics")
st.markdown("Theoretical vs. Empirical proof demonstrating why **Dynamic Programming O(H·W)** scales to production workloads while **Brute-Force Recursion O(3ᴴ)** fails.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Asymptotic Growth: Brute-Force vs. Dynamic Programming")
    heights = np.arange(5, 26)
    width_fixed = 20
    brute_force_ops = 3.0 ** heights
    dp_ops = heights * width_fixed

    fig_theory = go.Figure()
    fig_theory.add_trace(go.Scatter(
        x=heights, y=brute_force_ops, mode="lines+markers",
        name="Naive Brute-Force O(3^H)", line=dict(color="#ef4444", width=3)
    ))
    fig_theory.add_trace(go.Scatter(
        x=heights, y=dp_ops, mode="lines+markers",
        name="Dynamic Programming O(H·W)", line=dict(color="#10b981", width=3)
    ))
    fig_theory.update_layout(
        yaxis_type="log",
        xaxis_title="Image Height (H pixels)",
        yaxis_title="Operations (Log Scale)",
        title="Exponential O(3^H) vs Polynomial O(H·W) Complexity",
        height=400
    )
    st.plotly_chart(fig_theory, use_container_width=True)

with col2:
    st.subheader("⏱️ Live Empirical Runtime Logs (From Your Runs)")
    history = st.session_state.get("benchmark_history", [])
    if history:
        df_hist = pd.DataFrame(history)
        fig_emp = px.bar(
            df_hist, x="Image", y="DP Time (s)", color="Seams (K)",
            title="Measured Python + NumPy DP Execution Time",
            height=400
        )
        st.plotly_chart(fig_emp, use_container_width=True)
        st.dataframe(df_hist, use_container_width=True)
    else:
        st.info("Run the **DP Seam Carving Visualizer (Page 2)** or **Batch Pipeline (Page 3)** to populate live empirical timing charts here!")

st.divider()
st.subheader("📋 Algorithmic Paradigm Comparison Table (For Viva & Technical Interviews)")
comp_df = pd.DataFrame([
    {
        "Approach": "1. Naive Brute-Force Path Search",
        "Time Complexity": "O(K · W · 3^H)",
        "Space Complexity": "O(H) recursion stack",
        "Production Viability": "Impossible (H=200 takes > 10^95 ops)"
    },
    {
        "Approach": "2. Greedy Local Pixel Selection",
        "Time Complexity": "O(K · H · W)",
        "Space Complexity": "O(H · W)",
        "Production Viability": "Fast, but misses global minimum energy (causes jagged distortion)"
    },
    {
        "Approach": "3. Dynamic Programming Seam Carving (Ours)",
        "Time Complexity": "O(K · H · W)",
        "Space Complexity": "O(H · W)",
        "Production Viability": "Optimal global minimum-energy path with sub-second NumPy speed"
    }
])
st.table(comp_df)
