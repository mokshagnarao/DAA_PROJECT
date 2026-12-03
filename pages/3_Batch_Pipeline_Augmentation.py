import io
import zipfile
import streamlit as st
import pandas as pd
from brain.dp_algorithm import carve_image, generate_synthetic_sample
from brain.etl_scraper import augment_image, get_image_size_kb

st.set_page_config(page_title="3. Batch Pipeline & Augmentation", page_icon="🔄", layout="wide")

st.title("🔄 Stage 3: Batch Media Processing, Data Augmentation & ZIP Export")
st.markdown("Run **Dynamic Programming Seam Carving** across the entire staging dataset, apply **Data Augmentation**, and export a production-ready ZIP archive.")

if "dataset" not in st.session_state or not st.session_state.dataset:
    st.session_state.dataset = [
        ("sample_landscape.jpg", generate_synthetic_sample("landscape")),
        ("sample_product.jpg", generate_synthetic_sample("product")),
    ]

if "benchmark_history" not in st.session_state:
    st.session_state.benchmark_history = []

col1, col2 = st.columns(2)
width_reduction_pct = col1.slider("Target Width Reduction (%):", 5, 35, 15)
enable_augmentation = col2.checkbox("Generate Data Augmentation Variants (Mirror Flip + Contrast Boost)", value=True)

if st.button("🚀 Run Full Batch Pipeline"):
    zip_buffer = io.BytesIO()
    report_rows = []
    progress = st.progress(0)
    total = len(st.session_state.dataset)

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, (name, img) in enumerate(st.session_state.dataset):
            seams = max(5, int(img.width * (width_reduction_pct / 100.0)))
            carved_img, _, _, _, elapsed = carve_image(img, seams)

            orig_kb = get_image_size_kb(img)
            new_kb = get_image_size_kb(carved_img)
            saved_pct = round(((orig_kb - new_kb) / orig_kb) * 100, 1) if orig_kb > 0 else 0.0

            base_name = name.rsplit(".", 1)[0]
            carved_buf = io.BytesIO()
            carved_img.save(carved_buf, format="JPEG", quality=85)
            zf.writestr(f"carved/{base_name}_carved.jpg", carved_buf.getvalue())

            if enable_augmentation:
                aug_dict = augment_image(carved_img)
                for aug_type, aug_img in aug_dict.items():
                    aug_buf = io.BytesIO()
                    aug_img.save(aug_buf, format="JPEG", quality=85)
                    zf.writestr(f"augmented/{base_name}_{aug_type}.jpg", aug_buf.getvalue())

            report_rows.append({
                "Image Name": name,
                "Original Size": f"{img.width}x{img.height}",
                "Carved Size": f"{carved_img.width}x{carved_img.height}",
                "Orig Storage (KB)": orig_kb,
                "New Storage (KB)": new_kb,
                "Storage Saved (%)": saved_pct,
                "DP Time (s)": elapsed
            })

            st.session_state.benchmark_history.append({
                "Image": name,
                "Pixels (H*W)": img.width * img.height,
                "Seams (K)": seams,
                "DP Time (s)": elapsed
            })
            progress.progress((idx + 1) / total)

        report_df = pd.DataFrame(report_rows)
        zf.writestr("batch_pipeline_report.csv", report_df.to_csv(index=False))

    st.success(f"Batch processing complete for {total} images!")
    st.dataframe(report_df, use_container_width=True)

    st.download_button(
        label="📥 Download Processed Media & CSV Report (ZIP)",
        data=zip_buffer.getvalue(),
        file_name="processed_media_batch.zip",
        mime="application/zip"
    )
