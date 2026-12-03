import streamlit as st
from PIL import Image
from brain.etl_scraper import scrape_images_from_url, extract_metadata_df
from brain.dp_algorithm import generate_synthetic_sample

st.set_page_config(page_title="1. Data Ingestion & ETL", page_icon="🕷️", layout="wide")

st.title("🕷️ Stage 1: Multi-Source Data Ingestion & Cleaning ETL")
st.markdown("Demonstrating **Web Scraping (`BeautifulSoup` + `Requests`)**, **Batch Ingestion**, and **Schema Validation (`Pandas`)**.")

if "dataset" not in st.session_state:
    st.session_state.dataset = []

tab1, tab2, tab3 = st.tabs(["🌐 Live Web Scraper (BeautifulSoup)", "📁 Custom Batch Upload", "🧪 Load Benchmark Samples"])

with tab1:
    st.subheader("Scrape & Clean Images from Any Web Page")
    url_input = st.text_input(
        "Enter Public Web URL (e.g., Wikimedia Commons or Blog):",
        value="https://commons.wikimedia.org/wiki/Main_Page"
    )
    max_imgs = st.slider("Max Images to Extract:", 2, 12, 5)
    replace_existing = st.checkbox("Replace existing staging dataset", value=False)

    if st.button("🚀 Run BeautifulSoup ETL Pipeline"):
        with st.spinner("Scraping HTML DOM, filtering broken/small assets, and standardizing RGB schemas..."):
            try:
                scraped_imgs, scrape_df = scrape_images_from_url(url_input, max_images=max_imgs)
                if scraped_imgs:
                    if replace_existing:
                        st.session_state.dataset = scraped_imgs
                    else:
                        st.session_state.dataset.extend(scraped_imgs)
                    st.success(f"Successfully ingested and cleaned {len(scraped_imgs)} valid images!")
                    st.dataframe(scrape_df, use_container_width=True)
                else:
                    st.warning("No large valid images found on that URL. Try another page or upload files directly.")
            except Exception as exc:
                st.error(f"Scraping error: {exc}")

with tab2:
    st.subheader("Upload Local High-Resolution Images")
    uploaded_files = st.file_uploader(
        "Select multiple JPG or PNG images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )
    if uploaded_files and st.button("📥 Ingest Uploaded Files into Staging"):
        added = 0
        for f in uploaded_files:
            img = Image.open(f).convert("RGB")
            if img.width > 480:
                new_h = int(img.height * (480 / img.width))
                img = img.resize((480, new_h), Image.Resampling.LANCZOS)
            st.session_state.dataset.append((f.name, img))
            added += 1
        st.success(f"Added {added} images to the active pipeline!")

with tab3:
    st.subheader("Reset to Built-In Synthetic Benchmark Images")
    if st.button("🔄 Load 3 Clean Benchmark Images"):
        st.session_state.dataset = [
            ("sample_landscape.jpg", generate_synthetic_sample("landscape")),
            ("sample_product.jpg", generate_synthetic_sample("product")),
            ("sample_subjects.jpg", generate_synthetic_sample("subjects")),
        ]
        st.success("Loaded 3 benchmark images into staging!")

st.divider()
st.subheader("📊 Cleaned Staging Table (Pandas DataFrame)")
if st.session_state.dataset:
    st.dataframe(extract_metadata_df(st.session_state.dataset), use_container_width=True)
    cols = st.columns(min(4, len(st.session_state.dataset)))
    for idx, (name, img) in enumerate(st.session_state.dataset[:4]):
        cols[idx].image(img, caption=name, use_container_width=True)
else:
    st.warning("Staging dataset is empty. Use one of the tabs above to ingest images.")
