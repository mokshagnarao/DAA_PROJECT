import io
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from PIL import Image, ImageOps, ImageEnhance
import pandas as pd


def get_image_size_kb(pil_img: Image.Image) -> float:
    """Calculates compressed JPEG storage size in KB."""
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=85)
    return round(len(buf.getvalue()) / 1024, 2)


def extract_metadata_df(dataset: list) -> pd.DataFrame:
    """Extracts metadata from a list of (filename, PIL.Image) tuples into a Pandas DataFrame."""
    records = []
    for name, img in dataset:
        w, h = img.size
        records.append({
            "Image Name": name,
            "Width (px)": w,
            "Height (px)": h,
            "Total Pixels": w * h,
            "Aspect Ratio": round(w / h, 2),
            "Est. Size (KB)": get_image_size_kb(img)
        })
    return pd.DataFrame(records)


def scrape_images_from_url(url: str, max_images: int = 8, min_size: int = 120):
    """
    Scrapes images from a public webpage using BeautifulSoup and returns:
    (list_of_tuples, metadata_dataframe)
    """
    scraped_list = []
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    img_tags = soup.find_all("img")

    count = 0
    for tag in img_tags:
        if count >= max_images:
            break
        src = tag.get("src") or tag.get("data-src")
        if not src or src.startswith("data:"):
            continue

        full_url = urljoin(url, src)
        try:
            img_resp = requests.get(full_url, headers=headers, timeout=6)
            img_resp.raise_for_status()
            pil_img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")

            if pil_img.width < min_size or pil_img.height < min_size:
                continue

            if pil_img.width > 480:
                ratio = 480 / pil_img.width
                pil_img = pil_img.resize((480, int(pil_img.height * ratio)), Image.Resampling.LANCZOS)

            filename = f"scraped_{count + 1}.jpg"
            scraped_list.append((filename, pil_img))
            count += 1
        except Exception:
            continue

    return scraped_list, extract_metadata_df(scraped_list)


def augment_image(pil_img: Image.Image) -> dict:
    """Applies Data Augmentation (Horizontal Flip & Contrast Boost)."""
    rgb_img = pil_img.convert("RGB")
    return {
        "flipped": ImageOps.mirror(rgb_img),
        "contrast": ImageEnhance.Contrast(rgb_img).enhance(1.25)
    }
