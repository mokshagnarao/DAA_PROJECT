import numpy as np
from PIL import Image, ImageDraw
import time
def generate_synthetic_sample(sample_type: str = "landscape") -> Image.Image:
    """
    Generates synthetic benchmark images with clear high-energy subjects
    and low-energy backgrounds for instant testing.
    """
    if sample_type == "product":
        img = Image.new("RGB", (400, 260), color=(245, 247, 250))
        draw = ImageDraw.Draw(img)
        draw.rectangle([155, 55, 245, 210], fill=(30, 64, 175))
        draw.rectangle([175, 30, 225, 55], fill=(245, 158, 11))
        draw.ellipse([175, 105, 225, 155], fill=(255, 255, 255))
        return img

    elif sample_type == "subjects":
        img = Image.new("RGB", (420, 260), color=(236, 253, 245))
        draw = ImageDraw.Draw(img)
        # Left subject
        draw.ellipse([75, 55, 125, 105], fill=(251, 146, 60))
        draw.rectangle([65, 110, 135, 215], fill=(14, 165, 233))
        # Right subject
        draw.ellipse([295, 55, 345, 105], fill=(244, 114, 182))
        draw.rectangle([285, 110, 355, 215], fill=(139, 92, 246))
        return img
        
    # Default: landscape
    img = Image.new("RGB", (400, 260), color=(135, 206, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 185, 400, 260], fill=(34, 197, 94))
    draw.rectangle([150, 75, 250, 185], fill=(185, 28, 28))
    draw.polygon([(140, 75), (200, 30), (260, 75)], fill=(120, 53, 15))
    draw.ellipse([35, 30, 75, 70], fill=(250, 204, 21))
    return img
def compute_energy(img_array: np.ndarray) -> np.ndarray:
    """Computes pixel energy using horizontal and vertical gradients."""
    gray = np.mean(img_array, axis=2)
    dx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    dy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    return dx + dy
def find_vertical_seam(energy: np.ndarray):
    """Finds the lowest-energy vertical path using Bottom-Up Dynamic Programming."""
    H, W = energy.shape
    dp = energy.copy()
    backtrack = np.zeros_like(dp, dtype=int)
    for i in range(1, H):
        for j in range(W):
            left = dp[i - 1, j - 1] if j > 0 else float("inf")
            up = dp[i - 1, j]
            right = dp[i - 1, j + 1] if j < W - 1 else float("inf")
            choices = [left, up, right]
            min_idx = int(np.argmin(choices))
            dp[i, j] += choices[min_idx]
            backtrack[i, j] = j + (min_idx - 1)
    seam = np.zeros(H, dtype=int)
    seam[-1] = int(np.argmin(dp[-1]))
    for i in range(H - 2, -1, -1):
        seam[i] = backtrack[i + 1, seam[i + 1]]
    return seam, dp
def remove_vertical_seam(img_array: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Removes a single vertical seam from the image array."""
    H, W, C = img_array.shape
    mask = np.ones((H, W), dtype=bool)
    mask[np.arange(H), seam] = False
    return img_array[mask].reshape((H, W - 1, C))
def carve_image(pil_img: Image.Image, num_seams: int):
    """
    Executes seam carving and returns 5 values:
    (carved_img, initial_energy, last_dp, seam_preview_img, elapsed_time)
    """
    start_time = time.perf_counter()
    img_arr = np.array(pil_img.convert("RGB"), dtype=np.float64)
    vis_arr = img_arr.copy()
    H, W, _ = img_arr.shape
    num_seams = min(num_seams, W - 1)
    initial_energy = compute_energy(img_arr)
    last_dp = initial_energy.copy()
    index_map = np.tile(np.arange(W), (H, 1))
    for _ in range(num_seams):
        energy = compute_energy(img_arr)
        seam, last_dp = find_vertical_seam(energy)
        # Highlight removed seam in red on preview image
        orig_cols = index_map[np.arange(H), seam]
        vis_arr[np.arange(H), orig_cols] = [255, 0, 0]
        img_arr = remove_vertical_seam(img_arr, seam)
        mask = np.ones((H, index_map.shape[1]), dtype=bool)
        mask[np.arange(H), seam] = False
        index_map = index_map[mask].reshape((H, index_map.shape[1] - 1))
    elapsed_time = round(time.perf_counter() - start_time, 4)
    carved_pil = Image.fromarray(img_arr.astype(np.uint8))
    preview_pil = Image.fromarray(vis_arr.astype(np.uint8))
    return carved_pil, initial_energy, last_dp, preview_pil, elapsed_time