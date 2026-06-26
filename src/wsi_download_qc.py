import argparse
import logging
import os
import random
import re
import sys
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Sequence

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm
from PIL import Image
from skimage import color
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, remove_small_holes
from scipy.ndimage import laplace
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from queue import Queue

# Add current workspace to path to allow importing src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))

import openslide

LOGGER = logging.getLogger("wsi_download_qc")

GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data"
TCGA_PATIENT_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4 & 5: WSI Downloader and Quality Control (Background Removal, Tissue Detection, Blur Filtering, and Tiling)."
    )
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        default=Path("output/cohort_extraction"),
        help="Directory containing the selected cohort (e.g. tnbc_patient_ids.txt)"
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=Path("output/standardized_db"),
        help="Directory containing the standardized patient database"
    )
    parser.add_argument(
        "--slides-dir",
        type=Path,
        default=Path("output/wsi"),
        help="Directory to save downloaded WSI slides"
    )
    parser.add_argument(
        "--patches-dir",
        type=Path,
        default=Path("output/patches_512"),
        help="Directory to save quality-controlled patches"
    )
    parser.add_argument(
        "--max-downloads",
        type=int,
        default=-1,
        help="Maximum number of new WSI files to download (-1 for unlimited)"
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=4,
        help="Number of concurrent WSI slide download workers"
    )
    parser.add_argument(
        "--chunk-workers",
        type=int,
        default=4,
        help="Number of concurrent chunk download threads per slide (range requests)"
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=512,
        help="Size of patches in pixels at level 0 (high resolution)"
    )
    parser.add_argument(
        "--max-patches-per-slide",
        type=int,
        default=50,
        help="Maximum number of patches to extract per slide"
    )
    parser.add_argument(
        "--min-tissue-fraction",
        type=float,
        default=0.30,
        help="Minimum fraction of good quality tissue required to keep a patch"
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=100.0,
        help="Variance of Laplacian threshold (lower means blurrier; blocks below are discarded)"
    )
    parser.add_argument(
        "--downsample-level",
        type=int,
        default=3,
        help="Downsample level to read from WSI for QC mask computation"
    )
    return parser.parse_args()

def normalize_patient_id(x: str) -> Optional[str]:
    m = TCGA_PATIENT_RE.search(str(x).upper())
    return m.group(0) if m else None

def get_tnbc_patients(cohort_dir: Path) -> List[str]:
    cohort_file = cohort_dir / "tnbc_patient_ids.txt"
    if not cohort_file.exists():
        LOGGER.error("Cohort file not found at: %s", cohort_file)
        raise FileNotFoundError(f"Missing cohort list: {cohort_file}")
    with open(cohort_file, "r") as f:
        patient_ids = [line.strip() for line in f if line.strip()]
    LOGGER.info("Loaded %d TNBC patient IDs from cohort file.", len(patient_ids))
    return patient_ids

def get_slide_metadata_for_patients(db_dir: Path, patient_ids: List[str]) -> pd.DataFrame:
    db_path = db_dir / "patient_database.db"
    if not db_path.exists():
        LOGGER.error("Patient database not found at: %s", db_path)
        raise FileNotFoundError(f"Database not found: {db_path}")
    
    conn = sqlite3.connect(db_path)
    try:
        # Load all WSI metadata
        wsi_df = pd.read_sql_query("SELECT * FROM wsi_metadata", conn)
    finally:
        conn.close()
        
    # Filter for target patient IDs
    wsi_df["normalized_pid"] = wsi_df["patient_id"].map(normalize_patient_id)
    norm_target_ids = {normalize_patient_id(pid) for pid in patient_ids if normalize_patient_id(pid)}
    
    filtered_df = wsi_df[wsi_df["normalized_pid"].isin(norm_target_ids)].copy()
    filtered_df = filtered_df.drop(columns=["normalized_pid"])
    LOGGER.info("Found %d slides in database for the cohort patients.", len(filtered_df))
    return filtered_df

def bootstrap_gdc_client() -> Path:
    """Downloads and extracts gdc-client.exe on Windows if not already available."""
    import zipfile
    import shutil
    
    bin_dir = Path("scratch/bin")
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_path = bin_dir / "gdc-client.exe"
    
    if exe_path.exists():
        return exe_path
        
    # Check if it was already downloaded in gdc-client-final
    existing_exe = Path("scratch/gdc-client-final/gdc-client.exe")
    if existing_exe.exists():
        shutil.copy2(existing_exe, exe_path)
        return exe_path
        
    url = "https://gdc.cancer.gov/system/files/public/file/gdc-client_2.3_Windows_x64-py3.8-windows-2019.zip"
    zip_path = bin_dir / "gdc-client_download.zip"
    
    LOGGER.info("gdc-client.exe not found. Downloading from official GDC site...")
    
    try:
        # Download outer zip
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
                    
        # Extract outer zip
        outer_extract_dir = bin_dir / "outer_tmp"
        outer_extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(outer_extract_dir)
            
        # Locate and extract the nested zip
        nested_zip = list(outer_extract_dir.glob("**/gdc-client_*_Windows_x64.zip"))
        if not nested_zip:
            raise FileNotFoundError("Nested Windows zip not found inside GDC download package.")
            
        inner_extract_dir = bin_dir / "inner_tmp"
        inner_extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(nested_zip[0], 'r') as zip_ref:
            zip_ref.extractall(inner_extract_dir)
            
        # Locate the exe
        exe_found = list(inner_extract_dir.glob("**/gdc-client.exe"))
        if not exe_found:
            raise FileNotFoundError("gdc-client.exe not found inside nested zip.")
            
        # Copy to final destination
        shutil.copy2(exe_found[0], exe_path)
        
        # Cleanup temporary extractions
        if zip_path.exists():
            zip_path.unlink()
        shutil.rmtree(outer_extract_dir, ignore_errors=True)
        shutil.rmtree(inner_extract_dir, ignore_errors=True)
        
        LOGGER.info("gdc-client.exe successfully bootstrapped at: %s", exe_path)
        return exe_path
    except Exception as e:
        LOGGER.error("Failed to bootstrap gdc-client: %s", e)
        # Cleanup on failure
        if zip_path.exists():
            zip_path.unlink()
        shutil.rmtree(bin_dir / "outer_tmp", ignore_errors=True)
        shutil.rmtree(bin_dir / "inner_tmp", ignore_errors=True)
        raise e

def download_gdc_file_requests(file_id: str, out_path: Path, position: int = 0, retries: int = 5, backoff_factor: float = 2.0) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    url = f"{GDC_DATA_ENDPOINT}/{file_id}"
    
    for attempt in range(1, retries + 1):
        tqdm.write(f"Downloading file {file_id} to {out_path.name} (Attempt {attempt}/{retries})...")
        try:
            # Clean up any leftover partial file from a previous failed attempt
            if tmp_path.exists():
                tmp_path.unlink()
                
            with requests.get(url, stream=True, timeout=(20, 240)) as r:
                r.raise_for_status()
                total_size = int(r.headers.get("Content-Length", 0))
                
                with open(tmp_path, "wb") as f, tqdm(
                    desc=out_path.name[:30] + "..." if len(out_path.name) > 33 else out_path.name,
                    total=total_size,
                    unit="iB",
                    unit_scale=True,
                    unit_divisor=1024,
                    leave=False,
                    position=position
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        bar.update(len(chunk))
            
            # Successful download
            if tmp_path.exists():
                tmp_path.rename(out_path)
            tqdm.write(f"Download completed successfully: {out_path.name}")
            return out_path
            
        except Exception as e:
            tqdm.write(f"  Attempt {attempt} failed for {out_path.name}: {e}")
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            
            if attempt == retries:
                LOGGER.error("Failed to download file %s after %d attempts: %s", file_id, retries, e)
                raise e
            
            # Exponential backoff sleep (capped at 60 seconds)
            sleep_time = min(60.0, backoff_factor ** attempt)
            tqdm.write(f"  Retrying in {sleep_time:.1f} seconds...")
            time.sleep(sleep_time)

def download_gdc_file_parallel(
    file_id: str,
    out_path: Path,
    position: int = 0,
    retries: int = 5,
    backoff_factor: float = 2.0,
    num_threads: int = 4,
    chunk_size: int = 2 * 1024 * 1024
) -> Path:
    """
    Downloads a GDC file using HTTP Range requests in parallel threads.
    """
    url = f"{GDC_DATA_ENDPOINT}/{file_id}"
    
    # Check range requests support and file size
    try:
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=30)
        r.raise_for_status()
        if r.status_code != 206:
            raise ValueError(f"Server returned status code {r.status_code} for Range request, expected 206.")
            
        content_range = r.headers.get("Content-Range")
        if not content_range:
            raise ValueError("Server did not return Content-Range header for Range request.")
            
        total_size = int(content_range.split("/")[-1])
    except Exception as e:
        LOGGER.warning("GDC Range request support check failed: %s", e)
        raise e

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    
    # Pre-allocate sparse file
    with open(tmp_path, "wb") as f:
        f.truncate(total_size)
        
    chunks = []
    offset = 0
    while offset < total_size:
        end = min(offset + chunk_size - 1, total_size - 1)
        chunks.append((offset, end))
        offset += chunk_size
        
    write_lock = threading.Lock()
    progress_lock = threading.Lock()
    bytes_downloaded = 0
    
    desc = out_path.name[:30] + "..." if len(out_path.name) > 33 else out_path.name
    
    # Open file in read/write binary mode and share it among threads (writing with lock)
    with open(tmp_path, "r+b") as out_file, tqdm(
        desc=desc,
        total=total_size,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
        leave=False,
        position=position
    ) as bar:
        
        def download_chunk(chunk_idx, start, end):
            nonlocal bytes_downloaded
            headers = {"Range": f"bytes={start}-{end}"}
            
            for attempt in range(1, retries + 1):
                content_buf = bytearray()
                try:
                    # Use a moderate connect timeout (15s) and a larger read timeout (120s)
                    with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as resp:
                        resp.raise_for_status()
                        for chunk in resp.iter_content(chunk_size=16384):
                            if chunk:
                                content_buf.extend(chunk)
                                with progress_lock:
                                    bytes_downloaded += len(chunk)
                                    bar.n = bytes_downloaded
                                bar.update(0)
                                    
                    # Verify content matches exact range size
                    expected_len = end - start + 1
                    if len(content_buf) != expected_len:
                        raise ValueError(f"Expected chunk size {expected_len}, got {len(content_buf)}")
                        
                    # Write to file at proper offset
                    with write_lock:
                        out_file.seek(start)
                        out_file.write(content_buf)
                        out_file.flush()
                    return True
                except Exception as e:
                    # Subtract buffer from progress on failure
                    with progress_lock:
                        bytes_downloaded -= len(content_buf)
                        bar.n = bytes_downloaded
                    bar.update(0)
                        
                    if attempt == retries:
                        LOGGER.warning("Chunk %d (%d-%d) failed all attempts: %s", chunk_idx, start, end, e)
                        raise e
                    
                    sleep_time = min(10.0, backoff_factor ** attempt)
                    time.sleep(sleep_time)
            return False

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(download_chunk, i, start, end)
                for i, (start, end) in enumerate(chunks)
            ]
            # Block until all threads complete or raise exception
            for fut in as_completed(futures):
                fut.result()

    if tmp_path.exists():
        if out_path.exists():
            out_path.unlink()
        tmp_path.rename(out_path)
        
    return out_path

def download_gdc_file(
    file_id: str,
    out_path: Path,
    position: int = 0,
    retries: int = 5,
    backoff_factor: float = 2.0,
    num_threads: int = 4,
    chunk_size: int = 2 * 1024 * 1024
) -> Path:
    # Try downloading with parallel range requests
    try:
        tqdm.write(f"Downloading file {file_id} using Python parallel range requests (threads={num_threads})...")
        return download_gdc_file_parallel(
            file_id=file_id,
            out_path=out_path,
            position=position,
            retries=retries,
            backoff_factor=backoff_factor,
            num_threads=num_threads,
            chunk_size=chunk_size
        )
    except Exception as e:
        tqdm.write(f"Parallel range download failed for {out_path.name}: {e}. Falling back to standard requests downloader...")
        LOGGER.warning("Parallel range download failed for %s, falling back: %s", file_id, e)
        
    # Fallback to requests-based sequential download
    return download_gdc_file_requests(file_id, out_path, position, retries, backoff_factor)

def verify_slide_integrity(slide_path: Path) -> bool:
    """Checks if the slide can be opened successfully by OpenSlide."""
    if not slide_path.exists() or slide_path.stat().st_size == 0:
        return False
    try:
        slide = openslide.OpenSlide(str(slide_path))
        # Peek at dimensions to make sure we can load metadata
        dims = slide.dimensions
        slide.close()
        return dims[0] > 0 and dims[1] > 0
    except Exception as e:
        LOGGER.warning("Slide verification failed for %s: %s", slide_path.name, e)
        return False

def compute_quality_masks(
    slide_path: Path, 
    downsample_level: int = 3, 
    blur_threshold: float = 100.0
) -> Tuple[np.ndarray, float, Image.Image]:
    """
    Constructs a combined 'good tissue' mask for the WSI slide by performing:
    1. Background Removal / Tissue Detection (Otsu thresholding on grayscale intensity)
    2. Blur Detection (local variance of Laplacian in 16x16 blocks)
    3. Bad region exclusion (excluding background and out-of-focus areas)
    """
    slide = openslide.OpenSlide(str(slide_path))
    level = min(downsample_level, slide.level_count - 1)
    img_low = slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB")
    downsample_factor = slide.level_downsamples[level]
    slide.close()
    
    img_np = np.array(img_low)
    gray = color.rgb2gray(img_np) * 255.0
    
    # 1. Background removal & Tissue detection
    if gray.std() > 0.01:
        thresh = threshold_otsu(gray)
    else:
        thresh = 0.90 * 255.0
    # Tissue is darker than the bright background
    tissue_mask = (gray < thresh) & (gray < 0.92 * 255.0)
    
    # 2. Blur detection using block-based variance of Laplacian
    block_size = 16
    H, W = gray.shape
    pad_h = (block_size - H % block_size) % block_size
    pad_w = (block_size - W % block_size) % block_size
    
    if pad_h or pad_w:
        gray_padded = np.pad(gray, ((0, pad_h), (0, pad_w)), mode='edge')
    else:
        gray_padded = gray.copy()
        
    lap = laplace(gray_padded)
    Hp, Wp = gray_padded.shape
    lap_blocks = lap.reshape(Hp // block_size, block_size, Wp // block_size, block_size)
    var_lap = lap_blocks.var(axis=(1, 3))
    
    # Repeat block values to upsample back to grayscale shape
    var_lap_full = np.repeat(np.repeat(var_lap, block_size, axis=0), block_size, axis=1)
    var_lap_full = var_lap_full[:H, :W]
    
    # Blurry areas have low variance of Laplacian (less edge detail)
    # We restrict blur detection to tissue areas to avoid background noise issues
    blur_mask = (var_lap_full < blur_threshold) & tissue_mask
    
    # 3. Combine masks: good tissue is tissue that is NOT blurry
    good_mask = tissue_mask & ~blur_mask
    
    # 4. Morphological clean-up to remove small objects and holes
    try:
        # Use newer skimage API or fallback safely
        good_mask = remove_small_objects(good_mask, min_size=64)
        good_mask = remove_small_holes(good_mask, area_threshold=64)
    except Exception as e:
        LOGGER.warning("Morphological operations skipped due to version differences: %s", e)
        
    return good_mask, downsample_factor, img_low

def segment_tumor_stroma(tile_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Phase 6: Tissue Segmentation
    Segments tumor and stroma regions in a tile using Otsu thresholding and HED color space.
    Returns:
        tumor_mask: boolean mask for tumor
        stroma_mask: boolean mask for stroma
        tumor_area: area of tumor in pixels
        stroma_area: area of stroma in pixels
    """
    gray = color.rgb2gray(tile_rgb)
    try:
        thresh = threshold_otsu(gray)
    except ValueError:
        thresh = 0.95
        
    tissue_mask = gray < thresh
    if tissue_mask.sum() == 0:
        return np.zeros_like(tissue_mask), np.zeros_like(tissue_mask), 0.0, 0.0
        
    hed = color.rgb2hed(tile_rgb)
    # Eosin channel represents stroma/tumor density
    eosin = hed[:, :, 1]
    eosin_tissue = eosin[tissue_mask]
    if eosin_tissue.size == 0:
        return np.zeros_like(tissue_mask), tissue_mask, 0.0, float(tissue_mask.sum())
        
    cut = np.percentile(eosin_tissue, 55)
    tumor_mask = tissue_mask & (eosin >= cut)
    stroma_mask = tissue_mask & (~tumor_mask)
    
    return tumor_mask, stroma_mask, float(tumor_mask.sum()), float(stroma_mask.sum())

def extract_quality_patches(
    slide_path: Path,
    out_dir: Path,
    good_mask: np.ndarray,
    D: float,
    patient_id: str,
    slide_id: str,
    tile_manifest_rows: list,
    patch_size: int = 512,
    min_tissue_fraction: float = 0.30,
    max_patches: int = 50
) -> int:
    """
    Phase 7: Tile Extraction & Phase 6: Tissue Segmentation
    Tiles the WSI at level 0 and crops patches only from regions where the fraction 
    of 'good tissue' pixels in the quality mask exceeds min_tissue_fraction.
    Each tile is segmented into tumor and stroma, computing their areas and ratios.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    slide = openslide.OpenSlide(str(slide_path))
    width, height = slide.dimensions
    
    xs = list(range(0, width - patch_size, patch_size))
    ys = list(range(0, height - patch_size, patch_size))
    
    # Shuffle patch coordinates to get representative coverage if we hit the limit
    coords = [(x, y) for x in xs for y in ys]
    random.seed(42)
    random.shuffle(coords)
    
    kept_patches = 0
    checked_patches = 0
    
    for x, y in coords:
        checked_patches += 1
        # Map high-res coordinates to the low-res quality mask coordinates
        x_start = int(x / D)
        y_start = int(y / D)
        x_end = int((x + patch_size) / D)
        y_end = int((y + patch_size) / D)
        
        # Slice mask
        patch_mask = good_mask[y_start:y_end, x_start:x_end]
        if patch_mask.size == 0:
            continue
            
        good_fraction = float(patch_mask.mean())
        if good_fraction >= min_tissue_fraction:
            # Crop patch at high resolution
            patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB")
            
            # Save patch: keep patient_id, slide_id, and coordinates in name
            filename = f"{patient_id}_{slide_id}_x{x}_y{y}.png"
            patch.save(out_dir / filename)
            
            # Phase 6: Run segmentations on the tile array
            tile_np = np.array(patch)
            tumor_mask, stroma_mask, tumor_area, stroma_area = segment_tumor_stroma(tile_np)
            
            # Compute ratio
            total_area = tumor_area + stroma_area
            tsr = tumor_area / total_area if total_area > 0 else 0.0
            
            # Generate mask visualization (Red: tumor, Blue: stroma, Black: background)
            mask_rgb = np.zeros_like(tile_np)
            mask_rgb[tumor_mask] = [255, 0, 0]
            mask_rgb[stroma_mask] = [0, 0, 255]
            
            mask_filename = f"{patient_id}_{slide_id}_x{x}_y{y}_mask.png"
            Image.fromarray(mask_rgb).save(out_dir / mask_filename)
            
            # Record tile details including patient ID, slide ID, coordinates, areas, and ratios
            tile_manifest_rows.append({
                "patient_id": patient_id,
                "slide_id": slide_id,
                "x": x,
                "y": y,
                "tumor_area": tumor_area,
                "stroma_area": stroma_area,
                "tumor_stroma_ratio": tsr,
                "tile_filename": filename,
                "mask_filename": mask_filename
            })
            
            kept_patches += 1
            
            if kept_patches >= max_patches:
                LOGGER.info("  Reached max patch count (%d) for slide %s.", max_patches, slide_path.name)
                break
                
    slide.close()
    LOGGER.info("  Slide %s: Extracted %d patches from %d checked grid locations.", slide_path.name, kept_patches, checked_patches)
    return kept_patches

def main() -> None:
    args = parse_args()
    configure_logging()
    
    LOGGER.info("Starting Phase 4 (Download) & Phase 5 (Quality Control / Tiling)...")
    LOGGER.info("Cohort directory: %s", args.cohort_dir.resolve())
    LOGGER.info("Database directory: %s", args.db_dir.resolve())
    LOGGER.info("Slides output directory: %s", args.slides_dir.resolve())
    LOGGER.info("Patches output directory: %s", args.patches_dir.resolve())
    
    args.slides_dir.mkdir(parents=True, exist_ok=True)
    args.patches_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Fetch cohort patients and slide metadata
    try:
        patient_ids = get_tnbc_patients(args.cohort_dir)
        slide_metadata = get_slide_metadata_for_patients(args.db_dir, patient_ids)
    except Exception as e:
        LOGGER.error("Failed to load cohort/slide metadata: %s", e)
        sys.exit(1)
        
    if slide_metadata.empty:
        LOGGER.error("No slides cataloged in standard database for this cohort. Exiting.")
        sys.exit(1)
        
    slide_manifest_rows = []
    patch_manifest_rows = []
    tile_manifest_rows = []
    
    # 2. Phase 4: Download slides
    LOGGER.info("Processing downloads for %d cataloged slides...", len(slide_metadata))
    
    max_workers = args.download_workers
    tqdm_positions = Queue()
    for idx in range(max_workers):
        tqdm_positions.put(idx + 1)
        
    lock = threading.Lock()
    download_counter = {"count": 0}
    
    def process_slide_download(row):
        patient_id = row["patient_id"]
        slide_id = row["slide_id"]
        file_name = row["file_name"]
        study = row["source_study"]
        
        slide_path = args.slides_dir / file_name
        download_status = "Not Attempted"
        
        # Check if already exists and passes OpenSlide loading check
        if slide_path.exists():
            tqdm.write(f"Found local file for {patient_id} ({file_name}). Verifying integrity...")
            if verify_slide_integrity(slide_path):
                tqdm.write(f"  Integrity check passed. Reusing local file: {file_name}.")
                download_status = "Already Exists"
            else:
                tqdm.write(f"  Local file {file_name} is corrupted or truncated. Deleting and queuing for download.")
                slide_path.unlink()
                
        # Download if needed
        if download_status == "Not Attempted":
            with lock:
                if args.max_downloads >= 0 and download_counter["count"] >= args.max_downloads:
                    tqdm.write(f"  Download cap reached ({args.max_downloads}). Skipping download for {file_name}.")
                    download_status = "Not Attempted - Cap Reached"
                else:
                    download_counter["count"] += 1
                    download_status = "Queued"
            
            if download_status == "Queued":
                pos = tqdm_positions.get()
                try:
                    download_gdc_file(slide_id, slide_path, position=pos, num_threads=args.chunk_workers)
                    if verify_slide_integrity(slide_path):
                        tqdm.write(f"  Integrity check passed on downloaded file: {file_name}.")
                        download_status = "Downloaded"
                    else:
                        tqdm.write(f"  Downloaded file {file_name} failed integrity check! Deleting.")
                        slide_path.unlink()
                        download_status = "Failed - Corrupt Download"
                        with lock:
                            download_counter["count"] -= 1
                except Exception as e:
                    tqdm.write(f"  Error downloading {file_name}: {e}")
                    download_status = f"Failed - Error: {type(e).__name__}"
                    with lock:
                        download_counter["count"] -= 1
                finally:
                    tqdm_positions.put(pos)
                    
        return {
            "patient_id": patient_id,
            "slide_id": slide_id,
            "file_name": file_name,
            "source_study": study,
            "download_status": download_status
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_slide_download, row): row for _, row in slide_metadata.iterrows()}
        
        with tqdm(total=len(slide_metadata), desc="Overall WSI Downloads", position=0, leave=True) as main_bar:
            for future in as_completed(futures):
                result = future.result()
                slide_manifest_rows.append(result)
                main_bar.update(1)
                
    # Save slide manifest
    slide_manifest_df = pd.DataFrame(slide_manifest_rows)
    slide_manifest_path = args.slides_dir / "slide_manifest.csv"
    slide_manifest_df.to_csv(slide_manifest_path, index=False)
    LOGGER.info("Saved WSI slide manifest to: %s", slide_manifest_path)
    
    # 3. Phase 5, 6 & 7: WSI Quality Control, Tissue Segmentation, and Tile Extraction
    LOGGER.info("Processing Quality Control, Segmentation & Tiling on available slides...")
    for _, row in slide_metadata.iterrows():
        patient_id = row["patient_id"]
        slide_id = row["slide_id"]
        file_name = row["file_name"]
        
        slide_path = args.slides_dir / file_name
        patch_out_dir = args.patches_dir / patient_id
        
        if not slide_path.exists():
            LOGGER.warning("Skipping QC/Tiling for patient %s: Slide file %s does not exist locally.", patient_id, file_name)
            patch_manifest_rows.append({
                "patient_id": patient_id,
                "slide_file_name": file_name,
                "total_patches_extracted": 0,
                "status": "Skipped - Slide Missing"
            })
            continue
            
        LOGGER.info("Analyzing quality, segmenting, and tiling slide: %s for patient %s...", file_name, patient_id)
        try:
            # Step 1-4: Quality mask computation
            good_mask, D, img_low = compute_quality_masks(
                slide_path, 
                downsample_level=args.downsample_level, 
                blur_threshold=args.blur_threshold
            )
            
            # Step 5: Tiling and segmentation on good tissue regions
            patches_extracted = extract_quality_patches(
                slide_path,
                patch_out_dir,
                good_mask,
                D,
                patient_id=patient_id,
                slide_id=slide_id,
                tile_manifest_rows=tile_manifest_rows,
                patch_size=args.patch_size,
                min_tissue_fraction=args.min_tissue_fraction,
                max_patches=args.max_patches_per_slide
            )
            
            status = "Completed" if patches_extracted > 0 else "No Good Tissue Found"
            patch_manifest_rows.append({
                "patient_id": patient_id,
                "slide_file_name": file_name,
                "total_patches_extracted": patches_extracted,
                "status": status
            })
        except Exception as e:
            LOGGER.error("Failed to run quality control, segmentation, or tiling for slide %s: %s", file_name, e, exc_info=True)
            patch_manifest_rows.append({
                "patient_id": patient_id,
                "slide_file_name": file_name,
                "total_patches_extracted": 0,
                "status": f"Failed - Error: {type(e).__name__}"
            })
            
    # Save patch level manifest
    patch_manifest_df = pd.DataFrame(patch_manifest_rows)
    patch_manifest_path = args.patches_dir / "patch_manifest.csv"
    patch_manifest_df.to_csv(patch_manifest_path, index=False)
    LOGGER.info("Saved patch processing manifest to: %s", patch_manifest_path)

    # Save tile level manifest with Patient ID, Slide ID, Coordinates, areas, and ratios
    if tile_manifest_rows:
        tile_manifest_df = pd.DataFrame(tile_manifest_rows)
    else:
        tile_manifest_df = pd.DataFrame(columns=[
            "patient_id", "slide_id", "x", "y", 
            "tumor_area", "stroma_area", "tumor_stroma_ratio", 
            "tile_filename", "mask_filename"
        ])
    tile_manifest_path = args.patches_dir / "tile_manifest.csv"
    tile_manifest_df.to_csv(tile_manifest_path, index=False)
    LOGGER.info("Saved tile level manifest to: %s", tile_manifest_path)
    
    # 4. Display Report
    total_cohort = len(slide_metadata)
    already_exists = sum(1 for r in slide_manifest_rows if r["download_status"] == "Already Exists")
    downloaded = sum(1 for r in slide_manifest_rows if r["download_status"] == "Downloaded")
    failed = sum(1 for r in slide_manifest_rows if "Failed" in r["download_status"])
    capped = sum(1 for r in slide_manifest_rows if "Cap Reached" in r["download_status"])
    
    total_patches = sum(r["total_patches_extracted"] for r in patch_manifest_rows)
    slides_tiled = sum(1 for r in patch_manifest_rows if r["total_patches_extracted"] > 0)
    
    report = f"""
======================================================================
PHASE 4 & 5 WSI DOWNLOAD & QUALITY CONTROL COMPLETE
======================================================================
Slide Manifest Location:  {slide_manifest_path.resolve()}
Patch Manifest Location:  {patch_manifest_path.resolve()}
Cohort Slides Cataloged:  {total_cohort}
Already Available:        {already_exists}
New Slides Downloaded:    {downloaded}
Downloads Capped:         {capped}
Failed Downloads:         {failed}
----------------------------------------------------------------------
Slides Tiled Successfully: {slides_tiled}
Total Patches Extracted:   {total_patches}
Patches Save Directory:   {args.patches_dir.resolve()}
======================================================================
"""
    print(report)
    LOGGER.info("WSI pipeline execution completed.")

if __name__ == "__main__":
    main()
