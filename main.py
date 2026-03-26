#!/usr/bin/env python3
"""
TNBC WSI Pipeline: Complete pipeline with comprehensive logging.
Downloads slides from GDC, extracts patches, and analyzes sFRP4 correlations.
"""

import json
import logging
import os
import re
import ssl
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from skimage import color
from tqdm.auto import tqdm
from xgboost import XGBClassifier

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

def setup_logging(log_file: Optional[Path] = None, level=logging.DEBUG) -> logging.Logger:
    """Configure comprehensive logging to console and file."""
    logger = logging.getLogger("TNBC_WSI_Pipeline")
    logger.setLevel(level)
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Console handler with detailed format
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_format = logging.Formatter(
            fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
        logger.info(f"Log file: {log_file}")
    
    return logger

logger = setup_logging(log_file=Path("output/results/pipeline.log"))

# ============================================================================
# CONSTANTS & CONFIGURATION
# ============================================================================

GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data"
TCGA_PATIENT_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")

# Pipeline configuration
CONFIG = {
    "project_id": "TCGA-BRCA",
    "gdc_token": None,
    "patch_size": 2000,
    "max_patches_per_patient": 100,
    "min_tissue_fraction": 0.30,
    "max_white_fraction": 0.80,
    "min_std": 0.03,
    "target_wsi_downloads": 30,
    "max_candidate_patients": 300,
    "max_workers": 6,
    "progress_every_mb": 50,
    "tumor_tissue_fraction_cutoff": 0.65,
    "xgb_test_size": 0.20,
    "xgb_random_state": 42,
    "patchpredictor_batch_size": 4,
    "patchpredictor_num_loader_workers": 0,
    "patchpredictor_model_name": "resnet18-kather100k",
    "patchpredictor_fallback_model_name": "resnet50-kather100k",
    "patchpredictor_init_retries": 3,
    "patchpredictor_retry_delay_sec": 5,
    "patchpredictor_weights_path": None,
    "use_tissue_filter": True,
    "tissue_gray_threshold": 0.85,
    "min_tissue_fraction_filter": 0.05,
    "ssl_ca_bundle": None,
    
    # Paths
    "slides_dir": Path("output/wsi"),
    "patches_root": Path("output/patches_2000"),
    "results_dir": Path("output/results"),
    "data_dir": Path("data"),
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def normalize_patient_id(x: str) -> Optional[str]:
    """Extract TCGA patient ID from string."""
    logger.debug(f"Normalizing patient ID: {x}")
    m = TCGA_PATIENT_RE.search(str(x).upper())
    result = m.group(0) if m else None
    if result:
        logger.debug(f"  -> {result}")
    else:
        logger.debug(f"  -> No match")
    return result


def _fmt_bytes(num_bytes: int | float) -> str:
    """Format bytes to human-readable format."""
    num = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num < 1024 or unit == "TB":
            return f"{num:.2f} {unit}"
        num /= 1024.0
    return f"{num_bytes} B"


def _white_and_tissue_fractions(rgb: np.ndarray) -> Tuple[float, float]:
    """Calculate white and tissue fractions in RGB patch."""
    gray = color.rgb2gray(rgb)
    white_fraction = float((gray > 0.95).mean())
    tissue_fraction = float((gray < 0.85).mean())
    return white_fraction, tissue_fraction


def is_cell_rich_patch(
    rgb: np.ndarray,
    min_tissue_fraction: float = 0.30,
    max_white_fraction: float = 0.80,
    min_std: float = 0.03,
) -> bool:
    """Check if patch is cell-rich (good quality)."""
    white_fraction, tissue_fraction = _white_and_tissue_fractions(rgb)
    gray_std = float(color.rgb2gray(rgb).std())
    
    if tissue_fraction < min_tissue_fraction:
        logger.debug(f"  Rejected: tissue_fraction {tissue_fraction:.3f} < {min_tissue_fraction}")
        return False
    if white_fraction > max_white_fraction:
        logger.debug(f"  Rejected: white_fraction {white_fraction:.3f} > {max_white_fraction}")
        return False
    if gray_std < min_std:
        logger.debug(f"  Rejected: gray_std {gray_std:.6f} < {min_std}")
        return False
    
    return True

# ============================================================================
# GDC API FUNCTIONS
# ============================================================================

def gdc_find_wsi_for_patient(
    patient_id: str, 
    project_id: str = "TCGA-BRCA"
) -> Optional[dict]:
    """Query GDC API to find WSI (slide image) for patient."""
    patient_id = normalize_patient_id(patient_id)
    if patient_id is None:
        logger.warning("Invalid patient ID format")
        return None

    logger.info(f"[GDC] Querying WSI for patient {patient_id}")
    
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.submitter_id", "value": [patient_id]}},
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [project_id]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
        ],
    }

    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,cases.submitter_id,cases.samples.sample_type",
        "format": "JSON",
        "size": "100",
    }

    try:
        t0 = time.time()
        resp = requests.get(GDC_FILES_ENDPOINT, params=params, timeout=(20, 90))
        resp.raise_for_status()
        elapsed = time.time() - t0
        
        hits = resp.json().get("data", {}).get("hits", [])
        logger.info(f"[GDC] Query completed in {elapsed:.1f}s. Found {len(hits)} hits")
        
        if not hits:
            logger.warning(f"[GDC] No slides found for {patient_id}")
            return None

        slide_hits = [
            h for h in hits
            if str(h.get("file_name", "")).lower().endswith((".svs", ".tif", ".tiff", ".ndpi"))
        ]
        logger.info(f"[GDC] Filtered to {len(slide_hits)} slide files")
        
        if not slide_hits:
            logger.warning(f"[GDC] No compatible slide formats found")
            return None

        def rank_key(hit: dict):
            sample_types = []
            for c in hit.get("cases", []):
                for s in c.get("samples", []):
                    sample_types.append(str(s.get("sample_type", "")).lower())
            has_primary = any("primary tumor" in s for s in sample_types)
            return (0 if has_primary else 1, str(hit.get("file_name", "")).lower())

        slide_hits.sort(key=rank_key)
        top = slide_hits[0]
        file_name = top.get('file_name', top.get('file_id', 'NA'))
        file_id = top.get('file_id', 'NA')
        logger.info(f"[GDC] Selected file: {file_name} (ID: {file_id})")
        return top
        
    except requests.exceptions.RequestException as e:
        logger.error(f"[GDC] API request failed: {e}")
        return None
    except Exception as e:
        logger.error(f"[GDC] Unexpected error: {e}", exc_info=True)
        return None


def download_gdc_file(
    file_id: str,
    out_path: Path,
    token: Optional[str] = None,
    progress_every_mb: int = 100,
) -> Optional[Path]:
    """Download file from GDC API."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    if out_path.exists() and out_path.stat().st_size > 0:
        file_size = _fmt_bytes(out_path.stat().st_size)
        logger.info(f"[DL] Reusing existing file: {out_path.name} ({file_size})")
        return out_path

    headers = {}
    if token:
        headers["X-Auth-Token"] = token

    url = f"{GDC_DATA_ENDPOINT}/{file_id}"
    logger.info(f"[DL] Starting download: {out_path.name}")
    logger.debug(f"[DL] URL: {url}")
    
    try:
        with requests.get(url, headers=headers, stream=True, timeout=(20, 240)) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            if total > 0:
                logger.info(f"[DL] Expected size: {_fmt_bytes(total)}")
            else:
                logger.info("[DL] Expected size: unknown")

            downloaded = 0
            next_report = progress_every_mb * 1024 * 1024
            t0 = time.time()
            
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)

                    if downloaded >= next_report:
                        elapsed = max(time.time() - t0, 1e-6)
                        speed = downloaded / elapsed
                        if total > 0:
                            pct = 100.0 * downloaded / total
                            logger.info(
                                f"[DL] {out_path.name}: {pct:5.1f}% ({_fmt_bytes(downloaded)}/{_fmt_bytes(total)}) @ {_fmt_bytes(speed)}/s"
                            )
                        else:
                            logger.info(f"[DL] {out_path.name}: {_fmt_bytes(downloaded)} @ {_fmt_bytes(speed)}/s")
                        next_report += progress_every_mb * 1024 * 1024

            elapsed = time.time() - t0
            speed = downloaded / elapsed if elapsed > 0 else 0
            logger.info(
                f"[DL] Completed {out_path.name}: {_fmt_bytes(downloaded)} in {elapsed:.1f}s (avg {_fmt_bytes(speed)}/s)"
            )
            return out_path
            
    except requests.exceptions.RequestException as e:
        logger.error(f"[DL] Download failed: {e}")
        if out_path.exists():
            out_path.unlink()
        return None
    except Exception as e:
        logger.error(f"[DL] Unexpected error: {e}", exc_info=True)
        if out_path.exists():
            out_path.unlink()
        return None

# ============================================================================
# PATCH EXTRACTION
# ============================================================================

def extract_wsi_patches(
    slide_path: Path,
    out_dir: Path,
    patch_size: int = 2000,
    max_patches: int = 100,
    min_tissue_fraction: float = 0.30,
    max_white_fraction: float = 0.80,
    min_std: float = 0.03,
) -> list[Path]:
    """Extract patches from WSI slide."""
    try:
        import openslide
    except ImportError:
        logger.error("openslide not installed. Install with: pip install openslide-python")
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[PATCH] Opening slide: {slide_path.name}")
    
    try:
        slide = openslide.OpenSlide(str(slide_path))
    except Exception as e:
        logger.error(f"[PATCH] Failed to open slide: {e}", exc_info=True)
        return []
    
    try:
        width, height = slide.dimensions
        logger.info(f"[PATCH] Slide dimensions: {width} x {height}")

        xs = list(range(0, width, patch_size))
        ys = list(range(0, height, patch_size))
        logger.info(f"[PATCH] Will check {len(xs)} * {len(ys)} = {len(xs) * len(ys)} potential patch locations")

        kept = []
        checked = 0
        skipped = {"too_white": 0, "low_tissue": 0, "low_std": 0}
        
        for y_idx, y in enumerate(ys):
            for x_idx, x in enumerate(xs):
                checked += 1
                read_w = min(patch_size, width - x)
                read_h = min(patch_size, height - y)
                
                try:
                    patch = slide.read_region((int(x), int(y)), 0, (read_w, read_h)).convert("RGB")
                    rgb = np.asarray(patch)

                    if read_w != patch_size or read_h != patch_size:
                        canvas = Image.new("RGB", (patch_size, patch_size), (255, 255, 255))
                        canvas.paste(patch, (0, 0))
                        patch = canvas
                        rgb = np.asarray(patch)

                    white_fraction, tissue_fraction = _white_and_tissue_fractions(rgb)
                    gray_std = float(color.rgb2gray(rgb).std())
                    
                    # Detailed logging for first few patches
                    if checked <= 5:
                        logger.debug(
                            f"[PATCH] Patch ({x_idx},{y_idx}): tissue={tissue_fraction:.3f}, "
                            f"white={white_fraction:.3f}, std={gray_std:.6f}"
                        )
                    
                    if not is_cell_rich_patch(
                        rgb,
                        min_tissue_fraction=min_tissue_fraction,
                        max_white_fraction=max_white_fraction,
                        min_std=min_std,
                    ):
                        if tissue_fraction < min_tissue_fraction:
                            skipped["low_tissue"] += 1
                        elif white_fraction > max_white_fraction:
                            skipped["too_white"] += 1
                        elif gray_std < min_std:
                            skipped["low_std"] += 1
                        continue

                    out_name = f"patch_x{x}_y{y}_tf{tissue_fraction:.2f}_wf{white_fraction:.2f}.png"
                    out_path = out_dir / out_name
                    patch.save(out_path)
                    kept.append(out_path)

                    if len(kept) % 10 == 0:
                        logger.info(
                            f"[PATCH] Kept {len(kept)} patches so far (checked {checked} locations)"
                        )

                    if len(kept) >= max_patches:
                        logger.info(f"[PATCH] Reached max_patches={max_patches}. Stopping.")
                        return kept
                        
                except Exception as e:
                    logger.warning(f"[PATCH] Error processing patch at ({x},{y}): {e}")
                    continue

        logger.info(
            f"[PATCH] Done. Kept {len(kept)} patches after checking {checked} locations. "
            f"Skipped: low_tissue={skipped['low_tissue']}, too_white={skipped['too_white']}, "
            f"low_std={skipped['low_std']}"
        )
        return kept
        
    finally:
        slide.close()
        logger.debug("[PATCH] Slide closed")


# ============================================================================
# DATA LOADING
# ============================================================================

def load_sfrp4_expression() -> pd.DataFrame:
    """Load and process sFRP4 expression data."""
    logger.info("Loading sFRP4 expression data")
    mrna_path = CONFIG["data_dir"] / "data_mrna_seq_v2_rsem.csv"
    
    if not mrna_path.exists():
        logger.error(f"mRNA file not found: {mrna_path}")
        return pd.DataFrame()
    
    try:
        expr = pd.read_csv(mrna_path)
        logger.info(f"Loaded expression matrix: {expr.shape}")
        
        expr = expr.set_index("Hugo_Symbol")
        logger.info(f"Expression matrix indexed by gene symbol")
        
        if "SFRP4" not in expr.index:
            logger.error("SFRP4 not found in expression matrix")
            return pd.DataFrame()
        
        sfrp4 = expr.loc["SFRP4"]
        logger.info(f"Extracted SFRP4: {len(sfrp4)} samples")
        
        sfrp4_df = sfrp4.reset_index()
        sfrp4_df.columns = ["sample_id", "SFRP4"]
        sfrp4_df["patient_id"] = sfrp4_df["sample_id"].apply(normalize_patient_id)
        sfrp4_df = sfrp4_df.dropna(subset=["patient_id"])
        sfrp4_df["SFRP4"] = pd.to_numeric(sfrp4_df["SFRP4"], errors="coerce")
        sfrp4_df = (
            sfrp4_df.dropna(subset=["SFRP4"]) 
            .groupby("patient_id", as_index=False)["SFRP4"]
            .mean()
        )
        logger.info(f"Formatted sFRP4 patient dataframe: {sfrp4_df.shape}")
        return sfrp4_df
        
    except Exception as e:
        logger.error(f"Failed to load sFRP4 expression: {e}", exc_info=True)
        return pd.DataFrame()


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def get_candidate_patients_from_expression(max_candidates: int) -> list[str]:
    """Extract candidate TCGA patient IDs from expression matrix header."""
    mrna_path = CONFIG["data_dir"] / "data_mrna_seq_v2_rsem.csv"
    expr_header = pd.read_csv(mrna_path, nrows=1).columns.tolist()
    auto_ids = []
    for col in expr_header:
        pid = normalize_patient_id(col)
        if pid is not None:
            auto_ids.append(pid)
    unique_ids = sorted(set(auto_ids))
    return unique_ids[:max_candidates]


def _configure_ssl_for_model_downloads() -> None:
    """Configure a CA bundle for urllib/torch model downloads."""
    custom_ca = CONFIG.get("ssl_ca_bundle")
    ca_path: Optional[str] = None

    if custom_ca:
        custom_path = Path(str(custom_ca)).expanduser()
        if custom_path.exists():
            ca_path = str(custom_path)
            logger.info(f"Using custom CA bundle: {custom_path}")
        else:
            logger.warning(f"Configured ssl_ca_bundle does not exist: {custom_path}")

    if ca_path is None:
        try:
            import certifi

            ca_path = certifi.where()
            logger.info(f"Using certifi CA bundle: {ca_path}")
        except Exception as exc:
            logger.warning(f"certifi unavailable; continuing with system certificates: {exc}")
            return

    os.environ["SSL_CERT_FILE"] = ca_path
    os.environ["REQUESTS_CA_BUNDLE"] = ca_path
    os.environ["CURL_CA_BUNDLE"] = ca_path

    try:
        ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=ca_path)
    except Exception as exc:
        logger.warning(f"Could not override default HTTPS context: {exc}")


def _configure_cpu_runtime_stability() -> None:
    """Reduce native runtime instability risk on macOS CPU inference."""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    try:
        import cv2

        cv2.setNumThreads(0)
    except Exception:
        pass

    try:
        import torch

        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)
    except Exception as exc:
        logger.warning(f"Unable to enforce torch thread limits: {exc}")


def _maybe_convert_weights_for_tiatoolbox(weights_path: Path) -> Path:
    """Convert torchvision-style ResNet state_dict keys to TIAToolbox CNNModel keys if needed."""
    try:
        import torch
    except Exception as exc:
        logger.warning(f"Cannot import torch for weight conversion: {exc}")
        return weights_path

    try:
        raw_obj = torch.load(str(weights_path), map_location="cpu")
    except Exception as exc:
        logger.warning(f"Could not read weights file {weights_path}: {exc}")
        return weights_path

    if isinstance(raw_obj, dict) and "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], dict):
        state_dict = raw_obj["state_dict"]
    elif isinstance(raw_obj, dict):
        state_dict = raw_obj
    else:
        logger.warning("Unsupported weights format. Expected dict/state_dict.")
        return weights_path

    has_tia_keys = any(str(k).startswith("feat_extract.") for k in state_dict.keys())
    if has_tia_keys:
        return weights_path

    remap = {
        "conv1": "feat_extract.0",
        "bn1": "feat_extract.1",
        "layer1": "feat_extract.4",
        "layer2": "feat_extract.5",
        "layer3": "feat_extract.6",
        "layer4": "feat_extract.7",
        "fc": "classifier",
    }

    converted: dict[str, Any] = {}
    for key, value in state_dict.items():
        k = str(key)
        if k.startswith("module."):
            k = k[len("module.") :]

        new_key = None
        for src_prefix, dst_prefix in remap.items():
            if k == src_prefix or k.startswith(f"{src_prefix}."):
                suffix = k[len(src_prefix) :]
                new_key = f"{dst_prefix}{suffix}"
                break

        if new_key is None:
            new_key = k

        converted[new_key] = value

    converted_path = weights_path.with_name(f"{weights_path.stem}.tiatoolbox.pth")
    try:
        torch.save(converted, str(converted_path))
        logger.info(f"Converted weights saved for TIAToolbox: {converted_path}")
        return converted_path
    except Exception as exc:
        logger.warning(f"Failed to save converted weights: {exc}")
        return weights_path


def _passes_tissue_filter(
    patch_path: Path,
    use_tissue_filter: bool,
    gray_threshold: float,
    min_tissue_fraction: float,
) -> bool:
    """Optional tissue filtering using grayscale thresholding."""
    if not use_tissue_filter:
        return True

    try:
        rgb = np.asarray(Image.open(patch_path).convert("RGB"))
        gray = color.rgb2gray(rgb)
        tissue_fraction = float((gray < gray_threshold).mean())
        return tissue_fraction >= min_tissue_fraction
    except Exception as exc:
        logger.warning(f"Tissue filter failed for {patch_path.name}: {exc}")
        return False


def _is_readable_image(patch_path: Path) -> bool:
    """Return True if the image exists and can be opened/decoded."""
    if not patch_path.exists():
        logger.warning(f"Missing patch image: {patch_path}")
        return False
    try:
        with Image.open(patch_path) as img:
            img.convert("RGB")
        return True
    except Exception as exc:
        logger.warning(f"Corrupt/unreadable patch image {patch_path}: {exc}")
        return False


def _extract_patch_xy(patch_path: Path) -> Optional[tuple[int, int]]:
    """Parse x/y coordinates from patch filename pattern: patch_x{X}_y{Y}_*.png."""
    m = re.search(r"_x(\d+)_y(\d+)_|^patch_x(\d+)_y(\d+)_", patch_path.stem)
    if not m:
        return None
    nums = [g for g in m.groups() if g is not None]
    if len(nums) < 2:
        return None
    return int(nums[0]), int(nums[1])


def _compute_til_density_proxy(
    patch_paths: list[Path],
    labels: list[str],
) -> float:
    """Estimate TIL density as stromal-tumor interface density on patch grid."""
    if not patch_paths or len(patch_paths) != len(labels):
        return float("nan")

    coord_to_label: dict[tuple[int, int], str] = {}
    for p, lbl in zip(patch_paths, labels):
        xy = _extract_patch_xy(p)
        if xy is not None:
            coord_to_label[xy] = lbl

    if len(coord_to_label) < 2:
        return float("nan")

    unique_x = sorted({xy[0] for xy in coord_to_label})
    unique_y = sorted({xy[1] for xy in coord_to_label})
    if len(unique_x) < 2 or len(unique_y) < 2:
        return float("nan")

    dx = min(np.diff(unique_x)) if len(unique_x) > 1 else 0
    dy = min(np.diff(unique_y)) if len(unique_y) > 1 else 0
    if dx <= 0 or dy <= 0:
        return float("nan")

    stromal_interface = 0
    stromal_total = 0
    for (x, y), lbl in coord_to_label.items():
        if lbl != "STR":
            continue
        stromal_total += 1
        has_tumor_neighbor = False
        for ox in (-dx, 0, dx):
            for oy in (-dy, 0, dy):
                if ox == 0 and oy == 0:
                    continue
                n_lbl = coord_to_label.get((x + ox, y + oy))
                if n_lbl == "TUM":
                    has_tumor_neighbor = True
                    break
            if has_tumor_neighbor:
                break
        if has_tumor_neighbor:
            stromal_interface += 1

    if stromal_total == 0:
        return 0.0
    return float(stromal_interface / stromal_total)


def _compute_spatial_arrangement_score(
    patch_paths: list[Path],
    labels: list[str],
) -> float:
    """Compute local tumor-stroma mixing score from neighboring patch-label pairs."""
    if not patch_paths or len(patch_paths) != len(labels):
        return float("nan")

    coord_to_label: dict[tuple[int, int], str] = {}
    for p, lbl in zip(patch_paths, labels):
        xy = _extract_patch_xy(p)
        if xy is not None:
            coord_to_label[xy] = lbl

    if len(coord_to_label) < 2:
        return float("nan")

    unique_x = sorted({xy[0] for xy in coord_to_label})
    unique_y = sorted({xy[1] for xy in coord_to_label})
    if len(unique_x) < 2 and len(unique_y) < 2:
        return float("nan")

    dx = min(np.diff(unique_x)) if len(unique_x) > 1 else 0
    dy = min(np.diff(unique_y)) if len(unique_y) > 1 else 0
    neighbors = []
    if dx > 0:
        neighbors.append((dx, 0))
    if dy > 0:
        neighbors.append((0, dy))
    if not neighbors:
        return float("nan")

    total_pairs = 0
    mixed_pairs = 0
    for (x, y), lbl in coord_to_label.items():
        for ox, oy in neighbors:
            n_lbl = coord_to_label.get((x + ox, y + oy))
            if n_lbl is None:
                continue
            total_pairs += 1
            if n_lbl != lbl:
                mixed_pairs += 1

    if total_pairs == 0:
        return float("nan")
    return float(mixed_pairs / total_pairs)


def classify_patches_with_patch_predictor(
    patient_patch_map: dict[str, list[Path]],
    batch_size: int = 4,
    use_tissue_filter: bool = True,
    tissue_gray_threshold: float = 0.85,
    min_tissue_fraction_filter: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, list[Path]]]:
    """Classify patches with ResNet18 and derive TSR plus histology proxy metrics."""
    logger.info("Running pure torchvision ResNet-18 patch classification on CPU")
    logger.info(
        "Additional outputs are proxy metrics from patch-level patterns: "
        "TIL density, Ki67 index, mitotic count, spatial arrangement, nuclear atypia"
    )
    _configure_cpu_runtime_stability()
    try:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
    except Exception as exc:
        raise RuntimeError(f"torchvision ResNet18 import failed: {exc}") from exc

    try:
        weights_enum = ResNet18_Weights.DEFAULT
        preprocess = weights_enum.transforms()
        model = resnet18(weights=weights_enum)

        custom_weights = CONFIG.get("patchpredictor_weights_path")
        if custom_weights:
            weights_path = Path(str(custom_weights)).expanduser()
            if not weights_path.exists():
                raise RuntimeError(f"Configured resnet18 weights not found: {weights_path}")

            raw_obj = torch.load(str(weights_path), map_location="cpu")
            if isinstance(raw_obj, dict) and "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], dict):
                state_dict = raw_obj["state_dict"]
            elif isinstance(raw_obj, dict):
                state_dict = raw_obj
            else:
                raise RuntimeError("Unsupported checkpoint format. Expected dict/state_dict.")

            normalized_state = {
                (str(k)[len("module.") :] if str(k).startswith("module.") else str(k)): v
                for k, v in state_dict.items()
            }

            if "fc.weight" in normalized_state and hasattr(normalized_state["fc.weight"], "shape"):
                out_features = int(normalized_state["fc.weight"].shape[0])
                if out_features != model.fc.out_features:
                    model.fc = torch.nn.Linear(model.fc.in_features, out_features)

            missing, unexpected = model.load_state_dict(normalized_state, strict=False)
            logger.info(
                f"Loaded custom torchvision ResNet18 checkpoint: {weights_path} "
                f"(missing_keys={len(missing)}, unexpected_keys={len(unexpected)})"
            )

        # Use pooled 512-D penultimate features for unsupervised tumor/stroma separation.
        model.fc = torch.nn.Identity()
        model.eval()
    except Exception as exc:
        raise RuntimeError(f"ResNet18 initialization failed: {exc}") from exc

    seg_rows: list[dict[str, Any]] = []
    stromal_patch_map: dict[str, list[Path]] = {}
    overall_tumor = 0
    overall_stroma = 0

    for patient_id, patch_paths in patient_patch_map.items():
        tumor_count = 0
        stroma_count = 0
        stromal_paths: list[Path] = []

        valid_paths: list[Path] = []
        total_patient_patches = len(patch_paths)
        for idx, patch_path in enumerate(patch_paths, start=1):
            print(f"[{patient_id}] analyzing patch {idx}/{total_patient_patches}: {patch_path.name}")
            if not _passes_tissue_filter(
                patch_path,
                use_tissue_filter=use_tissue_filter,
                gray_threshold=tissue_gray_threshold,
                min_tissue_fraction=min_tissue_fraction_filter,
            ):
                continue
            if _is_readable_image(patch_path):
                valid_paths.append(patch_path)

        if not valid_paths:
            logger.warning(f"No valid patches available for patient {patient_id}")
            seg_rows.append(
                {
                    "patient_id": patient_id,
                    "tumor_patch_count": 0,
                    "stroma_patch_count": 0,
                    "tumor_stroma_ratio": np.nan,
                    "til_density": np.nan,
                    "ki67_index": np.nan,
                    "mitotic_count": np.nan,
                    "spatial_arrangement": np.nan,
                    "nuclear_atypia": np.nan,
                }
            )
            stromal_patch_map[patient_id] = []
            continue

        feature_rows: list[np.ndarray] = []
        tissue_fractions: list[float] = []
        nuclear_densities: list[float] = []
        mitotic_scores: list[float] = []
        batch_tensors = []
        batch_paths = []

        with torch.no_grad():
            for patch_path in valid_paths:
                with Image.open(patch_path) as img:
                    rgb_img = img.convert("RGB")
                    rgb_arr = np.asarray(rgb_img)
                    gray = color.rgb2gray(rgb_arr)
                    tissue_fractions.append(float((gray < tissue_gray_threshold).mean()))

                    # Simple morphology-like proxies extracted from RGB patch content.
                    blue = rgb_arr[:, :, 2].astype(np.float32)
                    red = rgb_arr[:, :, 0].astype(np.float32)
                    green = rgb_arr[:, :, 1].astype(np.float32)
                    nuclei_like_mask = (blue > (1.05 * red)) & (blue > (1.02 * green)) & (gray < 0.85)
                    nuclear_densities.append(float(nuclei_like_mask.mean()))

                    gy, gx = np.gradient(gray)
                    grad_mag = np.sqrt(gx * gx + gy * gy)
                    mitotic_scores.append(float(np.percentile(grad_mag, 90)))

                    tensor = preprocess(rgb_img)
                    batch_tensors.append(tensor)
                    batch_paths.append(patch_path)

                if len(batch_tensors) >= max(1, int(batch_size)):
                    batch = torch.stack(batch_tensors, dim=0)
                    feats = model(batch)
                    feature_rows.extend(feats.detach().cpu().numpy())
                    batch_tensors.clear()
                    batch_paths.clear()

            if batch_tensors:
                batch = torch.stack(batch_tensors, dim=0)
                feats = model(batch)
                feature_rows.extend(feats.detach().cpu().numpy())

        if len(feature_rows) != len(valid_paths):
            raise RuntimeError("ResNet18 feature extraction count mismatch")

        patch_labels: list[str] = []

        if len(valid_paths) == 1:
            only_tf = tissue_fractions[0]
            only_label = "TUM" if only_tf >= float(CONFIG.get("tumor_tissue_fraction_cutoff", 0.65)) else "STR"
            patch_labels = [only_label]
            if only_label == "TUM":
                tumor_count += 1
                overall_tumor += 1
            else:
                stroma_count += 1
                overall_stroma += 1
                stromal_paths.append(valid_paths[0])
            logger.info(f"{valid_paths[0].name}: {only_label} (single-patch fallback)")
        else:
            feats_arr = np.asarray(feature_rows, dtype=np.float32)
            km = KMeans(n_clusters=2, random_state=int(CONFIG.get("xgb_random_state", 42)), n_init=10)
            cluster_ids = km.fit_predict(feats_arr)

            cluster_mean_tf: dict[int, float] = {}
            for cluster_id in (0, 1):
                idxs = np.where(cluster_ids == cluster_id)[0]
                if len(idxs) == 0:
                    cluster_mean_tf[cluster_id] = 0.0
                else:
                    cluster_mean_tf[cluster_id] = float(np.mean([tissue_fractions[i] for i in idxs]))

            tumor_cluster = max(cluster_mean_tf, key=cluster_mean_tf.get)

            for idx, (patch_path, cluster_id) in enumerate(zip(valid_paths, cluster_ids), start=1):
                label = "TUM" if int(cluster_id) == int(tumor_cluster) else "STR"
                patch_labels.append(label)
                logger.info(
                    f"{patch_path.name}: {label} | cluster={int(cluster_id)} "
                    f"mean_tissue={cluster_mean_tf[int(cluster_id)]:.3f}"
                )
                print(f"[{patient_id}] result {idx}/{len(valid_paths)}: {patch_path.name} -> {label}")

                if label == "TUM":
                    tumor_count += 1
                    overall_tumor += 1
                else:
                    stroma_count += 1
                    overall_stroma += 1
                    stromal_paths.append(patch_path)

        logger.info(
            f"Patient {patient_id} final counts -> Tumor: {tumor_count}, Stroma: {stroma_count}"
        )

        total = tumor_count + stroma_count
        tsr = float(stroma_count / total) if total > 0 else np.nan

        is_tumor = np.asarray([lbl == "TUM" for lbl in patch_labels], dtype=bool)
        tumor_nuclear = np.asarray([nuclear_densities[i] for i in range(len(patch_labels)) if is_tumor[i]], dtype=float)
        tumor_mitotic = np.asarray([mitotic_scores[i] for i in range(len(patch_labels)) if is_tumor[i]], dtype=float)
        tumor_feats = np.asarray([feature_rows[i] for i in range(len(patch_labels)) if is_tumor[i]], dtype=np.float32)

        if tumor_nuclear.size > 0:
            ki67_thresh = float(np.quantile(tumor_nuclear, 0.75))
            ki67_index = float(np.mean(tumor_nuclear >= ki67_thresh))
        else:
            ki67_index = np.nan

        if tumor_mitotic.size > 0:
            mitotic_thresh = float(np.quantile(tumor_mitotic, 0.80))
            mitotic_count = float(np.sum(tumor_mitotic >= mitotic_thresh))
        else:
            mitotic_count = np.nan

        if tumor_feats.ndim == 2 and tumor_feats.shape[0] >= 2:
            nuclear_atypia = float(np.mean(np.std(tumor_feats, axis=0)))
        elif tumor_feats.ndim == 2 and tumor_feats.shape[0] == 1:
            nuclear_atypia = 0.0
        else:
            nuclear_atypia = np.nan

        til_density = _compute_til_density_proxy(valid_paths, patch_labels)
        if np.isnan(til_density):
            til_density = tsr

        spatial_arrangement = _compute_spatial_arrangement_score(valid_paths, patch_labels)

        seg_rows.append(
            {
                "patient_id": patient_id,
                "tumor_patch_count": tumor_count,
                "stroma_patch_count": stroma_count,
                "tumor_stroma_ratio": tsr,
                "til_density": float(til_density) if not np.isnan(til_density) else np.nan,
                "ki67_index": float(ki67_index) if not np.isnan(ki67_index) else np.nan,
                "mitotic_count": float(mitotic_count) if not np.isnan(mitotic_count) else np.nan,
                "spatial_arrangement": float(spatial_arrangement) if not np.isnan(spatial_arrangement) else np.nan,
                "nuclear_atypia": float(nuclear_atypia) if not np.isnan(nuclear_atypia) else np.nan,
            }
        )
        stromal_patch_map[patient_id] = stromal_paths

    logger.info(f"Final counts across all patients -> Tumor: {overall_tumor}, Stroma: {overall_stroma}")
    print("\nFinal counts:")
    print(f"Tumor: {overall_tumor}")
    print(f"Stroma: {overall_stroma}")

    seg_df = pd.DataFrame(seg_rows).set_index("patient_id")
    return seg_df, stromal_patch_map


def classify_patches_with_tiatoolbox(
    patient_patch_map: dict[str, list[Path]],
    tumor_tissue_fraction_cutoff: float,
) -> tuple[pd.DataFrame, dict[str, list[Path]]]:
    """Classify patches as Tumor/Stroma using TIAToolbox TissueMasker with a density heuristic."""
    logger.info("Running TIAToolbox tissue segmentation on patches")

    try:
        from tiatoolbox.tools.tissuemask import OtsuTissueMasker

        masker: Any = OtsuTissueMasker()
        logger.info("Using TIAToolbox OtsuTissueMasker")
    except Exception as exc:
        logger.warning(f"TIAToolbox TissueMasker unavailable ({exc}); using fallback thresholding")
        masker = None

    seg_rows: list[dict[str, Any]] = []
    stromal_patch_map: dict[str, list[Path]] = {}

    for patient_id, patch_paths in patient_patch_map.items():
        tumor_count = 0
        stroma_count = 0
        stromal_paths: list[Path] = []

        for patch_path in patch_paths:
            try:
                rgb = np.asarray(Image.open(patch_path).convert("RGB"))

                if masker is not None:
                    try:
                        # Handle slight API differences across TIAToolbox versions.
                        mask_obj = masker.fit_transform([rgb])
                        tissue_mask = np.asarray(mask_obj[0]).astype(bool)
                    except Exception:
                        mask_obj = masker.transform([rgb])
                        tissue_mask = np.asarray(mask_obj[0]).astype(bool)
                else:
                    gray = color.rgb2gray(rgb)
                    tissue_mask = gray < 0.85

                tissue_fraction = float(tissue_mask.mean())

                if tissue_fraction >= tumor_tissue_fraction_cutoff:
                    tumor_count += 1
                else:
                    stroma_count += 1
                    stromal_paths.append(patch_path)
                print(f"  {patch_path.name}: tissue_fraction={tissue_fraction:.3f}")
            except Exception as exc:
                logger.warning(f"Segmentation failed for {patch_path.name}: {exc}")

        total = tumor_count + stroma_count
        tsr = float(stroma_count / total) if total > 0 else np.nan
        seg_rows.append(
            {
                "patient_id": patient_id,
                "tumor_patch_count": tumor_count,
                "stroma_patch_count": stroma_count,
                "tumor_stroma_ratio": tsr,
            }
        )
        stromal_patch_map[patient_id] = stromal_paths

    seg_df = pd.DataFrame(seg_rows).set_index("patient_id")
    return seg_df, stromal_patch_map


def extract_radiomics_from_stromal_patches(stromal_patch_map: dict[str, list[Path]]) -> pd.DataFrame:
    """Extract and aggregate first-order, GLCM, and GLRLM radiomic features for stromal patches."""
    logger.info("Extracting PyRadiomics features from stromal patches")

    try:
        from radiomics import featureextractor
        import SimpleITK as sitk
    except Exception as exc:
        logger.error(f"PyRadiomics/SimpleITK not available: {exc}")
        return pd.DataFrame()

    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.disableAllFeatures()
    extractor.enableFeatureClassByName("firstorder")
    extractor.enableFeatureClassByName("glcm")
    extractor.enableFeatureClassByName("glrlm")

    all_rows = []

    for patient_id, patch_paths in tqdm(stromal_patch_map.items(), desc="Radiomics"):
        patch_feature_rows = []

        for patch_path in patch_paths:
            try:
                arr = np.asarray(Image.open(patch_path).convert("L"), dtype=np.float32)
                img = sitk.GetImageFromArray(arr)
                mask = sitk.GetImageFromArray((arr > 0).astype(np.uint8))

                feats = extractor.execute(img, mask)
                parsed = {
                    key.replace("original_", "").lower(): float(val)
                    for key, val in feats.items()
                    if key.startswith("original_") and np.isscalar(val)
                }
                if parsed:
                    patch_feature_rows.append(parsed)
            except Exception as exc:
                logger.warning(f"Radiomics failed for {patch_path.name}: {exc}")

        if patch_feature_rows:
            patch_df = pd.DataFrame(patch_feature_rows)
            mean_features = patch_df.mean(axis=0, numeric_only=True).to_dict()
            mean_features["patient_id"] = patient_id
            all_rows.append(mean_features)
        else:
            all_rows.append({"patient_id": patient_id})

    if not all_rows:
        return pd.DataFrame()

    radiomics_df = pd.DataFrame(all_rows).set_index("patient_id")
    return radiomics_df


def compute_spearman_correlations(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Spearman correlations of each numeric feature vs sfrp4_expression."""
    rows = []
    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != "sfrp4_expression"]

    for col in feature_cols:
        sub = merged_df[["sfrp4_expression", col]].dropna()
        if len(sub) < 3:
            continue
        r, p = spearmanr(sub["sfrp4_expression"], sub[col])
        rows.append(
            {
                "feature": col,
                "spearman_r": float(r),
                "p_value": float(p),
                "significant": bool(p < 0.05),
            }
        )

    corr_df = pd.DataFrame(rows).sort_values("p_value", ascending=True)
    return corr_df


def generate_correlation_graphs(
    merged_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    results_dir: Path,
    target_col: str = "sfrp4_expression",
) -> None:
    """Generate correlation visualizations for all numeric features."""
    plot_dir = results_dir / "correlation_plots"
    scatter_dir = plot_dir / "scatter_vs_sfrp4"
    plot_dir.mkdir(parents=True, exist_ok=True)
    scatter_dir.mkdir(parents=True, exist_ok=True)

    numeric_df = merged_df.select_dtypes(include=[np.number]).copy()
    if target_col not in numeric_df.columns:
        logger.warning(f"Target column '{target_col}' missing; skipping correlation plots")
        return

    # Full numeric Spearman correlation matrix heatmap.
    if numeric_df.shape[1] >= 2:
        corr_matrix = numeric_df.corr(method="spearman")
        fig, ax = plt.subplots(
            figsize=(max(8, min(20, 0.7 * corr_matrix.shape[1])), max(7, min(20, 0.7 * corr_matrix.shape[0])))
        )
        mat = corr_matrix.values
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
        labels = corr_matrix.columns.tolist()
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=90)
        ax.set_yticklabels(labels)
        ax.set_title("Spearman Correlation Matrix (Numeric Features)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Spearman r")
        fig.tight_layout()
        fig.savefig(plot_dir / "spearman_correlation_matrix.png", dpi=220)
        plt.close(fig)

    if corr_df.empty:
        logger.warning("No correlation rows available; skipping target-specific correlation plots")
        return

    corr_plot_df = corr_df.copy()
    corr_plot_df = corr_plot_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["feature", "spearman_r", "p_value"])
    if corr_plot_df.empty:
        logger.warning("Correlation table has no plottable rows after cleaning")
        return

    corr_plot_df["abs_spearman_r"] = corr_plot_df["spearman_r"].abs()
    corr_plot_df["neg_log10_p"] = -np.log10(np.clip(corr_plot_df["p_value"].astype(float), 1e-300, None))

    # Ranked bar chart for all available feature-target correlations.
    ranked = corr_plot_df.sort_values("spearman_r", ascending=True)
    fig_h = max(6, min(22, 0.35 * len(ranked) + 2))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    colors = ["#d95f02" if float(v) < 0 else "#1b9e77" for v in ranked["spearman_r"]]
    ax.barh(ranked["feature"], ranked["spearman_r"], color=colors)
    ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.8)
    ax.set_xlabel("Spearman r")
    ax.set_title("Feature Correlation with sFRP4 Expression")
    fig.tight_layout()
    fig.savefig(plot_dir / "spearman_ranked_bar_all_features.png", dpi=220)
    plt.close(fig)

    # Significance-style scatter plot to inspect effect size vs p-value.
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        corr_plot_df["spearman_r"],
        corr_plot_df["neg_log10_p"],
        alpha=0.8,
        edgecolors="none",
    )
    ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.6)
    ax.axhline(-np.log10(0.05), color="gray", linestyle="--", linewidth=1.0, alpha=0.9)
    ax.set_xlabel("Spearman r")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title("Correlation Effect Size vs Significance")
    fig.tight_layout()
    fig.savefig(plot_dir / "spearman_effect_vs_significance.png", dpi=220)
    plt.close(fig)

    # Per-feature scatter plots against the target column.
    for feature in corr_plot_df["feature"].astype(str).tolist():
        if feature == target_col or feature not in merged_df.columns:
            continue

        sub = merged_df[[target_col, feature]].dropna()
        if len(sub) < 3:
            continue

        r_row = corr_plot_df.loc[corr_plot_df["feature"] == feature].head(1)
        r_val = float(r_row["spearman_r"].iloc[0]) if not r_row.empty else np.nan
        p_val = float(r_row["p_value"].iloc[0]) if not r_row.empty else np.nan

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(sub[target_col], sub[feature], alpha=0.75)
        ax.set_xlabel(target_col)
        ax.set_ylabel(feature)
        ax.set_title(f"{feature} vs {target_col}")
        ax.text(
            0.02,
            0.98,
            f"n={len(sub)}\\nSpearman r={r_val:.3f}\\np={p_val:.2e}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )
        fig.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", feature).strip("_")
        out_name = f"{safe_name}_vs_{target_col}.png"
        fig.savefig(scatter_dir / out_name, dpi=220)
        plt.close(fig)

    logger.info(f"Saved correlation plots to: {plot_dir}")


def train_xgboost_classifier(merged_df: pd.DataFrame) -> tuple[Optional[Pipeline], pd.DataFrame, dict[str, float]]:
    """Train XGBoost to predict high vs low sFRP4 expression."""
    model_df = merged_df.copy()
    model_df = model_df.dropna(subset=["sfrp4_expression"])
    median_expr = model_df["sfrp4_expression"].median()
    model_df["label"] = (model_df["sfrp4_expression"] > median_expr).astype(int)

    feature_df = model_df.drop(columns=["sfrp4_expression", "label"], errors="ignore")
    feature_df = feature_df.select_dtypes(include=[np.number])
    feature_df = feature_df.dropna(axis=1, how="all")
    feature_df = feature_df.fillna(feature_df.median(numeric_only=True))

    if feature_df.empty or model_df["label"].nunique() < 2:
        logger.warning("Insufficient data for XGBoost training")
        return None, pd.DataFrame(), {}

    y = model_df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        feature_df,
        y,
        test_size=CONFIG["xgb_test_size"],
        random_state=CONFIG["xgb_random_state"],
        stratify=y,
    )

    clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=CONFIG["xgb_random_state"],
        eval_metric="logloss",
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("xgb", clf),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    metrics = {
        "auc_roc": float(roc_auc_score(y_test, y_proba)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
    }

    logger.info(f"XGBoost AUC-ROC: {metrics['auc_roc']:.4f}")
    logger.info(f"XGBoost Accuracy: {metrics['accuracy']:.4f}")
    logger.info("Classification Report:\n" + classification_report(y_test, y_pred))

    pred_df = pd.DataFrame(
        {
            "patient_id": X_test.index,
            "y_true": y_test.values,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
    )

    booster = pipeline.named_steps["xgb"].get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    feature_names = list(X_train.columns)
    importance_rows = []
    for f_idx, feat in enumerate(feature_names):
        gain = float(gain_scores.get(f"f{f_idx}", 0.0))
        importance_rows.append((feat, gain))
    importance_rows.sort(key=lambda x: x[1], reverse=True)

    top15 = importance_rows[:15]
    if top15:
        fig, ax = plt.subplots(figsize=(10, 6))
        names = [x[0] for x in top15][::-1]
        gains = [x[1] for x in top15][::-1]
        ax.barh(names, gains)
        ax.set_title("Top 15 XGBoost Feature Importances (Gain)")
        ax.set_xlabel("Gain")
        fig.tight_layout()
        fig.savefig(CONFIG["results_dir"] / "xgb_feature_importance.png", dpi=200)
        plt.close(fig)

    return pipeline, pred_df, metrics


def run_group_comparisons(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Run Mann-Whitney U tests for each image feature between sFRP4 high/low groups."""
    group_df = merged_df.copy()
    median_expr = group_df["sfrp4_expression"].median()
    group_df["sfrp4_group"] = np.where(group_df["sfrp4_expression"] > median_expr, "High", "Low")

    numeric_cols = group_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != "sfrp4_expression"]

    rows = []
    for feat in feature_cols:
        high_vals = group_df.loc[group_df["sfrp4_group"] == "High", feat].dropna()
        low_vals = group_df.loc[group_df["sfrp4_group"] == "Low", feat].dropna()
        if len(high_vals) < 3 or len(low_vals) < 3:
            continue

        stat, p = mannwhitneyu(high_vals, low_vals, alternative="two-sided")
        rows.append(
            {
                "feature": feat,
                "high_mean": float(high_vals.mean()),
                "low_mean": float(low_vals.mean()),
                "u_stat": float(stat),
                "p_value": float(p),
                "significant": bool(p < 0.05),
            }
        )

    comp_df = pd.DataFrame(rows).sort_values("p_value", ascending=True)

    if feature_cols:
        heatmap_df = (
            group_df.groupby("sfrp4_group")[feature_cols]
            .mean(numeric_only=True)
            .T
            .replace([np.inf, -np.inf], np.nan)
            .dropna(how="any")
        )
        if not heatmap_df.empty and {"High", "Low"}.issubset(set(heatmap_df.columns)):
            fig, ax = plt.subplots(figsize=(8, max(6, min(20, len(heatmap_df) * 0.2))))
            matrix = heatmap_df[["Low", "High"]].values
            im = ax.imshow(matrix, aspect="auto", cmap="coolwarm")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Low", "High"])
            y_tick_idx = np.linspace(0, len(heatmap_df.index) - 1, min(30, len(heatmap_df.index))).astype(int)
            ax.set_yticks(y_tick_idx)
            ax.set_yticklabels(heatmap_df.index[y_tick_idx])
            ax.set_title("Mean Feature Values by sFRP4 Group")
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            fig.tight_layout()
            fig.savefig(CONFIG["results_dir"] / "sfrp4_group_feature_heatmap.png", dpi=200)
            plt.close(fig)

    return comp_df


def plot_sfrp4_consistency(sfrp4_df: pd.DataFrame, merged_df: pd.DataFrame) -> None:
    """Validate SFRP4 consistency by Pearson correlation and scatter plot."""
    check_df = (
        sfrp4_df[["patient_id", "SFRP4"]]
        .merge(
            merged_df.reset_index()[["patient_id", "sfrp4_expression"]],
            on="patient_id",
            how="inner",
        )
        .dropna()
    )

    if len(check_df) < 3:
        logger.warning("Not enough data for Pearson consistency check")
        return

    r, p = pearsonr(check_df["SFRP4"], check_df["sfrp4_expression"])
    logger.info(f"SFRP4 consistency Pearson r={r:.4f}, p={p:.3e}")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(check_df["SFRP4"], check_df["sfrp4_expression"], alpha=0.7)
    ax.set_xlabel("SFRP4 (from expression table)")
    ax.set_ylabel("sfrp4_expression (merged)")
    ax.set_title(f"SFRP4 Consistency (Pearson r={r:.3f}, p={p:.2e})")
    fig.tight_layout()
    fig.savefig(CONFIG["results_dir"] / "sfrp4_consistency_scatter.png", dpi=200)
    plt.close(fig)


def _process_single_patient(pid: str) -> Optional[dict[str, Any]]:
    """Thread worker to query, download and patch-extract one patient."""
    t_patient = time.time()
    hit = gdc_find_wsi_for_patient(pid, project_id=CONFIG["project_id"])
    if hit is None:
        return None

    file_id = hit["file_id"]
    file_name = hit.get("file_name", f"{file_id}.svs")
    slide_path = CONFIG["slides_dir"] / file_name

    result = download_gdc_file(
        file_id=file_id,
        out_path=slide_path,
        token=CONFIG["gdc_token"],
        progress_every_mb=CONFIG["progress_every_mb"],
    )
    if result is None:
        return None

    patch_dir = CONFIG["patches_root"] / pid
    patch_paths = extract_wsi_patches(
        slide_path=slide_path,
        out_dir=patch_dir,
        patch_size=CONFIG["patch_size"],
        max_patches=CONFIG["max_patches_per_patient"],
        min_tissue_fraction=CONFIG["min_tissue_fraction"],
        max_white_fraction=CONFIG["max_white_fraction"],
        min_std=CONFIG["min_std"],
    )

    elapsed = time.time() - t_patient
    return {
        "patient_id": pid,
        "file_id": file_id,
        "file_name": file_name,
        "slide_path": slide_path,
        "patch_paths": patch_paths,
        "num_patches_kept": len(patch_paths),
        "elapsed_sec": round(elapsed, 1),
    }


def _find_existing_slide_for_patient(pid: str) -> Optional[Path]:
    """Find a previously downloaded WSI file for a patient."""
    matches: list[Path] = []
    for ext in (".svs", ".tif", ".tiff", ".ndpi"):
        matches.extend(CONFIG["slides_dir"].glob(f"{pid}*{ext}"))

    if not matches:
        return None

    matches.sort(key=lambda p: p.name.lower())
    return matches[0]

def main():
    """Execute the complete WSI pipeline."""
    
    logger.info("=" * 80)
    logger.info(f"TNBC WSI Pipeline Started at {datetime.now().isoformat()}")
    logger.info("=" * 80)
    
    # Create output directories
    logger.info("Creating output directories...")
    for path in [CONFIG["slides_dir"], CONFIG["patches_root"], CONFIG["results_dir"]]:
        path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"  Created: {path}")
    
    # Load sFRP4 expression
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: Loading sFRP4 Expression Data")
    logger.info("=" * 80)
    sfrp4_df = load_sfrp4_expression()
    if sfrp4_df.empty:
        logger.error("Failed to load sFRP4 data. Exiting.")
        return
    
    # Determine patients to process
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: Identifying Patients")
    logger.info("=" * 80)
    try:
        patient_ids = get_candidate_patients_from_expression(CONFIG["max_candidate_patients"])
        logger.info(f"Candidate patient pool: {len(patient_ids)}")
    except Exception as e:
        logger.error(f"Failed to auto-select patients: {e}", exc_info=True)
        patient_ids = []
    
    if not patient_ids:
        logger.warning("No patients to process. Exiting.")
        return
    
    # Process patients with threading
    logger.info("\n" + "=" * 80)
    logger.info(f"STEP 3: Cache-aware processing across up to {len(patient_ids)} candidates")
    logger.info("=" * 80)
    
    patient_patch_map: dict[str, list[Path]] = {}
    manifest_rows = []
    target_downloads = int(CONFIG["target_wsi_downloads"])
    downloaded_successfully = 0

    if target_downloads <= 0:
        logger.warning("target_wsi_downloads <= 0. Nothing to process.")
        return

    patients_to_process: list[str] = []
    for pid in patient_ids:
        if downloaded_successfully >= target_downloads:
            break

        patch_dir = CONFIG["patches_root"] / pid
        existing_patch_paths = sorted(patch_dir.glob("*.png")) if patch_dir.exists() else []
        existing_slide = _find_existing_slide_for_patient(pid)

        # Reuse only when both slide and patches already exist.
        if existing_slide is not None and existing_patch_paths:
            downloaded_successfully += 1
            patient_patch_map[pid] = existing_patch_paths
            manifest_rows.append(
                {
                    "patient_id": pid,
                    "file_id": "cached",
                    "file_name": existing_slide.name,
                    "num_patches_kept": len(existing_patch_paths),
                    "elapsed_sec": 0.0,
                }
            )
            logger.info(
                f"[CACHE] Reusing {pid}: slide={existing_slide.name}, "
                f"patches={len(existing_patch_paths)}. Completed={downloaded_successfully}/{target_downloads}"
            )
            continue

        patients_to_process.append(pid)

    remaining_needed = max(0, target_downloads - downloaded_successfully)
    logger.info(
        f"Cache scan complete. Reused={downloaded_successfully}, "
        f"remaining_to_process={remaining_needed}, queued_candidates={len(patients_to_process)}"
    )

    if remaining_needed == 0:
        logger.info("Target met from cached WSI/patches. Skipping new downloads and extraction.")
    else:
        with ThreadPoolExecutor(max_workers=int(CONFIG["max_workers"])) as executor:
            submit_ids = patients_to_process[:remaining_needed]
            future_map = {executor.submit(_process_single_patient, pid): pid for pid in submit_ids}

            for future in tqdm(as_completed(future_map), total=len(future_map), desc="Patients"):
                pid = future_map[future]
                try:
                    result = future.result()
                except Exception as exc:
                    logger.error(f"Patient worker crashed for {pid}: {exc}", exc_info=True)
                    continue

                if result is None:
                    continue

                downloaded_successfully += 1
                patient_patch_map[result["patient_id"]] = result["patch_paths"]
                manifest_rows.append(
                    {
                        "patient_id": result["patient_id"],
                        "file_id": result["file_id"],
                        "file_name": result["file_name"],
                        "num_patches_kept": result["num_patches_kept"],
                        "elapsed_sec": result["elapsed_sec"],
                    }
                )
                logger.info(
                    f"[PATIENT] {result['patient_id']} finished in {result['elapsed_sec']:.1f}s, "
                    f"patches={result['num_patches_kept']}. Completed={downloaded_successfully}/{target_downloads}"
                )

                if downloaded_successfully >= target_downloads:
                    logger.info(f"Reached target_wsi_downloads={target_downloads}. Cancelling remaining futures.")
                    for f in future_map:
                        if not f.done():
                            f.cancel()
                    break

    if downloaded_successfully < target_downloads:
        logger.warning(
            f"Only completed {downloaded_successfully} patients (target {target_downloads}). "
            "Increase max_candidate_patients if needed."
        )

    # Save manifest
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: Saving Slide Manifest")
    logger.info("=" * 80)
    
    slide_manifest = pd.DataFrame(manifest_rows)
    manifest_path = CONFIG["results_dir"] / "slide_manifest.csv"
    slide_manifest.to_csv(manifest_path, index=False)
    logger.info(f"Slide manifest saved to: {manifest_path}")
    logger.info(f"Processed {len(slide_manifest)} patients")
    logger.info("\nManifest summary:")
    logger.info(f"\n{slide_manifest.to_string()}")
    
    # Patch classification (pure torchvision ResNet-18)
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: Patch Classification")
    logger.info("=" * 80)

    try:
        seg_df, stromal_patch_map = classify_patches_with_patch_predictor(
            patient_patch_map=patient_patch_map,
            batch_size=int(CONFIG.get("patchpredictor_batch_size", 4)),
            use_tissue_filter=bool(CONFIG.get("use_tissue_filter", True)),
            tissue_gray_threshold=float(CONFIG.get("tissue_gray_threshold", 0.85)),
            min_tissue_fraction_filter=float(CONFIG.get("min_tissue_fraction_filter", 0.05)),
        )
    except Exception as exc:
        logger.error(
            f"ResNet18 classification failed ({exc})."
        )
        raise RuntimeError("STEP 5 failed: ResNet18 classification failed") from exc

    seg_path = CONFIG["results_dir"] / "segmentation_summary.csv"
    seg_df.to_csv(seg_path)
    logger.info(f"Segmentation summary saved: {seg_path}")

    # Radiomics extraction on stromal patches
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: PyRadiomics Feature Extraction")
    logger.info("=" * 80)
    radiomics_df = extract_radiomics_from_stromal_patches(stromal_patch_map)
    radiomics_path = CONFIG["results_dir"] / "radiomics_features.csv"
    radiomics_df.to_csv(radiomics_path)
    logger.info(f"Radiomics features saved: {radiomics_path}")

    # Merge expression + segmentation + radiomics
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: Merge Features and Correlations")
    logger.info("=" * 80)
    sfrp4_patient_df = sfrp4_df.rename(columns={"SFRP4": "sfrp4_expression"}).set_index("patient_id")
    merged_df = sfrp4_patient_df.join(seg_df, how="inner").join(radiomics_df, how="left")
    merged_path = CONFIG["results_dir"] / "merged_df.csv"
    merged_df.to_csv(merged_path)
    logger.info(f"Merged dataframe saved: {merged_path} ({merged_df.shape[0]} patients, {merged_df.shape[1]} cols)")

    corr_df = compute_spearman_correlations(merged_df)
    corr_path = CONFIG["results_dir"] / "correlation_results.csv"
    corr_df.to_csv(corr_path, index=False)
    logger.info(f"Correlation results saved: {corr_path}")

    generate_correlation_graphs(
        merged_df=merged_df,
        corr_df=corr_df,
        results_dir=CONFIG["results_dir"],
        target_col="sfrp4_expression",
    )

    if not corr_df.empty:
        logger.info("Top 10 most significant features:")
        logger.info("\n" + corr_df.head(10).to_string(index=False))
    else:
        logger.warning("No valid features for Spearman correlation")

    # XGBoost modeling
    logger.info("\n" + "=" * 80)
    logger.info("STEP 8: XGBoost Classification")
    logger.info("=" * 80)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, pred_df, _ = train_xgboost_classifier(merged_df)

    if model is not None:
        model_path = CONFIG["results_dir"] / "xgb_sfrp4_model.json"
        model.named_steps["xgb"].save_model(str(model_path))
        pred_path = CONFIG["results_dir"] / "xgb_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        logger.info(f"Saved XGBoost model: {model_path}")
        logger.info(f"Saved XGBoost predictions: {pred_path}")

    # Consistency check and group comparisons
    logger.info("\n" + "=" * 80)
    logger.info("STEP 9: Consistency + Group Comparisons")
    logger.info("=" * 80)
    plot_sfrp4_consistency(sfrp4_df, merged_df)
    group_comp_df = run_group_comparisons(merged_df)
    group_comp_path = CONFIG["results_dir"] / "sfrp4_group_comparison.csv"
    group_comp_df.to_csv(group_comp_path, index=False)
    logger.info(f"Saved group comparison table: {group_comp_path}")

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("Pipeline Statistics")
    logger.info("=" * 80)
    if manifest_rows:
        total_patches = sum(r["num_patches_kept"] for r in manifest_rows)
        total_time = sum(r["elapsed_sec"] for r in manifest_rows)
        logger.info(f"Total patients processed: {len(manifest_rows)}")
        logger.info(f"Total patches extracted: {total_patches}")
        logger.info(f"Total processing time: {total_time:.1f}s")
        logger.info(f"Average patches per patient: {total_patches / len(manifest_rows):.1f}")
        logger.info(f"Average time per patient: {total_time / len(manifest_rows):.1f}s")
    else:
        logger.warning("No patients were successfully processed.")
    
    logger.info("\n" + "=" * 80)
    logger.info(f"Pipeline Completed at {datetime.now().isoformat()}")
    logger.info("=" * 80)
    logger.info(f"Full logs available at: output/results/pipeline.log")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error in main: {e}", exc_info=True)
        sys.exit(1)
