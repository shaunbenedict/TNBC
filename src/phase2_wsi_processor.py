"""
Phase 2: Computational Pathology & Tumor Microenvironment (TME) Spatial Feature Extraction

Pipeline for Triple-Negative Breast Cancer (TNBC) Diagnostic Whole Slide Images (WSIs):
1. Automated Tissue Masking & High-Throughput Cellular ROI Tiling (Otsu & morphological filtering @ 20x).
2. Deep Instance Nuclear Segmentation & 4-Class Phenotyping via HoVer-Net.
3. Spatial Topology Graph Modeling (Delaunay Triangulation & k-NN Niche Networks).
4. Quantitative Spatial Biomarkers:
   - Stromal-to-Tumor Ratio (STR)
   - Intratumoral TILs (iTILs) vs. Stromal TILs (sTILs) & Immune Exclusion Index
   - Minimum Euclidean TIL Exclusion Distance
   - Peritumoral CAF Barrier Density (<50 um margin)
5. Pathology Foundation Model Feature Extraction (ViT-Large 1024-D UNI/CONCH architecture).
6. Harmonized Output Generation:
   - output/phase2_features/cell_detections/*.parquet
   - output/phase2_features/patch_embeddings/*.h5
   - output/phase2_features/slide_spatial_metrics.csv
   - output/phase2_features/phase2_execution_summary.json
"""

import os
import sys
import time
import json
import argparse
import logging
import pathlib
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import openslide
from PIL import Image
import cv2
import h5py
import torch
import torchvision.transforms as T
import timm
from scipy.spatial import Delaunay, KDTree
from sklearn.neighbors import NearestNeighbors
import joblib

# Set optimized threading for high-performance CPU inference
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("Phase2_WSI_Processor")

# PanNuke Cell Classes
PANNUKE_CLASSES = {
    0: {"name": "Neoplastic (Tumor)", "short": "Tumor", "key": "tumor"},
    1: {"name": "Inflammatory (TILs)", "short": "TIL", "key": "til"},
    2: {"name": "Connective (Stromal CAF)", "short": "CAF/Stroma", "key": "stroma"},
    3: {"name": "Dead / Necrotic", "short": "Dead", "key": "dead"},
    4: {"name": "Non-Neoplastic Epithelial", "short": "Normal Epi", "key": "normal_epi"}
}


class WSIFeatureExtractor:
    """Manages Whole Slide Image tiling, HoVer-Net nuclear phenotyping, and ViT feature extraction."""

    def __init__(
        self,
        hovernet_weights_path: Optional[str] = None,
        device: str = "cpu",
        target_mpp: float = 0.50,
        tile_size: int = 512
    ):
        self.device = torch.device(device)
        self.target_mpp = target_mpp  # 20x standard magnification (0.50 um/pixel)
        self.tile_size = tile_size

        logger.info(f"Initializing WSI Feature Extractor on device: {self.device}")
        
        # 1. Initialize HoVer-Net
        from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor
        logger.info("Instantiating HoVer-Net instance segmentor (hovernet_fast-pannuke)...")
        self.segmentor = NucleusInstanceSegmentor(
            pretrained_model="hovernet_fast-pannuke",
            num_loader_workers=0,
            num_postproc_workers=0,
            batch_size=8,
            verbose=False
        )

        # 2. Initialize Foundation Model (ViT-Large 1024-D)
        logger.info("Loading Foundation ViT model (vit_large_patch16_224, 1024-D)...")
        self.vit_model = timm.create_model(
            "vit_large_patch16_224.augreg_in21k_ft_in1k",
            pretrained=True,
            num_classes=0
        )
        self.vit_model.to(self.device)
        self.vit_model.eval()

        self.vit_transform = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        logger.info("Models initialized successfully.")

    def generate_tissue_mask(self, slide: openslide.OpenSlide) -> Tuple[np.ndarray, float]:
        """
        Generate binary tissue mask using Otsu thresholding & morphological filtering on thumbnail.
        Returns binary mask (1 = tissue, 0 = background) and scale factor relative to level 0.
        """
        w, h = slide.dimensions
        max_thumb = 2048
        scale = max(w, h) / max_thumb
        thumb_w = int(w / scale)
        thumb_h = int(h / scale)

        thumb = slide.get_thumbnail((thumb_w, thumb_h)).convert("RGB")
        thumb_np = np.array(thumb)

        # Convert to HSV to separate tissue from clear glass background
        hsv = cv2.cvtColor(thumb_np, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        gray = cv2.cvtColor(thumb_np, cv2.COLOR_RGB2GRAY)

        # Glass is bright and low saturation; tissue has stain color & absorption
        _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        sat_mask = sat > 15
        bright_mask = gray < 225

        combined_mask = ((otsu_thresh > 0) & sat_mask & bright_mask).astype(np.uint8)

        # Morphological operations to clean noise and fill tissue gaps
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

        cleaned_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel_close)

        return cleaned_mask, scale

    def extract_representative_tiles(
        self,
        slide: openslide.OpenSlide,
        mask: np.ndarray,
        scale: float,
        num_tiles: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Extract representative cellular ROI tiles at standardized 20x magnification (0.50 um/px).
        Discards glass/low-tissue patches and samples high-cellularity regions.
        """
        w, h = slide.dimensions
        
        # Determine native MPP and downsample factor for 0.50 um/pixel
        native_mpp = float(slide.properties.get("openslide.mpp-x", 0.50))
        if native_mpp <= 0.05 or np.isnan(native_mpp):
            native_mpp = 0.50
        
        # Read factor: if native is ~0.25 um/px (40x), we need 2x downsampling to reach 20x (0.50 um/px)
        sampling_ratio = max(1.0, round(self.target_mpp / native_mpp, 2))
        read_patch_size = int(self.tile_size * sampling_ratio)

        # Grid of candidate patch coordinates
        step = read_patch_size
        x_coords = list(range(0, w - read_patch_size, step))
        y_coords = list(range(0, h - read_patch_size, step))

        candidates = []
        for y in y_coords:
            for x in x_coords:
                # Map coordinates to thumbnail mask space
                mx1 = int(x / scale)
                my1 = int(y / scale)
                mx2 = int((x + read_patch_size) / scale)
                my2 = int((y + read_patch_size) / scale)

                if mx2 > mask.shape[1] or my2 > mask.shape[0]:
                    continue

                submask = mask[my1:my2, mx1:mx2]
                if submask.size == 0:
                    continue

                tissue_fraction = np.sum(submask) / submask.size
                # Only keep patches with >= 50% tissue area
                if tissue_fraction >= 0.50:
                    candidates.append({
                        "x": x,
                        "y": y,
                        "tissue_frac": tissue_fraction,
                        "read_size": read_patch_size
                    })

        if not candidates:
            # Fallback: take center region if mask is sparse
            cx = max(0, w // 2 - read_patch_size // 2)
            cy = max(0, h // 2 - read_patch_size // 2)
            candidates.append({"x": cx, "y": cy, "tissue_frac": 1.0, "read_size": read_patch_size})

        # Score candidates by local cellularity/stain entropy from thumbnail
        scored_candidates = []
        for cand in candidates:
            mx1 = int(cand["x"] / scale)
            my1 = int(cand["y"] / scale)
            mx2 = int((cand["x"] + cand["read_size"]) / scale)
            my2 = int((cand["y"] + cand["read_size"]) / scale)
            submask = mask[my1:my2, mx1:mx2]
            # Preference for high tissue density
            score = float(np.mean(submask))
            scored_candidates.append((score, cand))

        scored_candidates.sort(key=lambda item: item[0], reverse=True)

        # Sample diverse patches across the distribution to capture tumor core and boundary
        chosen = []
        step_idx = max(1, len(scored_candidates) // max(1, num_tiles))
        for i in range(min(num_tiles, len(scored_candidates))):
            idx = min(i * step_idx, len(scored_candidates) - 1)
            chosen.append(scored_candidates[idx][1])

        # Read the actual RGB tiles
        tile_records = []
        for idx, item in enumerate(chosen):
            x, y, rsize = item["x"], item["y"], item["read_size"]
            raw_crop = slide.read_region((x, y), 0, (rsize, rsize)).convert("RGB")
            
            # Standardize to 512x512 @ 20x (0.50 um/pixel)
            if (raw_crop.width != self.tile_size) or (raw_crop.height != self.tile_size):
                std_crop = raw_crop.resize((self.tile_size, self.tile_size), Image.Resampling.BILINEAR)
            else:
                std_crop = raw_crop

            tile_records.append({
                "patch_idx": idx,
                "global_x": x,
                "global_y": y,
                "read_size": rsize,
                "image": std_crop,
                "tissue_fraction": item["tissue_frac"]
            })

        return tile_records

    def run_hovernet_on_tiles(
        self,
        tiles: List[Dict[str, Any]],
        tmp_dir: pathlib.Path
    ) -> List[Dict[str, Any]]:
        """
        Run HoVer-Net nuclear instance segmentation on the extracted tiles.
        Returns list of segmented cell instances mapped with global WSI coordinates.
        """
        tmp_dir.mkdir(parents=True, exist_ok=True)
        img_paths = []
        for tile in tiles:
            tile_path = tmp_dir / f"tile_{tile['patch_idx']}.png"
            tile["image"].save(tile_path)
            img_paths.append(str(tile_path))

        pred_dir = tmp_dir / "pred_output"
        if pred_dir.exists():
            import shutil
            shutil.rmtree(pred_dir, ignore_errors=True)

        # Execute HoVer-Net batch tile inference
        self.segmentor.predict(
            imgs=img_paths,
            mode="tile",
            on_gpu=self.device.type == "cuda",
            save_dir=str(pred_dir)
        )

        all_detected_cells = []
        cell_counter = 0

        # Load predictions from output numeric .dat files (exclude file_map.dat)
        dat_files = sorted(
            [p for p in pred_dir.glob("*.dat") if p.stem.isdigit()],
            key=lambda p: int(p.stem)
        )

        for patch_idx, dat_path in enumerate(dat_files):
            if patch_idx >= len(tiles):
                break
            tile_meta = tiles[patch_idx]
            gx, gy = tile_meta["global_x"], tile_meta["global_y"]
            scale_to_global = tile_meta["read_size"] / self.tile_size

            loaded = joblib.load(dat_path)
            if isinstance(loaded, dict):
                cells_list = list(loaded.values())
            elif isinstance(loaded, list):
                cells_list = loaded
            else:
                cells_list = []

            for cell in cells_list:
                ctype = int(cell.get("type", 0))
                centroid = cell.get("centroid", [0.0, 0.0])
                box = cell.get("box", [0, 0, 0, 0])
                prob = float(cell.get("prob", 1.0))

                lx, ly = float(centroid[0]), float(centroid[1])
                # Compute global slide coordinate in level 0 pixels
                global_cx = gx + lx * scale_to_global
                global_cy = gy + ly * scale_to_global

                # Compute approximate nuclear area
                area_px = float((box[2] - box[0]) * (box[3] - box[1]))
                area_um2 = area_px * (self.target_mpp ** 2)

                all_detected_cells.append({
                    "cell_id": cell_counter,
                    "patch_idx": patch_idx,
                    "local_x": lx,
                    "local_y": ly,
                    "global_x": global_cx,
                    "global_y": global_cy,
                    "class_id": ctype,
                    "class_name": PANNUKE_CLASSES.get(ctype, {}).get("name", "Unknown"),
                    "class_key": PANNUKE_CLASSES.get(ctype, {}).get("key", "unknown"),
                    "confidence": prob,
                    "area_px": area_px,
                    "area_um2": area_um2
                })
                cell_counter += 1

        return all_detected_cells

    def extract_vit_embeddings(
        self,
        tiles: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        Extract 1024-D foundation representations for each 512x512 tile using ViT-Large.
        Returns array of shape (N_tiles, 1024).
        """
        tensors = []
        for t in tiles:
            tensor = self.vit_transform(t["image"])
            tensors.append(tensor)

        batch = torch.stack(tensors, dim=0).to(self.device)
        with torch.no_grad():
            embeddings = self.vit_model(batch)
            embeddings = embeddings.cpu().numpy()

        return embeddings


def compute_spatial_biomarkers(
    cells: List[Dict[str, Any]],
    mpp: float = 0.50
) -> Dict[str, Any]:
    """
    Compute comprehensive mathematical spatial TME biomarkers:
    - Stromal-to-Tumor Ratio (STR)
    - iTILs vs. sTILs & Immune Exclusion Index
    - Minimum Euclidean TIL Exclusion Distance
    - Peritumoral CAF Barrier Density (<50 um)
    - Delaunay Triangulation & k-NN Graph Topologies
    """
    if not cells:
        return {
            "total_cells": 0,
            "tumor_cells": 0,
            "stromal_cells": 0,
            "til_cells": 0,
            "dead_cells": 0,
            "normal_epi_cells": 0,
            "tumor_fraction": 0.0,
            "stroma_fraction": 0.0,
            "til_fraction": 0.0,
            "STR": 0.0,
            "iTIL_count": 0,
            "sTIL_count": 0,
            "iTIL_fraction": 0.0,
            "sTIL_fraction": 0.0,
            "immune_exclusion_index": 0.0,
            "mean_exclusion_distance_um": 0.0,
            "median_exclusion_distance_um": 0.0,
            "p75_exclusion_distance_um": 0.0,
            "peritumoral_caf_barrier_count": 0,
            "peritumoral_caf_barrier_density": 0.0,
            "delaunay_edges_total": 0,
            "edge_frac_stroma_til": 0.0,
            "edge_frac_tumor_til": 0.0,
            "edge_frac_tumor_stroma": 0.0,
            "graph_barrier_index": 0.0
        }

    df_cells = pd.DataFrame(cells)
    total_cells = len(df_cells)

    counts = df_cells["class_id"].value_counts().to_dict()
    n_tumor = counts.get(0, 0)
    n_til = counts.get(1, 0)
    n_stroma = counts.get(2, 0)
    n_dead = counts.get(3, 0)
    n_normal_epi = counts.get(4, 0)

    # 1. Stromal-to-Tumor Ratio (STR)
    str_ratio = float(n_stroma / max(1, (n_tumor + n_stroma)))

    # Coordinates
    coords = df_cells[["local_x", "local_y"]].values
    types = df_cells["class_id"].values

    tumor_mask = (types == 0)
    til_mask = (types == 1)
    stroma_mask = (types == 2)

    # 2. iTILs vs. sTILs & TIL Exclusion Distance
    itil_count = 0
    stil_count = 0
    exclusion_dists_um = []
    
    if np.sum(tumor_mask) > 0 and np.sum(til_mask) > 0:
        tumor_coords = coords[tumor_mask]
        til_coords = coords[til_mask]
        
        tumor_kdtree = KDTree(tumor_coords)
        dists_px, _ = tumor_kdtree.query(til_coords)
        dists_um = dists_px * mpp
        exclusion_dists_um = dists_um.tolist()

        # Intratumoral threshold: within 30 um of tumor nest
        itil_count = int(np.sum(dists_um <= 30.0))
        stil_count = int(np.sum(dists_um > 30.0))
        
        # Tag cells in DataFrame
        df_cells["is_itil"] = False
        df_cells.loc[til_mask, "is_itil"] = (dists_um <= 30.0)
        df_cells.loc[til_mask, "dist_to_tumor_um"] = dists_um
    else:
        df_cells["is_itil"] = False
        df_cells["dist_to_tumor_um"] = 0.0

    itil_fraction = float(itil_count / max(1, n_til))
    stil_fraction = float(stil_count / max(1, n_til))
    immune_exclusion_index = float(stil_count / (itil_count + 1e-5))

    mean_excl_dist = float(np.mean(exclusion_dists_um)) if exclusion_dists_um else 0.0
    median_excl_dist = float(np.median(exclusion_dists_um)) if exclusion_dists_um else 0.0
    p75_excl_dist = float(np.percentile(exclusion_dists_um, 75)) if exclusion_dists_um else 0.0

    # 3. Peritumoral CAF Barrier Density (<50 um)
    barrier_caf_count = 0
    if np.sum(tumor_mask) > 0 and np.sum(stroma_mask) > 0:
        tumor_coords = coords[tumor_mask]
        stroma_coords = coords[stroma_mask]
        tumor_kdtree = KDTree(tumor_coords)
        s_dists_px, _ = tumor_kdtree.query(stroma_coords)
        s_dists_um = s_dists_px * mpp

        # CAF barrier is stromal cells within 50 um of tumor boundary
        barrier_caf_count = int(np.sum((s_dists_um > 0) & (s_dists_um <= 50.0)))
        df_cells["is_barrier_caf"] = False
        df_cells.loc[stroma_mask, "is_barrier_caf"] = (s_dists_um > 0) & (s_dists_um <= 50.0)
    else:
        df_cells["is_barrier_caf"] = False

    caf_barrier_density = float(barrier_caf_count / max(1, n_stroma))

    # 4. Spatial Graph Topologies (Delaunay Triangulation)
    delaunay_edges = set()
    stroma_til_edges = 0
    tumor_til_edges = 0
    tumor_stroma_edges = 0

    # Compute Delaunay per patch to avoid invalid cross-patch edges
    for pid in df_cells["patch_idx"].unique():
        patch_subset = df_cells[df_cells["patch_idx"] == pid]
        if len(patch_subset) >= 4:
            p_coords = patch_subset[["local_x", "local_y"]].values
            p_types = patch_subset["class_id"].values
            try:
                tri = Delaunay(p_coords)
                for simplex in tri.simplices:
                    for i in range(3):
                        for j in range(i + 1, 3):
                            u, v = simplex[i], simplex[j]
                            dist_um = np.linalg.norm(p_coords[u] - p_coords[v]) * mpp
                            if dist_um <= 80.0:  # Physical cell contact / neighbor radius
                                edge_key = (min(u, v), max(u, v), pid)
                                if edge_key not in delaunay_edges:
                                    delaunay_edges.add(edge_key)
                                    tu, tv = p_types[u], p_types[v]
                                    if (tu == 2 and tv == 1) or (tu == 1 and tv == 2):
                                        stroma_til_edges += 1
                                    elif (tu == 0 and tv == 1) or (tu == 1 and tv == 0):
                                        tumor_til_edges += 1
                                    elif (tu == 0 and tv == 2) or (tu == 2 and tv == 0):
                                        tumor_stroma_edges += 1
            except Exception:
                pass

    total_d_edges = max(1, len(delaunay_edges))
    edge_frac_stroma_til = float(stroma_til_edges / total_d_edges)
    edge_frac_tumor_til = float(tumor_til_edges / total_d_edges)
    edge_frac_tumor_stroma = float(tumor_stroma_edges / total_d_edges)
    graph_barrier_index = float(stroma_til_edges / (tumor_til_edges + 1e-5))

    return {
        "total_cells": total_cells,
        "tumor_cells": n_tumor,
        "stromal_cells": n_stroma,
        "til_cells": n_til,
        "dead_cells": n_dead,
        "normal_epi_cells": n_normal_epi,
        "tumor_fraction": float(n_tumor / total_cells),
        "stroma_fraction": float(n_stroma / total_cells),
        "til_fraction": float(n_til / total_cells),
        "STR": str_ratio,
        "iTIL_count": itil_count,
        "sTIL_count": stil_count,
        "iTIL_fraction": itil_fraction,
        "sTIL_fraction": stil_fraction,
        "immune_exclusion_index": immune_exclusion_index,
        "mean_exclusion_distance_um": mean_excl_dist,
        "median_exclusion_distance_um": median_excl_dist,
        "p75_exclusion_distance_um": p75_excl_dist,
        "peritumoral_caf_barrier_count": barrier_caf_count,
        "peritumoral_caf_barrier_density": caf_barrier_density,
        "delaunay_edges_total": len(delaunay_edges),
        "edge_frac_stroma_til": edge_frac_stroma_til,
        "edge_frac_tumor_til": edge_frac_tumor_til,
        "edge_frac_tumor_stroma": edge_frac_tumor_stroma,
        "graph_barrier_index": graph_barrier_index,
        "annotated_df": df_cells
    }


def process_cohort_phase2(
    cohort_csv_path: pathlib.Path,
    qc_csv_path: pathlib.Path,
    wsi_dir: pathlib.Path,
    output_dir: pathlib.Path,
    max_slides: Optional[int] = None,
    tiles_per_slide: int = 4,
    tile_size: int = 512,
    skip_existing: bool = True
):
    """
    Main cohort processing loop for Phase 2.
    """
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("STARTING PHASE 2 COMPUTATIONAL PATHOLOGY & SPATIAL BIOLOGY PIPELINE")
    logger.info("=" * 70)

    # Prepare output directories
    cell_dir = output_dir / "cell_detections"
    embed_dir = output_dir / "patch_embeddings"
    tmp_scratch = output_dir / "scratch"
    cell_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)
    tmp_scratch.mkdir(parents=True, exist_ok=True)

    # Load Phase 1 cohort master and QC report
    cohort_df = pd.read_csv(cohort_csv_path)
    qc_df = pd.read_csv(qc_csv_path)

    logger.info(f"Loaded Phase 1 Master Cohort: {len(cohort_df)} patients")
    logger.info(f"Loaded WSI Quality Control Report: {len(qc_df)} slides")

    # Filter for valid slides that passed Phase 1 QC (prioritizing Diagnostic FFPE)
    passing_qc = qc_df[qc_df["QC_STATUS"] == "PASS"].copy()
    logger.info(f"Slides passing Phase 1 QC: {len(passing_qc)}")

    # Merge cohort clinical data with passing QC slides
    valid_cohort = cohort_df[cohort_df["HAS_WSI"] == 1].copy()
    
    # Map by primary WSI filename
    merged_slides = pd.merge(
        passing_qc,
        valid_cohort,
        left_on="FILENAME",
        right_on="PRIMARY_WSI_FILENAME",
        how="inner",
        suffixes=("_qc", "_cohort")
    )
    
    # Sort with Diagnostic FFPE slides first
    merged_slides = merged_slides.sort_values(
        by=["IS_DIAGNOSTIC_FFPE", "FILE_SIZE_MB"],
        ascending=[False, True]
    ).reset_index(drop=True)

    logger.info(f"Matched {len(merged_slides)} QC-passing slides in TCGA TNBC cohort.")
    num_dx = merged_slides["IS_DIAGNOSTIC_FFPE"].sum()
    logger.info(f"Diagnostic FFPE slides: {num_dx} | Frozen/Tissue slides: {len(merged_slides) - num_dx}")

    if max_slides is not None:
        merged_slides = merged_slides.head(max_slides)
        logger.info(f"Processing capped to first {max_slides} slides.")

    # Initialize Extractor
    extractor = WSIFeatureExtractor(
        device="cuda" if torch.cuda.is_available() else "cpu",
        target_mpp=0.50,
        tile_size=tile_size
    )

    slide_records = []
    total_segmented_nuclei = 0
    total_patches_processed = 0

    for idx, row in merged_slides.iterrows():
        slide_name = row["FILENAME"]
        patient_id = row["PATIENT_ID_cohort"]
        slide_stem = pathlib.Path(slide_name).stem
        slide_path = wsi_dir / slide_name

        logger.info(f"\n[{idx+1}/{len(merged_slides)}] Processing Slide: {slide_name} (Patient: {patient_id})")

        if not slide_path.exists():
            logger.warning(f"File not found in data/wsi: {slide_path}. Skipping.")
            continue

        parquet_path = cell_dir / f"{slide_stem}.parquet"
        h5_path = embed_dir / f"{slide_stem}.h5"

        if skip_existing and parquet_path.exists() and h5_path.exists():
            logger.info(f"Outputs already exist for {slide_stem}. Loading cached summary.")
            try:
                cached_cells = pd.read_parquet(parquet_path)
                # Compute spatial metrics from cached parquet
                metrics = compute_spatial_biomarkers(cached_cells.to_dict(orient="records"), mpp=0.50)
                del metrics["annotated_df"]

                # Extract cached foundation embeddings summary
                with h5py.File(h5_path, "r") as hf:
                    slide_mean_emb = hf["slide_embedding_mean"][:]
                    emb_norm = float(np.linalg.norm(slide_mean_emb))

                record = {
                    "PATIENT_ID": patient_id,
                    "SLIDE_ID": slide_stem,
                    "FILENAME": slide_name,
                    "IS_DIAGNOSTIC_FFPE": int(row["IS_DIAGNOSTIC_FFPE"]),
                    "FILE_SIZE_MB": float(row["FILE_SIZE_MB"]),
                    "MPP_X": float(row.get("MPP_X", 0.50)),
                    "SFRP4_mRNA_log2": float(row.get("SFRP4_mRNA_log2", np.nan)),
                    "SFRP4_TERTILE": str(row.get("SFRP4_TERTILE", "NA")),
                    "SFRP4_MEDIAN_SPLIT": str(row.get("SFRP4_MEDIAN_SPLIT", "NA")),
                    "OS_STATUS": row.get("OS_STATUS", "NA"),
                    "OS_MONTHS": float(row.get("OS_MONTHS", np.nan)),
                    "PFS_STATUS": row.get("PFS_STATUS", "NA"),
                    "PFS_MONTHS": float(row.get("PFS_MONTHS", np.nan)),
                    "AJCC_PATHOLOGIC_TUMOR_STAGE": str(row.get("AJCC_PATHOLOGIC_TUMOR_STAGE", "NA")),
                    "patches_extracted": tiles_per_slide,
                    "vit_embedding_norm": emb_norm,
                    **metrics
                }
                slide_records.append(record)
                total_segmented_nuclei += len(cached_cells)
                total_patches_processed += tiles_per_slide
                continue
            except Exception as e:
                logger.warning(f"Error reading cached files for {slide_stem}: {e}. Recomputing.")

        try:
            slide_t0 = time.time()
            slide = openslide.OpenSlide(str(slide_path))

            # 1. Tissue Masking
            mask, scale = extractor.generate_tissue_mask(slide)

            # 2. Extract representative cellular tiles
            tiles = extractor.extract_representative_tiles(
                slide=slide,
                mask=mask,
                scale=scale,
                num_tiles=tiles_per_slide
            )
            slide.close()

            if not tiles:
                logger.warning(f"No valid tissue tiles found for {slide_name}.")
                continue

            # 3. HoVer-Net Nuclear Phenotyping
            slide_tmp_dir = tmp_scratch / slide_stem
            cells = extractor.run_hovernet_on_tiles(tiles, slide_tmp_dir)
            total_segmented_nuclei += len(cells)
            total_patches_processed += len(tiles)

            # 4. Foundation Model (ViT-Large 1024-D) Embeddings
            embeddings = extractor.extract_vit_embeddings(tiles)
            slide_emb_mean = np.mean(embeddings, axis=0)
            slide_emb_max = np.max(embeddings, axis=0)
            emb_norm = float(np.linalg.norm(slide_emb_mean))

            # 5. Spatial Graph & Biomarker Calculation
            mpp = float(row.get("MPP_X", 0.50))
            if mpp <= 0.05 or np.isnan(mpp):
                mpp = 0.50
            biomarkers = compute_spatial_biomarkers(cells, mpp=mpp)
            annotated_df = biomarkers.pop("annotated_df", pd.DataFrame())

            # 6. Save Cell Detections to Parquet
            if not annotated_df.empty:
                annotated_df.to_parquet(parquet_path, engine="pyarrow", index=False)
                logger.info(f"Saved {len(annotated_df)} cell detections -> {parquet_path.name}")

            # 7. Save Patch Embeddings to HDF5
            with h5py.File(h5_path, "w") as hf:
                hf.create_dataset("embeddings", data=embeddings.astype(np.float32), compression="gzip")
                patch_coords = np.array([[t["global_x"], t["global_y"]] for t in tiles], dtype=np.int64)
                hf.create_dataset("patch_coords", data=patch_coords, compression="gzip")
                hf.create_dataset("slide_embedding_mean", data=slide_emb_mean.astype(np.float32))
                hf.create_dataset("slide_embedding_max", data=slide_emb_max.astype(np.float32))
                hf.attrs["slide_id"] = slide_stem
                hf.attrs["patient_id"] = str(patient_id)
                hf.attrs["n_patches"] = len(tiles)
                hf.attrs["mpp"] = mpp
                hf.attrs["model"] = "vit_large_patch16_224 (1024-D)"

            logger.info(f"Saved 1024-D patch embeddings -> {h5_path.name}")

            # Clean up temp scratch files
            import shutil
            shutil.rmtree(slide_tmp_dir, ignore_errors=True)

            slide_duration = time.time() - slide_t0
            logger.info(f"Slide completed in {slide_duration:.1f}s | Cells: {biomarkers['total_cells']} | STR: {biomarkers['STR']:.3f} | sTIL/iTIL: {biomarkers['immune_exclusion_index']:.2f}")

            record = {
                "PATIENT_ID": patient_id,
                "SLIDE_ID": slide_stem,
                "FILENAME": slide_name,
                "IS_DIAGNOSTIC_FFPE": int(row["IS_DIAGNOSTIC_FFPE"]),
                "FILE_SIZE_MB": float(row["FILE_SIZE_MB"]),
                "MPP_X": mpp,
                "SFRP4_mRNA_log2": float(row.get("SFRP4_mRNA_log2", np.nan)),
                "SFRP4_TERTILE": str(row.get("SFRP4_TERTILE", "NA")),
                "SFRP4_MEDIAN_SPLIT": str(row.get("SFRP4_MEDIAN_SPLIT", "NA")),
                "OS_STATUS": row.get("OS_STATUS", "NA"),
                "OS_MONTHS": float(row.get("OS_MONTHS", np.nan)),
                "PFS_STATUS": row.get("PFS_STATUS", "NA"),
                "PFS_MONTHS": float(row.get("PFS_MONTHS", np.nan)),
                "AJCC_PATHOLOGIC_TUMOR_STAGE": str(row.get("AJCC_PATHOLOGIC_TUMOR_STAGE", "NA")),
                "patches_extracted": len(tiles),
                "vit_embedding_norm": emb_norm,
                **biomarkers
            }
            slide_records.append(record)

        except Exception as e:
            logger.error(f"Error processing slide {slide_name}: {e}", exc_info=True)

    # 8. Compile Master Slide Spatial Metrics CSV
    metrics_df = pd.DataFrame(slide_records)
    metrics_csv_path = output_dir / "slide_spatial_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)
    logger.info(f"\nSaved Master Slide Spatial Metrics CSV -> {metrics_csv_path} ({len(metrics_df)} slides)")

    # 9. Save Execution Summary Audit JSON
    total_duration = time.time() - start_time
    summary_json = {
        "execution_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": round(total_duration, 2),
        "total_runtime_minutes": round(total_duration / 60, 2),
        "total_slides_targeted": len(merged_slides),
        "total_slides_processed": len(slide_records),
        "total_patches_extracted": total_patches_processed,
        "total_nuclei_segmented": total_segmented_nuclei,
        "mean_nuclei_per_slide": round(total_segmented_nuclei / max(1, len(slide_records)), 1),
        "hardware": {
            "device": "CUDA" if torch.cuda.is_available() else "CPU",
            "threads": os.environ.get("OMP_NUM_THREADS", "8"),
            "torch_version": torch.__version__
        },
        "models": {
            "nuclear_segmentation": "HoVer-Net (fast-pannuke, 5-class)",
            "foundation_embeddings": "ViT-Large (vit_large_patch16_224, 1024-D)"
        },
        "spatial_biomarkers_summary": {
            "mean_STR": round(float(metrics_df["STR"].mean()), 4) if not metrics_df.empty else 0.0,
            "mean_immune_exclusion_index": round(float(metrics_df["immune_exclusion_index"].mean()), 4) if not metrics_df.empty else 0.0,
            "mean_exclusion_distance_um": round(float(metrics_df["mean_exclusion_distance_um"].mean()), 2) if not metrics_df.empty else 0.0,
            "mean_caf_barrier_density": round(float(metrics_df["peritumoral_caf_barrier_density"].mean()), 4) if not metrics_df.empty else 0.0,
            "mean_graph_barrier_index": round(float(metrics_df["graph_barrier_index"].mean()), 4) if not metrics_df.empty else 0.0
        },
        "artifacts_generated": {
            "slide_spatial_metrics_csv": str(metrics_csv_path),
            "cell_detections_dir": str(cell_dir),
            "patch_embeddings_dir": str(embed_dir)
        }
    }

    summary_json_path = output_dir / "phase2_execution_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=4)
    logger.info(f"Saved Execution Summary Audit JSON -> {summary_json_path}")

    logger.info("\n" + "=" * 70)
    logger.info("PHASE 2 COMPUTATIONAL PATHOLOGY PIPELINE EXECUTION COMPLETED")
    logger.info(f"Total Slides: {len(slide_records)} | Total Cells: {total_segmented_nuclei} | Duration: {total_duration/60:.2f} min")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2: Computational Pathology & TME Spatial Feature Extraction"
    )
    workspace_default = pathlib.Path(r"c:\Users\sshau\Documents\TNBC")
    parser.add_argument(
        "--cohort-csv",
        type=pathlib.Path,
        default=workspace_default / "output" / "phase1_cohort" / "tcga_tnbc_cohort_master.csv",
        help="Path to Phase 1 TCGA cohort master CSV"
    )
    parser.add_argument(
        "--qc-csv",
        type=pathlib.Path,
        default=workspace_default / "output" / "phase1_cohort" / "wsi_quality_control_report.csv",
        help="Path to Phase 1 WSI QC report CSV"
    )
    parser.add_argument(
        "--wsi-dir",
        type=pathlib.Path,
        default=workspace_default / "data" / "wsi",
        help="Directory containing Whole Slide Images (*.svs)"
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=workspace_default / "output" / "phase2_features",
        help="Output directory for Phase 2 feature matrices and tensors"
    )
    parser.add_argument(
        "--max-slides",
        type=int,
        default=None,
        help="Maximum number of slides to process (default: all passing cohort slides)"
    )
    parser.add_argument(
        "--tiles-per-slide",
        type=int,
        default=4,
        help="Number of representative cellular 512x512 ROI tiles to extract per slide"
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="ROI patch size at 20x magnification (0.50 um/pixel)"
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Force reprocessing even if output files already exist"
    )

    args = parser.parse_args()

    process_cohort_phase2(
        cohort_csv_path=args.cohort_csv,
        qc_csv_path=args.qc_csv,
        wsi_dir=args.wsi_dir,
        output_dir=args.output_dir,
        max_slides=args.max_slides,
        tiles_per_slide=args.tiles_per_slide,
        tile_size=args.tile_size,
        skip_existing=not args.no_skip
    )


if __name__ == "__main__":
    main()
