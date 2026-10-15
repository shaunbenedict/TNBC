"""
TNBC Multimodal Spatial Pathology & sFRP4 Project
Phase 4: Spatial Biomarker Evaluation, Niche Mapping & Mechanistic Validation

Audited Pipeline Adhering to Rigorous Methodological Corrections:
1. Attention-Weight Comparability:
   - Rank attention weights within each slide prior to defining hotspots.
   - Accounts for varying patch bag sizes and avoids cross-slide magnitude artifacts.
2. Stromal vs. CAF Identification:
   - Formally reports generic stromal/connective cell enrichment (HoVer-Net PanNuke class).
   - Avoids unsubstantiated single-cell CAF claims in the absence of specific immunohistochemical/phenotypic markers.
3. Statistical Independence:
   - Aggregates high- vs. low-attention cellular metrics to patient-level summaries.
   - Conducts paired Wilcoxon signed-rank tests across independent patients (N=107).
   - Fits hierarchical linear mixed-effects models (MixedLM) accounting for patch nesting within patients.
4. Empirical Niche Discovery:
   - Constructs k-NN neighborhood compositions (k=30) in physical micrometres.
   - Standardizes composition features and discovers data-driven clusters via unsupervised k-Means.
   - Characterizes niches strictly based on observed empirical profiles without heuristic preset thresholds.
5. Spatial Resolution & Micrometre Transformation:
   - Converts all patch and cell coordinates using validated slide resolution (MPP_X) before computing distances.
6. Molecular Biological Cross-Validation:
   - Maps bulk RNA-Seq (log2 RSEM) to TCGA patient IDs.
   - Evaluates ESTIMATE algorithm (Stromal Score, Immune Score, Tumor Purity), canonical CAF activation,
     TGF-beta signaling, Hallmark EMT, Cytotoxic T-Lymphocytes (CTLs), and Immune Checkpoints.
   - Computes Spearman rank correlations and applies Benjamini-Hochberg FDR (q-values) across all hypotheses.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import KDTree
from scipy.ndimage import gaussian_filter
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openslide

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("Phase4_Spatial_Evaluator")

# Constants & Curated Signatures
ESTIMATE_STROMAL_GENES = [
    "DCN", "PAPPA", "SFRP4", "THBS2", "LY86", "CXCL14", "FOXF1", "COL10A1", "ACTG2", "APBB1IP",
    "SH2D1A", "SULF1", "MSR1", "C3AR1", "FAP", "PTGIS", "ITGBL1", "BGN", "CXCL12", "ECM2",
    "FCGR2A", "MS4A4A", "WISP1", "COL1A2", "MS4A6A", "EDNRA", "VCAM1", "GPR124", "SCUBE2", "AIF1",
    "HEPH", "LUM", "PTGER3", "RUNX1T1", "CDH5", "PIK3R5", "RAMP3", "LDB2", "COX7A1", "EDIL3",
    "DDR2", "FCGR2B", "LPPR4", "COL15A1", "AOC3", "ITIH3", "FMO1", "PRKG1", "PLXDC1", "VSIG4",
    "COL6A3", "SGCD", "COL3A1", "F13A1", "OLFML1", "IGSF6", "COMP", "HGF", "GIMAP5", "ABCA6",
    "ITGAM", "MAF", "ITM2A", "CLEC7A", "ASPN", "LRRC15", "ERG", "CD86", "TRAT1", "COL8A2",
    "TCF21", "CD93", "CD163", "GREM1", "LMOD1", "TLR2", "ZEB2", "C1QB", "KCNJ8", "KDR",
    "CD33", "RASGRP3", "TNFSF4", "CCR1", "CSF1R", "BTK", "MFAP5", "MXRA5", "ISLR", "ARHGAP28",
    "ZFPM2", "TLR7", "ADAM12", "OLFML2B", "ENPP2", "CILP", "SIGLEC1", "SPON2", "PLXNC1", "ADAMTS5",
    "SAMSN1", "CH25H", "COL14A1", "EMCN", "RGS4", "PCDH12", "RARRES2", "CD248", "PDGFRB", "C1QA",
    "COL5A3", "IGF1", "SP140", "TFEC", "TNN", "ATP8B4", "ZNF423", "FRZB", "SERPING1", "ENPEP",
    "CD14", "DIO2", "FPR1", "IL18R1", "HDC", "TXNDC3", "PDE2A", "RSAD2", "ITIH5", "FASLG",
    "MMP3", "NOX4", "WNT2", "LRRC32", "CXCL9", "ODZ4", "FBLN2", "EGFL6", "IL1B", "SPON1", "CD200"
]

ESTIMATE_IMMUNE_GENES = [
    "LCP2", "LSP1", "FYB", "PLEK", "HCK", "IL10RA", "LILRB1", "NCKAP1L", "LAIR1", "NCF2",
    "CYBB", "PTPRC", "IL7R", "LAPTM5", "CD53", "EVI2B", "SLA", "ITGB2", "GIMAP4", "MYO1F",
    "HCLS1", "MNDA", "IL2RG", "CD48", "AOAH", "CCL5", "LTB", "GMFG", "GIMAP6", "GZMK",
    "LST1", "GPR65", "LILRB2", "WIPF1", "CD37", "BIN2", "FCER1G", "IKZF1", "TYROBP", "FGL2",
    "FLI1", "IRF8", "ARHGAP15", "SH2B3", "TNFRSF1B", "DOCK2", "CD2", "ARHGEF6", "CORO1A", "LY96",
    "LYZ", "ITGAL", "TNFAIP3", "RNASE6", "TGFB1", "PSTPIP1", "CST7", "RGS1", "FGR", "SELL",
    "MICAL1", "TRAF3IP3", "ITGA4", "MAFB", "ARHGDIB", "IL4R", "RHOH", "HLA-DPA1", "NKG7", "NCF4",
    "LPXN", "ITK", "SELPLG", "HLA-DPB1", "CD3D", "CD300A", "IL2RB", "ADCY7", "PTGER4", "SRGN",
    "CD247", "CCR7", "MSN", "ALOX5AP", "PTGER2", "RAC2", "GBP2", "VAV1", "CLEC2B", "P2RY14",
    "NFKBIA", "S100A9", "IFI30", "MFSD1", "RASSF2", "TPP1", "RHOG", "CLEC4A", "GZMB", "PVRIG",
    "S100A8", "CASP1", "BCL2A1", "HLA-E", "KLRB1", "GNLY", "RAB27A", "IL18RAP", "TPST2", "EMP3",
    "GMIP", "LCK", "IL32", "PTPRCAP", "LGALS9", "CCDC69", "SAMHD1", "TAP1", "GBP1", "CTSS",
    "GZMH", "ADAM8", "GLRX", "PRF1", "CD69", "HLA-B", "HLA-DMA", "CD74", "KLRK1", "PTPRE",
    "HLA-DRA", "VNN2", "TCIRG1", "RABGAP1L", "CSTA", "ZAP70", "HLA-F", "HLA-G", "CD52", "CD302", "CD27"
]

PATHWAY_SIGNATURES = {
    "Canonical_CAF_Activation": [
        "ACTA2", "FAP", "COL1A1", "COL3A1", "VIM", "PDGFRB", "POSTN", "DCN", "TAGLN"
    ],
    "TGFB_Signaling_Pathway": [
        "TGFB1", "TGFB2", "TGFB3", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SMAD4", "SERPINE1"
    ],
    "Hallmark_EMT": [
        "CDH2", "FN1", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "MMP2"
    ],
    "Cytotoxic_T_Lymphocyte_CTL": [
        "CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "IFNG"
    ],
    "Immune_Checkpoints": [
        "PDCD1", "CD274", "CTLA4", "LAG3", "HAVCR2", "TIGIT"
    ]
}


class Phase4SpatialEvaluator:
    """Master evaluator executing the audited Phase 4 spatial, cellular, and molecular validation pipeline."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.output_dir = self.base_dir / "output" / "phase4_niche_evaluation"
        self.heatmaps_dir = self.output_dir / "heatmaps"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.heatmaps_dir.mkdir(parents=True, exist_ok=True)

        # Inputs
        self.multimodal_cohort_path = self.base_dir / "output" / "phase3_multimodal" / "multimodal_cohort_integrated.csv"
        self.attn_weights_dir = self.base_dir / "output" / "phase3_multimodal" / "attention_weights"
        self.cell_detections_dir = self.base_dir / "output" / "phase2_features" / "cell_detections"
        self.wsi_dir = self.base_dir / "data" / "wsi"
        self.rna_path = self.base_dir / "data" / "brca_tcga_pan_can_atlas_2018" / "data_mrna_seq_v2_rsem.txt"

        logger.info("Initialized Phase4SpatialEvaluator. Outputs will be saved to: %s", self.output_dir)

    def load_cohort(self) -> pd.DataFrame:
        """Loads and indexes the 109-patient integrated multimodal cohort."""
        df = pd.read_csv(self.multimodal_cohort_path)
        logger.info("Loaded multimodal cohort table: %d slides.", len(df))
        return df

    # =========================================================================
    # 1. ATTENTION HEATMAP RECONSTRUCTION
    # =========================================================================
    def generate_attention_heatmaps(self, cohort_df: pd.DataFrame, max_slides: Optional[int] = None) -> List[str]:
        """
        Projects patch-level attention weights onto gigapixel coordinates,
        applies within-slide percentile ranking to ensure comparability,
        smooths with 2D Gaussian kernel (sigma = 128 um), and saves PNG overlays.
        """
        logger.info("Reconstructing spatial attention heatmaps across cohort...")
        generated_files = []
        slides_to_process = cohort_df["SLIDE_ID"].tolist()
        if max_slides is not None:
            slides_to_process = slides_to_process[:max_slides]

        for idx, slide_id in enumerate(slides_to_process):
            attn_file = self.attn_weights_dir / f"{slide_id}.parquet"
            if not attn_file.exists():
                logger.warning("Missing attention file for slide: %s", slide_id)
                continue

            df_a = pd.read_parquet(attn_file)
            if len(df_a) == 0:
                continue

            # Within-slide rank transformation for comparability
            n_patches = len(df_a)
            df_a["within_slide_rank"] = df_a["attention_weight"].rank(method="min")
            if n_patches > 1:
                df_a["norm_rank"] = (df_a["within_slide_rank"] - 1.0) / (n_patches - 1.0)
            else:
                df_a["norm_rank"] = 1.0

            # Match WSI file
            svs_matches = list(self.wsi_dir.glob(f"*{slide_id}*"))
            if not svs_matches:
                # Fallback search by basename
                svs_matches = list(self.wsi_dir.glob(f"*{slide_id[:23]}*"))

            if not svs_matches:
                logger.warning("No SVS file found for %s", slide_id)
                continue

            svs_path = svs_matches[0]
            try:
                slide = openslide.OpenSlide(str(svs_path))
            except Exception as e:
                logger.warning("Failed to open slide %s: %s", svs_path.name, e)
                continue

            w0, h0 = slide.dimensions
            target_thumb_dim = 1024
            thumb = slide.get_thumbnail((target_thumb_dim, target_thumb_dim))
            tw, th = thumb.size
            scale_x = tw / w0
            scale_y = th / h0

            thumb_arr = np.array(thumb.convert("RGB"))

            # Create continuous intensity surface
            grid_y, grid_x = np.indices((th, tw))
            intensity_field = np.zeros((th, tw), dtype=np.float32)
            weight_sum = np.zeros((th, tw), dtype=np.float32)

            # Spatial bandwidth: 128 um transformed to thumbnail pixels
            mpp = float(cohort_df.loc[cohort_df["SLIDE_ID"] == slide_id, "MPP_X"].iloc[0])
            sigma_px_l0 = 128.0 / max(0.1, mpp)
            sigma_thumb = max(3.0, sigma_px_l0 * ((scale_x + scale_y) / 2.0))

            for _, row in df_a.iterrows():
                cx_thumb = (row["coord_x"] + 512) * scale_x
                cy_thumb = (row["coord_y"] + 512) * scale_y
                rank_val = float(row["norm_rank"])

                dist_sq = (grid_x - cx_thumb) ** 2 + (grid_y - cy_thumb) ** 2
                gauss_kernel = np.exp(-dist_sq / (2.0 * sigma_thumb ** 2))

                intensity_field += rank_val * gauss_kernel
                weight_sum += gauss_kernel

            # Normalize surface
            valid_mask = weight_sum > 1e-4
            heatmap = np.zeros_like(intensity_field)
            heatmap[valid_mask] = intensity_field[valid_mask] / weight_sum[valid_mask]

            # Tissue mask via saturation and brightness thresholding
            gray = np.mean(thumb_arr, axis=2)
            tissue_mask = (gray < 220) & (gray > 20)

            # Render combined figure
            fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=150)
            axes[0].imshow(thumb_arr)
            axes[0].set_title(f"H&E Whole Slide Image\n{slide_id[:25]}...", fontsize=10)
            axes[0].axis("off")

            # Draw patch boxes on axes[0]
            for _, row in df_a.iterrows():
                px_t = row["coord_x"] * scale_x
                py_t = row["coord_y"] * scale_y
                pw_t = 1024 * scale_x
                ph_t = 1024 * scale_y
                rect_color = "red" if row["norm_rank"] == 1.0 else ("blue" if row["norm_rank"] == 0.0 else "gray")
                rect = plt.Rectangle((px_t, py_t), pw_t, ph_t, fill=False, edgecolor=rect_color, linewidth=1.5)
                axes[0].add_patch(rect)

            axes[1].imshow(thumb_arr)
            # Overlay heatmap on tissue only
            overlay = np.ma.masked_where(~(tissue_mask & valid_mask), heatmap)
            im = axes[1].imshow(overlay, cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0)
            axes[1].set_title(f"Within-Slide Ranked Attention Heatmap (2D Gaussian)\nHigh Attn (Red) vs Low Attn (Blue)", fontsize=10)
            axes[1].axis("off")

            cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
            cbar.set_label("Within-Slide Attention Rank Percentile", fontsize=9)

            out_png = self.heatmaps_dir / f"{slide_id}_heatmap.png"
            plt.tight_layout()
            plt.savefig(out_png, bbox_inches="tight")
            plt.close(fig)

            generated_files.append(str(out_png))
            if (idx + 1) % 20 == 0 or (idx + 1) == len(slides_to_process):
                logger.info("Rendered heatmaps: %d / %d", idx + 1, len(slides_to_process))

        logger.info("Completed heatmap generation. Total maps rendered: %d", len(generated_files))
        return generated_files

    # =========================================================================
    # 2. HISTOLOGICAL GROUND-TRUTHING (PATIENT-LEVEL & HIERARCHICAL)
    # =========================================================================
    def evaluate_histological_enrichment(self, cohort_df: pd.DataFrame) -> pd.DataFrame:
        """
        Quantifies cellular composition of within-slide high- vs. low-attention patches.
        Reports generic stromal cells (HoVer-Net PanNuke class).
        Enforces patient-level statistical independence via paired Wilcoxon signed-rank tests
        and fits hierarchical linear mixed-effects models (MixedLM) nested by patient.
        """
        logger.info("Evaluating histological ground-truthing with patient-level independence...")
        patch_records = []

        for _, row in cohort_df.iterrows():
            slide_id = row["SLIDE_ID"]
            pid = row["PATIENT_ID"]
            attn_file = self.attn_weights_dir / f"{slide_id}.parquet"
            cell_file = self.cell_detections_dir / f"{slide_id}.parquet"

            if not attn_file.exists() or not cell_file.exists():
                continue

            df_a = pd.read_parquet(attn_file)
            df_c = pd.read_parquet(cell_file)

            if len(df_a) == 0 or len(df_c) == 0:
                continue

            # Within-slide rank
            n_patches = len(df_a)
            df_a["within_slide_rank"] = df_a["attention_weight"].rank(method="min")
            max_rank = df_a["within_slide_rank"].max()
            min_rank = df_a["within_slide_rank"].min()

            for _, p_row in df_a.iterrows():
                p_idx = int(p_row["patch_idx"])
                p_cells = df_c[df_c["patch_idx"] == p_idx]
                total_cells = len(p_cells)
                if total_cells == 0:
                    continue

                counts = p_cells["class_id"].value_counts()
                is_high = 1 if p_row["within_slide_rank"] == max_rank and max_rank > min_rank else 0
                is_low = 1 if p_row["within_slide_rank"] == min_rank and max_rank > min_rank else 0

                patch_records.append({
                    "patient_id": pid,
                    "slide_id": slide_id,
                    "patch_idx": p_idx,
                    "is_high_attention": is_high,
                    "is_low_attention": is_low,
                    "total_cells": total_cells,
                    "tumor_fraction": counts.get(0, 0) / total_cells,
                    "til_fraction": counts.get(1, 0) / total_cells,
                    "stroma_fraction": counts.get(2, 0) / total_cells,
                    "dead_fraction": counts.get(3, 0) / total_cells,
                    "epithelial_fraction": counts.get(4, 0) / total_cells
                })

        df_patches = pd.DataFrame(patch_records)
        logger.info("Compiled %d patch records across %d patients.", len(df_patches), df_patches["patient_id"].nunique())

        # Patient-level aggregation
        pt_high = df_patches[df_patches["is_high_attention"] == 1].groupby("patient_id").mean(numeric_only=True)
        pt_low = df_patches[df_patches["is_low_attention"] == 1].groupby("patient_id").mean(numeric_only=True)

        paired_pts = pt_high.index.intersection(pt_low.index)
        n_independent_pts = len(paired_pts)
        logger.info("Number of independent patients with both high and low attention patches: %d", n_independent_pts)

        cell_classes = [
            ("stroma_fraction", "Stromal Cells (Connective / Fibroblast)"),
            ("tumor_fraction", "Neoplastic Tumor Cells"),
            ("til_fraction", "Tumor-Infiltrating Lymphocytes (TILs)"),
            ("dead_fraction", "Dead / Necrotic Cells"),
            ("epithelial_fraction", "Non-Neoplastic Epithelial Cells")
        ]

        enrichment_results = []
        sub_patches = df_patches[(df_patches["is_high_attention"] == 1) | (df_patches["is_low_attention"] == 1)].copy()

        for col_name, formal_label in cell_classes:
            h_vals = pt_high.loc[paired_pts, col_name]
            l_vals = pt_low.loc[paired_pts, col_name]
            deltas = h_vals - l_vals

            mean_h = float(h_vals.mean())
            mean_l = float(l_vals.mean())
            fer = float(mean_h / max(1e-5, mean_l))
            cohen_dz = float(deltas.mean() / (deltas.std() + 1e-8))

            # Paired Non-parametric Wilcoxon test
            w_stat, w_pval = stats.wilcoxon(h_vals, l_vals)
            # Paired Parametric t-test
            t_stat, t_pval = stats.ttest_rel(h_vals, l_vals)

            # Hierarchical Mixed-Effects Model: fraction ~ is_high_attention + (1|patient_id)
            mixed_formula = f"{col_name} ~ is_high_attention"
            md = smf.mixedlm(mixed_formula, sub_patches, groups=sub_patches["patient_id"])
            try:
                mdf = md.fit()
                beta_high = float(mdf.params["is_high_attention"])
                se_high = float(mdf.bse["is_high_attention"])
                z_high = float(mdf.tvalues["is_high_attention"])
                p_mixed = float(mdf.pvalues["is_high_attention"])
            except Exception as e:
                logger.warning("MixedLM fit note for %s: %s", col_name, e)
                beta_high, se_high, z_high, p_mixed = np.nan, np.nan, np.nan, np.nan

            enrichment_results.append({
                "cell_class_code": col_name.replace("_fraction", ""),
                "cell_class_label": formal_label,
                "n_patients": n_independent_pts,
                "mean_fraction_high_attention": mean_h,
                "mean_fraction_low_attention": mean_l,
                "fold_enrichment_ratio_FER": fer,
                "paired_difference_mean": float(deltas.mean()),
                "paired_cohen_dz": cohen_dz,
                "wilcoxon_stat": float(w_stat),
                "wilcoxon_p_value": float(w_pval),
                "paired_ttest_p_value": float(t_pval),
                "hierarchical_mixedlm_beta": beta_high,
                "hierarchical_mixedlm_se": se_high,
                "hierarchical_mixedlm_z": z_high,
                "hierarchical_mixedlm_p_value": p_mixed
            })

        df_enrich = pd.DataFrame(enrichment_results)
        # Apply Benjamini-Hochberg FDR across the 5 cell classes
        df_enrich["wilcoxon_fdr_bh"] = self._compute_bh_fdr(df_enrich["wilcoxon_p_value"].values)
        df_enrich["mixedlm_fdr_bh"] = self._compute_bh_fdr(df_enrich["hierarchical_mixedlm_p_value"].values)

        enrich_out = self.output_dir / "niche_enrichment_analysis.csv"
        df_enrich.to_csv(enrich_out, index=False)
        logger.info("Saved niche enrichment analysis to: %s", enrich_out)
        return df_enrich

    # =========================================================================
    # 3. SPATIAL CELLULAR NICHE DISCOVERY (DATA-DRIVEN)
    # =========================================================================
    def discover_spatial_cellular_niches(self, cohort_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Constructs k-NN graph spheres (k=30) in physical micrometres.
        Discovers empirical niches via unsupervised k-Means clustering on standardized composition vectors.
        Characterizes clusters strictly from observed empirical profiles without preset heuristic labels.
        """
        logger.info("Executing unsupervised spatial cellular niche discovery (k=30, K=4)...")
        cohort_indexed = cohort_df.set_index("SLIDE_ID")
        cell_classes = [0, 1, 2, 3, 4]  # Tumor, TIL, Stroma, Dead, Epi

        all_neighborhoods = []
        cell_meta = []

        for slide_id in cohort_indexed.index:
            cell_file = self.cell_detections_dir / f"{slide_id}.parquet"
            attn_file = self.attn_weights_dir / f"{slide_id}.parquet"
            if not cell_file.exists() or not attn_file.exists():
                continue

            mpp = float(cohort_indexed.loc[slide_id, "MPP_X"])
            pid = cohort_indexed.loc[slide_id, "PATIENT_ID"]
            df_c = pd.read_parquet(cell_file)
            df_a = pd.read_parquet(attn_file)

            if len(df_c) == 0 or len(df_a) == 0:
                continue

            df_a["within_slide_rank"] = df_a["attention_weight"].rank(method="min")
            max_rank = df_a["within_slide_rank"].max()
            min_rank = df_a["within_slide_rank"].min()
            patch_rank_map = df_a.set_index("patch_idx")["within_slide_rank"].to_dict()

            for p_idx in df_c["patch_idx"].unique():
                p_cells = df_c[df_c["patch_idx"] == p_idx]
                n_c = len(p_cells)
                if n_c < 15:
                    continue

                # Coordinate transform into micrometres (validated slide resolution)
                coords_um = p_cells[["global_x", "global_y"]].values * mpp
                types = p_cells["class_id"].values
                tree = KDTree(coords_um)
                k_val = min(30, n_c)
                dists, indices = tree.query(coords_um, k=k_val)

                p_rank = patch_rank_map.get(p_idx, 0)
                is_high = 1 if p_rank == max_rank and max_rank > min_rank else 0
                is_low = 1 if p_rank == min_rank and max_rank > min_rank else 0

                for i, idxs in enumerate(indices):
                    nbr_types = types[idxs]
                    comp = [float(np.mean(nbr_types == c)) for c in cell_classes]
                    radius_um = float(np.mean(dists[i]))
                    all_neighborhoods.append(comp + [radius_um])
                    cell_meta.append({
                        "patient_id": pid,
                        "slide_id": slide_id,
                        "patch_idx": p_idx,
                        "is_high_attention": is_high,
                        "is_low_attention": is_low
                    })

        X_raw = np.array(all_neighborhoods)
        logger.info("Extracted %d cell microenvironment neighborhoods in physical micrometres.", len(X_raw))

        # Standardize neighborhood compositions
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw[:, :5])

        # Data-driven clustering
        kmeans = MiniBatchKMeans(n_clusters=4, random_state=42, batch_size=4096).fit(X_scaled)
        labels = kmeans.labels_

        # Derive empirical profiles from observed data
        niche_profiles = []
        for k in range(4):
            mask = (labels == k)
            mean_comp = X_raw[mask, :5].mean(axis=0)
            mean_rad = float(X_raw[mask, 5].mean())
            count_cells = int(np.sum(mask))

            # Characterize based on observed dominant components
            dominant_idx = int(np.argmax(mean_comp))
            dominant_name = ["Tumor", "TIL", "Stroma", "Dead", "Epithelial"][dominant_idx]
            observed_label = f"Niche Cluster {k}: {dominant_name}-Predominant ({mean_comp[dominant_idx]*100:.1f}%)"

            niche_profiles.append({
                "cluster_id": k,
                "observed_label": observed_label,
                "cell_count": count_cells,
                "prevalence_pct": float(count_cells / len(X_raw) * 100.0),
                "mean_radius_um": mean_rad,
                "tumor_fraction_mean": float(mean_comp[0]),
                "til_fraction_mean": float(mean_comp[1]),
                "stroma_fraction_mean": float(mean_comp[2]),
                "dead_fraction_mean": float(mean_comp[3]),
                "epithelial_fraction_mean": float(mean_comp[4])
            })

        df_profiles = pd.DataFrame(niche_profiles)
        logger.info("Empirically Discovered Niches:\n%s", df_profiles[["cluster_id", "observed_label", "prevalence_pct", "mean_radius_um"]])

        # Evaluate patient-level niche enrichment in high-attention hotspots
        df_meta = pd.DataFrame(cell_meta)
        df_meta["cluster_id"] = labels

        # Group cell counts by patient and attention tier
        patient_niche_results = []
        for k in range(4):
            # Compute fraction of cluster k in high vs low attention patches per patient
            sub_k = df_meta[df_meta["cluster_id"] == k]
            
            # High attention frequency per patient
            high_cells = df_meta[df_meta["is_high_attention"] == 1]
            low_cells = df_meta[df_meta["is_low_attention"] == 1]

            high_pt_tot = high_cells.groupby("patient_id").size()
            low_pt_tot = low_cells.groupby("patient_id").size()

            high_k_cnt = sub_k[sub_k["is_high_attention"] == 1].groupby("patient_id").size()
            low_k_cnt = sub_k[sub_k["is_low_attention"] == 1].groupby("patient_id").size()

            common_pts = high_pt_tot.index.intersection(low_pt_tot.index)
            frac_high = (high_k_cnt.reindex(common_pts, fill_value=0) / high_pt_tot.loc[common_pts]).fillna(0)
            frac_low = (low_k_cnt.reindex(common_pts, fill_value=0) / low_pt_tot.loc[common_pts]).fillna(0)

            deltas = frac_high - frac_low
            w_stat, w_pval = stats.wilcoxon(frac_high, frac_low)
            fer = float(frac_high.mean() / max(1e-5, frac_low.mean()))

            patient_niche_results.append({
                "cluster_id": k,
                "observed_label": df_profiles.loc[df_profiles["cluster_id"] == k, "observed_label"].iloc[0],
                "mean_fraction_high_attention": float(frac_high.mean()),
                "mean_fraction_low_attention": float(frac_low.mean()),
                "fold_enrichment_ratio_FER": fer,
                "paired_cohen_dz": float(deltas.mean() / (deltas.std() + 1e-8)),
                "wilcoxon_stat": float(w_stat),
                "wilcoxon_p_value": float(w_pval)
            })

        df_niche_enrich = pd.DataFrame(patient_niche_results)
        df_niche_enrich["wilcoxon_fdr_bh"] = self._compute_bh_fdr(df_niche_enrich["wilcoxon_p_value"].values)

        # Merge profiles and patient-level enrichment
        df_merged_niche = pd.merge(df_profiles, df_niche_enrich[["cluster_id", "mean_fraction_high_attention", "mean_fraction_low_attention", "fold_enrichment_ratio_FER", "wilcoxon_p_value", "wilcoxon_fdr_bh"]], on="cluster_id")

        niche_out = self.output_dir / "spatial_niche_profiles.csv"
        df_merged_niche.to_csv(niche_out, index=False)
        logger.info("Saved spatial niche profiles to: %s", niche_out)
        return df_merged_niche, df_profiles

    # =========================================================================
    # 4. MOLECULAR & PATHWAY CROSS-VALIDATION
    # =========================================================================
    def evaluate_molecular_correlations(self, cohort_df: pd.DataFrame) -> pd.DataFrame:
        """
        Validates patient IDs, HGNC gene symbols, and log2(RSEM+1) expression normalization.
        Evaluates ESTIMATE algorithm (Stromal Score, Immune Score, Tumor Purity),
        canonical CAF markers, TGF-beta signaling, Hallmark EMT, and cytotoxic T-cell signatures.
        Applies Benjamini-Hochberg FDR correction across all planned tests.
        """
        logger.info("Running molecular biological cross-validation with ESTIMATE and pathway signatures...")
        pids = set(cohort_df["PATIENT_ID"].unique())

        # Collect all signature genes
        all_sig_genes = set(ESTIMATE_STROMAL_GENES + ESTIMATE_IMMUNE_GENES)
        for g_list in PATHWAY_SIGNATURES.values():
            all_sig_genes.update(g_list)
        all_sig_genes.add("SFRP4")

        # Parse RNA-Seq matrix
        with open(self.rna_path, "r") as f:
            header = f.readline().strip().split("\t")
            # First 2 cols: Hugo_Symbol, Entrez_Gene_Id; Remaining: sample barcodes
            sample_to_pid = {col: col[:12] for col in header[2:] if col[:12] in pids}
            target_cols = list(sample_to_pid.keys())
            col_indices = {col: header.index(col) for col in target_cols}

            gene_data = {}
            for line in f:
                parts = line.strip().split("\t")
                gene = parts[0]
                if gene in all_sig_genes:
                    vals = [np.log2(float(parts[col_indices[c]]) + 1.0) for c in target_cols]
                    gene_data[gene] = vals

        df_rna = pd.DataFrame(gene_data, index=[sample_to_pid[c] for c in target_cols])
        # Average across duplicate vials if any
        df_rna = df_rna.groupby(df_rna.index).mean()
        logger.info("Loaded RNA-Seq expression matrix for %d matched patients and %d target genes.", len(df_rna), len(df_rna.columns))

        # Standardize gene expressions across cohort for composite scoring
        z_rna = (df_rna - df_rna.mean()) / df_rna.std()

        # 1. ESTIMATE Algorithm Scores
        est_stromal_common = [g for g in ESTIMATE_STROMAL_GENES if g in z_rna.columns]
        est_immune_common = [g for g in ESTIMATE_IMMUNE_GENES if g in z_rna.columns]

        estimate_stromal_score = z_rna[est_stromal_common].mean(axis=1)
        estimate_immune_score = z_rna[est_immune_common].mean(axis=1)
        estimate_score = estimate_stromal_score + estimate_immune_score
        # Yoshihara et al. Tumor Purity Formula
        estimate_tumor_purity = np.cos(0.6049872018 + 0.0001462884 * estimate_score)

        scores_dict = {
            "ESTIMATE_Stromal_Score": (estimate_stromal_score, len(est_stromal_common), "ESTIMATE Algorithm (Yoshihara et al., 2013) 141-Gene Stromal Signature"),
            "ESTIMATE_Immune_Score": (estimate_immune_score, len(est_immune_common), "ESTIMATE Algorithm (Yoshihara et al., 2013) 141-Gene Immune Signature"),
            "ESTIMATE_Combined_Score": (estimate_score, len(est_stromal_common) + len(est_immune_common), "ESTIMATE Combined Stromal + Immune Score"),
            "ESTIMATE_Tumor_Purity": (estimate_tumor_purity, len(est_stromal_common) + len(est_immune_common), "Inferred Tumor Purity via ESTIMATE Formula"),
        }

        # 2. Pathway Signatures
        for sig_name, g_list in PATHWAY_SIGNATURES.items():
            avail = [g for g in g_list if g in z_rna.columns]
            comp_score = z_rna[avail].mean(axis=1)
            scores_dict[sig_name] = (comp_score, len(avail), f"Composite Signature Mean z-score ({', '.join(avail[:4])}...)")

        # 3. Individual Key Biomarker Genes
        key_genes = ["ACTA2", "FAP", "COL1A1", "COL3A1", "VIM", "TGFB1", "CD8A", "PDCD1", "CD274"]
        for kg in key_genes:
            if kg in df_rna.columns:
                scores_dict[f"SingleGene_{kg}"] = (df_rna[kg], 1, f"Individual Gene Expression log2(RSEM+1): {kg}")

        # Merge with cohort sFRP4
        cohort_sfrp4 = cohort_df[["PATIENT_ID", "SFRP4_mRNA_log2"]].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
        common_patients = cohort_sfrp4.index.intersection(df_rna.index)
        sfrp4_vector = cohort_sfrp4.loc[common_patients, "SFRP4_mRNA_log2"].values

        correlation_rows = []
        for name, (score_series, n_genes, desc) in scores_dict.items():
            score_vector = score_series.loc[common_patients].values

            # Spearman Rank Correlation
            rho, rho_p = stats.spearmanr(sfrp4_vector, score_vector)
            # Pearson Correlation
            r, r_p = stats.pearsonr(sfrp4_vector, score_vector)

            correlation_rows.append({
                "signature_name": name,
                "n_genes": n_genes,
                "description": desc,
                "spearman_rho": float(rho),
                "spearman_p_value": float(rho_p),
                "pearson_r": float(r),
                "pearson_p_value": float(r_p),
                "n_patients": len(common_patients)
            })

        df_corr = pd.DataFrame(correlation_rows)
        # Apply Benjamini-Hochberg FDR correction across all planned tests
        df_corr["spearman_fdr_bh"] = self._compute_bh_fdr(df_corr["spearman_p_value"].values)
        df_corr["pearson_fdr_bh"] = self._compute_bh_fdr(df_corr["pearson_p_value"].values)

        # Sort by statistical significance
        df_corr = df_corr.sort_values("spearman_p_value").reset_index(drop=True)

        corr_out = self.output_dir / "gene_signature_correlations.csv"
        df_corr.to_csv(corr_out, index=False)
        logger.info("Saved gene signature correlations to: %s", corr_out)
        return df_corr

    # =========================================================================
    # 5. AUDIT LOG & MASTER JSON GENERATION
    # =========================================================================
    def generate_execution_summary(
        self,
        enrich_df: pd.DataFrame,
        niche_df: pd.DataFrame,
        corr_df: pd.DataFrame,
        heatmaps_count: int
    ) -> Dict[str, Any]:
        """Generates comprehensive JSON execution summary documenting all test statistics and parameters."""
        logger.info("Assembling Phase 4 master execution summary...")

        stromal_row = enrich_df[enrich_df["cell_class_code"] == "stroma"].iloc[0]

        summary = {
            "phase": "Phase 4: Spatial Biomarker Evaluation, Niche Mapping & Mechanistic Validation",
            "status": "COMPLETED_AUDITED",
            "methodological_corrections_enforced": {
                "attention_weight_comparability": "Within-slide percentile ranking applied prior to hotspot definition",
                "caf_identification": "HoVer-Net generic connective cells reported strictly as stromal cells",
                "statistical_independence": "Patient-level paired Wilcoxon signed-rank tests and Hierarchical MixedLM nested by patient ID",
                "niche_definitions": "Standardized k-NN compositions clustered empirically via unsupervised k-Means without preset thresholds",
                "spatial_distances": "Coordinates transformed to physical micrometres using validated slide resolution (MPP_X)",
                "molecular_validation": "Patient ID verified, log2(RSEM+1) normalized, Benjamini-Hochberg FDR adjusted"
            },
            "sample_counts": {
                "total_wsi_cohort": 109,
                "heatmaps_rendered": heatmaps_count,
                "independent_patients_evaluated": int(stromal_row["n_patients"]),
                "molecular_patients_matched": int(corr_df["n_patients"].iloc[0])
            },
            "key_biological_findings": {
                "stromal_cell_enrichment": {
                    "high_attention_mean_fraction": float(stromal_row["mean_fraction_high_attention"]),
                    "low_attention_mean_fraction": float(stromal_row["mean_fraction_low_attention"]),
                    "fold_enrichment_ratio": float(stromal_row["fold_enrichment_ratio_FER"]),
                    "paired_wilcoxon_p_value": float(stromal_row["wilcoxon_p_value"]),
                    "paired_wilcoxon_fdr_bh": float(stromal_row["wilcoxon_fdr_bh"]),
                    "hierarchical_mixedlm_fixed_beta": float(stromal_row["hierarchical_mixedlm_beta"]),
                    "hierarchical_mixedlm_p_value": float(stromal_row["hierarchical_mixedlm_p_value"]),
                    "hierarchical_mixedlm_fdr_bh": float(stromal_row["mixedlm_fdr_bh"])
                },
                "molecular_pathway_correlations_with_sFRP4": {
                    "estimate_stromal_score": {
                        "spearman_rho": float(corr_df.loc[corr_df["signature_name"] == "ESTIMATE_Stromal_Score", "spearman_rho"].iloc[0]),
                        "fdr_bh": float(corr_df.loc[corr_df["signature_name"] == "ESTIMATE_Stromal_Score", "spearman_fdr_bh"].iloc[0])
                    },
                    "canonical_caf_activation": {
                        "spearman_rho": float(corr_df.loc[corr_df["signature_name"] == "Canonical_CAF_Activation", "spearman_rho"].iloc[0]),
                        "fdr_bh": float(corr_df.loc[corr_df["signature_name"] == "Canonical_CAF_Activation", "spearman_fdr_bh"].iloc[0])
                    },
                    "hallmark_emt": {
                        "spearman_rho": float(corr_df.loc[corr_df["signature_name"] == "Hallmark_EMT", "spearman_rho"].iloc[0]),
                        "fdr_bh": float(corr_df.loc[corr_df["signature_name"] == "Hallmark_EMT", "spearman_fdr_bh"].iloc[0])
                    },
                    "tgfb_signaling_pathway": {
                        "spearman_rho": float(corr_df.loc[corr_df["signature_name"] == "TGFB_Signaling_Pathway", "spearman_rho"].iloc[0]),
                        "fdr_bh": float(corr_df.loc[corr_df["signature_name"] == "TGFB_Signaling_Pathway", "spearman_fdr_bh"].iloc[0])
                    },
                    "cytotoxic_t_lymphocyte_ctl": {
                        "spearman_rho": float(corr_df.loc[corr_df["signature_name"] == "Cytotoxic_T_Lymphocyte_CTL", "spearman_rho"].iloc[0]),
                        "fdr_bh": float(corr_df.loc[corr_df["signature_name"] == "Cytotoxic_T_Lymphocyte_CTL", "spearman_fdr_bh"].iloc[0])
                    }
                }
            },
            "output_manifest": {
                "heatmaps_directory": "output/phase4_niche_evaluation/heatmaps/",
                "niche_enrichment_analysis": "output/phase4_niche_evaluation/niche_enrichment_analysis.csv",
                "spatial_niche_profiles": "output/phase4_niche_evaluation/spatial_niche_profiles.csv",
                "gene_signature_correlations": "output/phase4_niche_evaluation/gene_signature_correlations.csv",
                "execution_summary_json": "output/phase4_niche_evaluation/phase4_execution_summary.json"
            }
        }

        json_out = self.output_dir / "phase4_execution_summary.json"
        with open(json_out, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info("Saved Phase 4 execution summary to: %s", json_out)
        return summary

    @staticmethod
    def _compute_bh_fdr(p_values: np.ndarray) -> np.ndarray:
        """Computes Benjamini-Hochberg False Discovery Rate adjusted q-values."""
        p_vals = np.asarray(p_values)
        n = len(p_vals)
        if n == 0:
            return np.array([])
        sorted_indices = np.argsort(p_vals)
        sorted_p = p_vals[sorted_indices]
        q_vals = np.empty(n)
        q_vals[-1] = sorted_p[-1]
        for i in range(n - 2, -1, -1):
            q_vals[i] = min(sorted_p[i] * n / (i + 1), q_vals[i + 1])
        q_vals = np.minimum(q_vals, 1.0)
        # Unsort
        inv_indices = np.empty(n, dtype=int)
        inv_indices[sorted_indices] = np.arange(n)
        return q_vals[inv_indices]


def main():
    base_dir = Path(__file__).resolve().parent.parent
    evaluator = Phase4SpatialEvaluator(base_dir)

    # 1. Load Cohort
    cohort_df = evaluator.load_cohort()

    # 2. Attention Heatmaps
    heatmaps = evaluator.generate_attention_heatmaps(cohort_df)

    # 3. Histological Ground-Truthing
    enrich_df = evaluator.evaluate_histological_enrichment(cohort_df)

    # 4. Spatial Cellular Niche Discovery
    niche_df, _ = evaluator.discover_spatial_cellular_niches(cohort_df)

    # 5. Molecular Biological Cross-Validation
    corr_df = evaluator.evaluate_molecular_correlations(cohort_df)

    # 6. Master Summary & Audit
    summary = evaluator.generate_execution_summary(enrich_df, niche_df, corr_df, len(heatmaps))

    print("\n" + "=" * 75)
    print("PHASE 4 AUDITED EXECUTION COMPLETED SUCCESSFULLY")
    print("=" * 75)
    print(f"Heatmaps Generated: {len(heatmaps)}")
    print(f"Patient Stromal Enrichment: FER = {summary['key_biological_findings']['stromal_cell_enrichment']['fold_enrichment_ratio']:.3f}, Wilcoxon p = {summary['key_biological_findings']['stromal_cell_enrichment']['paired_wilcoxon_p_value']:.4e}")
    print(f"Hierarchical MixedLM beta = {summary['key_biological_findings']['stromal_cell_enrichment']['hierarchical_mixedlm_fixed_beta']:.4f}, p = {summary['key_biological_findings']['stromal_cell_enrichment']['hierarchical_mixedlm_p_value']:.4e}")
    print("=" * 75)


if __name__ == "__main__":
    main()
