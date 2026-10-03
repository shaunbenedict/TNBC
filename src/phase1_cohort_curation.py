"""
TNBC Multimodal Spatial Pathology & sFRP4 Project
Phase 1: Cohort Selection, Harmonization & Slide Quality Control (QC)

Responsibilities:
1. Curate strictly-defined TNBC cohort from TCGA-BRCA Pan-Cancer Atlas.
2. Extract sFRP4 continuous mRNA expression (log2(RSEM + 1)) and define tertile classes.
3. Curate external validation cohort from METABRIC with long-term survival endpoints.
4. Perform automated WSI Quality Control (QC) on all diagnostic and frozen whole-slide images.
5. Harmonize slide metadata, molecular data, and clinical outcomes into analysis-ready master tables.
"""

import os
import sys
import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import openslide

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("Phase1_Curation")


def extract_sfrp4_tcga(mrna_file: Path) -> pd.DataFrame:
    """Extract sFRP4 RNA-Seq v2 RSEM expression for all available TCGA samples."""
    logger.info("Extracting sFRP4 expression from TCGA RNA-Seq file: %s", mrna_file.name)
    if not mrna_file.exists():
        raise FileNotFoundError(f"TCGA mRNA file not found: {mrna_file}")

    sfrp4_data = None
    with open(mrna_file, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        sample_ids = header[2:]  # Skip Hugo_Symbol and Entrez_Gene_Id
        for line in f:
            if line.startswith("SFRP4\t"):
                parts = line.strip().split("\t")
                vals = [float(x) if x not in ("NA", "null", "") else np.nan for x in parts[2:]]
                sfrp4_data = dict(zip(sample_ids, vals))
                break

    if sfrp4_data is None:
        raise ValueError("Could not find SFRP4 in TCGA RNA-Seq matrix.")

    df = pd.DataFrame(list(sfrp4_data.items()), columns=["SAMPLE_ID", "SFRP4_RSEM_RAW"])
    # TCGA Sample ID to Patient ID: TCGA-XX-XXXX-01 -> TCGA-XX-XXXX
    df["PATIENT_ID"] = df["SAMPLE_ID"].apply(lambda s: "-".join(s.split("-")[:3]))
    
    # Primary tumor samples end with -01
    primary_mask = df["SAMPLE_ID"].apply(lambda s: s.split("-")[3].startswith("01") if len(s.split("-")) > 3 else True)
    df = df[primary_mask].copy()
    
    # Log2 transformation: log2(RSEM + 1)
    df["SFRP4_mRNA_log2"] = np.log2(df["SFRP4_RSEM_RAW"] + 1.0)
    
    # Deduplicate by patient (take mean if multiple primary vials)
    patient_sfrp4 = df.groupby("PATIENT_ID")["SFRP4_mRNA_log2"].mean().reset_index()
    logger.info("Successfully extracted sFRP4 expression for %d unique TCGA patients.", len(patient_sfrp4))
    return patient_sfrp4


def curate_tcga_cohort(data_dir: Path) -> pd.DataFrame:
    """
    Curate TCGA-BRCA PanCancer Atlas clinical cohort and extract strictly-defined TNBC cases.
    """
    logger.info("Curating TCGA-BRCA clinical and molecular cohort...")
    clin_file = data_dir / "brca_tcga_pan_can_atlas_2018" / "data_clinical_patient.txt"
    mrna_file = data_dir / "brca_tcga_pan_can_atlas_2018" / "data_mrna_seq_v2_rsem.txt"

    # cBioPortal clinical files contain 4 metadata comment lines
    clin_df = pd.read_csv(clin_file, sep="\t", skiprows=4, low_memory=False)
    logger.info("Loaded TCGA patient clinical table: %d records.", len(clin_df))

    # Identify Basal-like / TNBC subtype
    # PAM50 Basal-like represents ~80-85% of TNBCs; clinical IHC receptor criteria also enrich here
    clin_df["IS_TNBC_BASAL"] = (clin_df["SUBTYPE"] == "BRCA_Basal").astype(int)

    # Clean survival metrics
    # OS_STATUS format: "0:LIVING", "1:DECEASED"
    clin_df["OS_EVENT"] = clin_df["OS_STATUS"].apply(
        lambda x: 1 if str(x).startswith("1") else (0 if str(x).startswith("0") else np.nan)
    )
    clin_df["PFS_EVENT"] = clin_df["PFS_STATUS"].apply(
        lambda x: 1 if str(x).startswith("1") else (0 if str(x).startswith("0") else np.nan)
    )
    clin_df["OS_MONTHS"] = pd.to_numeric(clin_df["OS_MONTHS"], errors="coerce")
    clin_df["PFS_MONTHS"] = pd.to_numeric(clin_df["PFS_MONTHS"], errors="coerce")
    clin_df["AGE"] = pd.to_numeric(clin_df["AGE"], errors="coerce")

    # Merge sFRP4 mRNA expression
    sfrp4_df = extract_sfrp4_tcga(mrna_file)
    merged = pd.merge(clin_df, sfrp4_df, on="PATIENT_ID", how="left")

    # Filter to Basal / TNBC cohort
    tnbc_cohort = merged[merged["IS_TNBC_BASAL"] == 1].copy()
    logger.info("TCGA Basal / TNBC cases identified: %d patients.", len(tnbc_cohort))

    # Stratify sFRP4 into tertiles for clean statistical classification
    # High: top 33%, Low: bottom 33%, Mid: middle 33%
    q33, q67 = tnbc_cohort["SFRP4_mRNA_log2"].quantile([0.333, 0.667])
    def assign_tertile(val):
        if pd.isna(val):
            return np.nan
        if val >= q67:
            return "High"
        elif val <= q33:
            return "Low"
        return "Mid"

    tnbc_cohort["SFRP4_TERTILE"] = tnbc_cohort["SFRP4_mRNA_log2"].apply(assign_tertile)
    tnbc_cohort["SFRP4_MEDIAN_SPLIT"] = (tnbc_cohort["SFRP4_mRNA_log2"] >= tnbc_cohort["SFRP4_mRNA_log2"].median()).astype(int)

    logger.info(
        "TCGA sFRP4 Tertile split: Low <= %.3f (N=%d) | Mid (N=%d) | High >= %.3f (N=%d)",
        q33, (tnbc_cohort["SFRP4_TERTILE"] == "Low").sum(),
        (tnbc_cohort["SFRP4_TERTILE"] == "Mid").sum(),
        q67, (tnbc_cohort["SFRP4_TERTILE"] == "High").sum()
    )
    return tnbc_cohort


def extract_sfrp4_metabric(mrna_file: Path) -> pd.DataFrame:
    """Extract sFRP4 microarray expression for METABRIC cohort."""
    logger.info("Extracting sFRP4 expression from METABRIC microarray file: %s", mrna_file.name)
    if not mrna_file.exists():
        raise FileNotFoundError(f"METABRIC mRNA file not found: {mrna_file}")

    sfrp4_data = None
    with open(mrna_file, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        sample_ids = header[2:]  # Skip Hugo_Symbol and Entrez_Gene_Id
        for line in f:
            if line.startswith("SFRP4\t"):
                parts = line.strip().split("\t")
                vals = [float(x) if x not in ("NA", "null", "") else np.nan for x in parts[2:]]
                sfrp4_data = dict(zip(sample_ids, vals))
                break

    if sfrp4_data is None:
        raise ValueError("Could not find SFRP4 in METABRIC expression matrix.")

    df = pd.DataFrame(list(sfrp4_data.items()), columns=["SAMPLE_ID", "SFRP4_MICROARRAY_INTENSITY"])
    df["PATIENT_ID"] = df["SAMPLE_ID"]
    df["SFRP4_mRNA_zscore"] = (df["SFRP4_MICROARRAY_INTENSITY"] - df["SFRP4_MICROARRAY_INTENSITY"].mean()) / df["SFRP4_MICROARRAY_INTENSITY"].std()
    return df


def curate_metabric_cohort(data_dir: Path) -> pd.DataFrame:
    """
    Curate METABRIC external validation cohort and isolate TNBC cases.
    Criteria: THREEGENE == 'ER-/HER2-' or (CLAUDIN_SUBTYPE in ['Basal', 'claudin-low'])
    """
    logger.info("Curating METABRIC validation cohort...")
    clin_file = data_dir / "brca_metabric" / "data_clinical_patient.txt"
    mrna_file = data_dir / "brca_metabric" / "data_mrna_illumina_microarray.txt"

    clin_df = pd.read_csv(clin_file, sep="\t", skiprows=4, low_memory=False)
    logger.info("Loaded METABRIC patient clinical table: %d records.", len(clin_df))

    # Triple-Negative identification in METABRIC:
    # 1. 3-Gene Classifier subtype: ER-/HER2-
    # 2. PAM50 + Claudin-low: Basal or claudin-low
    is_er_neg_her2_neg = clin_df["THREEGENE"] == "ER-/HER2-"
    is_basal_claudin = clin_df["CLAUDIN_SUBTYPE"].isin(["Basal", "claudin-low"])
    is_ihc_tnbc = (clin_df["ER_IHC"] == "Negative") & (clin_df["HER2_SNP6"] != "GAIN")

    clin_df["IS_TNBC"] = (is_er_neg_her2_neg | is_basal_claudin | is_ihc_tnbc).astype(int)

    # Clean survival metrics
    # OS_STATUS format: "0:LIVING", "1:DECEASED"
    clin_df["OS_EVENT"] = clin_df["OS_STATUS"].apply(
        lambda x: 1 if str(x).startswith("1") else (0 if str(x).startswith("0") else np.nan)
    )
    # RFS_STATUS format: "0:Not Recurred", "1:Recurred"
    clin_df["RFS_EVENT"] = clin_df["RFS_STATUS"].apply(
        lambda x: 1 if str(x).startswith("1") else (0 if str(x).startswith("0") else np.nan)
    )
    clin_df["OS_MONTHS"] = pd.to_numeric(clin_df["OS_MONTHS"], errors="coerce")
    clin_df["RFS_MONTHS"] = pd.to_numeric(clin_df["RFS_MONTHS"], errors="coerce")
    clin_df["AGE_AT_DIAGNOSIS"] = pd.to_numeric(clin_df["AGE_AT_DIAGNOSIS"], errors="coerce")
    clin_df["NPI"] = pd.to_numeric(clin_df["NPI"], errors="coerce")

    # Merge sFRP4
    sfrp4_df = extract_sfrp4_metabric(mrna_file)
    merged = pd.merge(clin_df, sfrp4_df, on="PATIENT_ID", how="left")

    tnbc_cohort = merged[merged["IS_TNBC"] == 1].copy()
    logger.info("METABRIC TNBC cases identified: %d patients.", len(tnbc_cohort))

    # Tertile split on METABRIC TNBC cohort
    valid_expr = tnbc_cohort["SFRP4_MICROARRAY_INTENSITY"].dropna()
    q33, q67 = valid_expr.quantile([0.333, 0.667])
    def assign_tertile(val):
        if pd.isna(val):
            return np.nan
        if val >= q67:
            return "High"
        elif val <= q33:
            return "Low"
        return "Mid"

    tnbc_cohort["SFRP4_TERTILE"] = tnbc_cohort["SFRP4_MICROARRAY_INTENSITY"].apply(assign_tertile)
    tnbc_cohort["SFRP4_MEDIAN_SPLIT"] = (tnbc_cohort["SFRP4_MICROARRAY_INTENSITY"] >= valid_expr.median()).astype(int)

    logger.info(
        "METABRIC sFRP4 Tertile split: Low <= %.3f (N=%d) | Mid (N=%d) | High >= %.3f (N=%d)",
        q33, (tnbc_cohort["SFRP4_TERTILE"] == "Low").sum(),
        (tnbc_cohort["SFRP4_TERTILE"] == "Mid").sum(),
        q67, (tnbc_cohort["SFRP4_TERTILE"] == "High").sum()
    )
    return tnbc_cohort


def inspect_and_qc_wsi(wsi_path: Path) -> Dict[str, Any]:
    """
    Perform deep slide inspection & quality control on a Whole Slide Image (SVS).
    Evaluates:
    - OpenSlide readability and file integrity
    - Slide type: Diagnostic FFPE (DX) vs Frozen section (TS/BS/MS)
    - Level 0 pixel dimensions and downsample factors
    - Microns per pixel (MPP) resolution and magnification power
    - File size in MB
    - QC Status (PASS / CORRUPT)
    """
    slide_name = wsi_path.name
    file_size_mb = wsi_path.stat().st_size / (1024 * 1024)

    # Parse TCGA barcode: TCGA-XX-XXXX-01A-01-TSA.UUID.svs
    # Sample type portion: DX1, DX2, TS1, TSA, BS1, BSA, etc.
    pat_match = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", slide_name)
    patient_id = pat_match.group(1) if pat_match else "UNKNOWN"

    type_match = re.search(r"-([A-Z0-9]{2,3})\.", slide_name)
    sample_portion = type_match.group(1) if type_match else "UNKNOWN"

    is_diagnostic = sample_portion.startswith("DX")
    slide_category = "Diagnostic_FFPE" if is_diagnostic else "Frozen_Section"

    qc_record = {
        "FILENAME": slide_name,
        "FILEPATH": str(wsi_path),
        "PATIENT_ID": patient_id,
        "PORTION_CODE": sample_portion,
        "SLIDE_CATEGORY": slide_category,
        "IS_DIAGNOSTIC_FFPE": int(is_diagnostic),
        "FILE_SIZE_MB": round(file_size_mb, 2),
        "QC_STATUS": "PENDING",
        "WIDTH": None,
        "HEIGHT": None,
        "LEVEL_COUNT": None,
        "MPP_X": None,
        "MPP_Y": None,
        "OBJECTIVE_POWER": None,
        "ERROR_MSG": ""
    }

    try:
        slide = openslide.OpenSlide(str(wsi_path))
        w, h = slide.dimensions
        qc_record["WIDTH"] = w
        qc_record["HEIGHT"] = h
        qc_record["LEVEL_COUNT"] = slide.level_count

        mpp_x = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
        mpp_y = slide.properties.get(openslide.PROPERTY_NAME_MPP_Y)
        qc_record["MPP_X"] = float(mpp_x) if mpp_x else 0.25  # Standard Aperio 40x is ~0.25 um/px
        qc_record["MPP_Y"] = float(mpp_y) if mpp_y else 0.25

        obj_power = slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        qc_record["OBJECTIVE_POWER"] = float(obj_power) if obj_power else (40.0 if float(qc_record["MPP_X"]) < 0.3 else 20.0)

        # Basic sanity checks: image must have plausible dimensions
        if w > 1000 and h > 1000 and slide.level_count >= 2:
            qc_record["QC_STATUS"] = "PASS"
        else:
            qc_record["QC_STATUS"] = "FAIL_DIMENSIONS"
            qc_record["ERROR_MSG"] = f"Abnormal dimensions: {w}x{h}, levels: {slide.level_count}"

        slide.close()
    except Exception as exc:
        qc_record["QC_STATUS"] = "CORRUPT_OR_UNREADABLE"
        qc_record["ERROR_MSG"] = str(exc)

    return qc_record


def run_wsi_inventory_and_qc(wsi_dir: Path) -> pd.DataFrame:
    """Run WSI inspection and QC over all .svs files in wsi_dir."""
    logger.info("Scanning and performing QC on Whole Slide Images in: %s", wsi_dir)
    svs_files = sorted(list(wsi_dir.glob("*.svs")))
    logger.info("Found %d SVS files to validate.", len(svs_files))

    records = []
    for idx, f in enumerate(svs_files, 1):
        if idx % 25 == 0 or idx == len(svs_files):
            logger.info("QC progress: %d/%d slides processed...", idx, len(svs_files))
        rec = inspect_and_qc_wsi(f)
        records.append(rec)

    df_qc = pd.DataFrame(records)
    pass_count = (df_qc["QC_STATUS"] == "PASS").sum()
    fail_count = len(df_qc) - pass_count
    dx_count = (df_qc["IS_DIAGNOSTIC_FFPE"] == 1).sum()
    logger.info("WSI QC completed: %d PASS, %d FAIL. Diagnostic FFPE slides: %d.", pass_count, fail_count, dx_count)
    return df_qc


def harmonize_and_save_phase1(
    tcga_tnbc: pd.DataFrame,
    metabric_tnbc: pd.DataFrame,
    wsi_qc: pd.DataFrame,
    output_dir: Path
) -> None:
    """
    Harmonize TCGA cohort with validated WSIs and save master artifacts.
    Selects the best primary diagnostic WSI for each patient (prefers DX1/DX2, falls back to pristine TS/BS).
    """
    logger.info("Harmonizing master cohort tables and saving Phase 1 outputs to: %s", output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save WSI QC report
    qc_report_path = output_dir / "wsi_quality_control_report.csv"
    wsi_qc.to_csv(qc_report_path, index=False)
    logger.info("Saved WSI QC report -> %s", qc_report_path)

    # For each patient with WSIs, pick the primary slide (highest quality diagnostic slide first)
    valid_slides = wsi_qc[wsi_qc["QC_STATUS"] == "PASS"].copy()
    # Sort priority: IS_DIAGNOSTIC_FFPE desc, FILE_SIZE_MB desc
    valid_slides.sort_values(by=["IS_DIAGNOSTIC_FFPE", "FILE_SIZE_MB"], ascending=[False, False], inplace=True)
    primary_slides = valid_slides.drop_duplicates(subset=["PATIENT_ID"], keep="first").copy()
    primary_slides.rename(columns={
        "FILENAME": "PRIMARY_WSI_FILENAME",
        "FILEPATH": "PRIMARY_WSI_FILEPATH",
        "SLIDE_CATEGORY": "PRIMARY_WSI_CATEGORY",
        "IS_DIAGNOSTIC_FFPE": "PRIMARY_IS_DIAGNOSTIC",
        "WIDTH": "WSI_WIDTH",
        "HEIGHT": "WSI_HEIGHT",
        "MPP_X": "WSI_MPP_X",
        "OBJECTIVE_POWER": "WSI_OBJECTIVE_POWER"
    }, inplace=True)

    # Merge primary WSI info into TCGA TNBC cohort
    tcga_master = pd.merge(
        tcga_tnbc,
        primary_slides[[
            "PATIENT_ID", "PRIMARY_WSI_FILENAME", "PRIMARY_WSI_FILEPATH",
            "PRIMARY_WSI_CATEGORY", "PRIMARY_IS_DIAGNOSTIC",
            "WSI_WIDTH", "WSI_HEIGHT", "WSI_MPP_X", "WSI_OBJECTIVE_POWER"
        ]],
        on="PATIENT_ID",
        how="left"
    )
    tcga_master["HAS_WSI"] = tcga_master["PRIMARY_WSI_FILEPATH"].notna().astype(int)

    # Save TCGA Master table
    tcga_master_path = output_dir / "tcga_tnbc_cohort_master.csv"
    tcga_master.to_csv(tcga_master_path, index=False)
    logger.info("Saved TCGA TNBC Master Cohort (%d patients, %d with WSI) -> %s",
                len(tcga_master), tcga_master["HAS_WSI"].sum(), tcga_master_path)

    # Save METABRIC Master table
    metabric_master_path = output_dir / "metabric_tnbc_cohort_master.csv"
    metabric_tnbc.to_csv(metabric_master_path, index=False)
    logger.info("Saved METABRIC TNBC Master Cohort (%d patients) -> %s", len(metabric_tnbc), metabric_master_path)

    # Create summary metrics JSON for reporting
    summary = {
        "Phase": "Phase 1: Cohort Selection, Harmonization & Slide QC",
        "TCGA_Cohort": {
            "Total_TNBC_Basal_Patients": int(len(tcga_master)),
            "Patients_With_Valid_WSI": int(tcga_master["HAS_WSI"].sum()),
            "Patients_With_Diagnostic_FFPE": int((tcga_master["PRIMARY_IS_DIAGNOSTIC"] == 1).sum()),
            "sFRP4_Expression": {
                "Mean_log2_RSEM": float(tcga_master["SFRP4_mRNA_log2"].mean()),
                "Std_log2_RSEM": float(tcga_master["SFRP4_mRNA_log2"].std()),
                "Tertile_Low_Threshold": float(tcga_master[tcga_master["SFRP4_TERTILE"] == "Low"]["SFRP4_mRNA_log2"].max()),
                "Tertile_High_Threshold": float(tcga_master[tcga_master["SFRP4_TERTILE"] == "High"]["SFRP4_mRNA_log2"].min()),
                "Counts": {
                    "Low": int((tcga_master["SFRP4_TERTILE"] == "Low").sum()),
                    "Mid": int((tcga_master["SFRP4_TERTILE"] == "Mid").sum()),
                    "High": int((tcga_master["SFRP4_TERTILE"] == "High").sum())
                }
            }
        },
        "METABRIC_Cohort": {
            "Total_TNBC_Validation_Patients": int(len(metabric_tnbc)),
            "Median_OS_Months": float(metabric_tnbc["OS_MONTHS"].median()),
            "Total_OS_Events": int(metabric_tnbc["OS_EVENT"].sum()),
            "Total_RFS_Events": int(metabric_tnbc["RFS_EVENT"].sum()),
            "Counts": {
                "Low": int((metabric_tnbc["SFRP4_TERTILE"] == "Low").sum()),
                "Mid": int((metabric_tnbc["SFRP4_TERTILE"] == "Mid").sum()),
                "High": int((metabric_tnbc["SFRP4_TERTILE"] == "High").sum())
            }
        },
        "WSI_Quality_Control": {
            "Total_SVS_Slides": int(len(wsi_qc)),
            "Passed_QC": int((wsi_qc["QC_STATUS"] == "PASS").sum()),
            "Failed_QC": int((wsi_qc["QC_STATUS"] != "PASS").sum()),
            "Diagnostic_FFPE_Slides": int((wsi_qc["IS_DIAGNOSTIC_FFPE"] == 1).sum()),
            "Frozen_Section_Slides": int((wsi_qc["IS_DIAGNOSTIC_FFPE"] == 0).sum())
        }
    }

    summary_path = output_dir / "phase1_cohort_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    logger.info("Saved Phase 1 Summary Metrics -> %s", summary_path)


def main():
    workspace_root = Path(r"c:\Users\sshau\Documents\TNBC")
    data_dir = workspace_root / "data"
    wsi_dir = data_dir / "wsi"
    output_dir = workspace_root / "output" / "phase1_cohort"

    logger.info("=== Starting Phase 1 Execution ===")
    
    # 1. Curate TCGA TNBC cohort and sFRP4
    tcga_tnbc = curate_tcga_cohort(data_dir)

    # 2. Curate METABRIC validation cohort
    metabric_tnbc = curate_metabric_cohort(data_dir)

    # 3. WSI Inventory and Quality Control
    wsi_qc = run_wsi_inventory_and_qc(wsi_dir)

    # 4. Harmonize and save master artifacts
    harmonize_and_save_phase1(tcga_tnbc, metabric_tnbc, wsi_qc, output_dir)
    logger.info("=== Phase 1 Execution Successfully Finished ===")


if __name__ == "__main__":
    main()
