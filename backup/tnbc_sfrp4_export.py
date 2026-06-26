from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests


LOGGER = logging.getLogger("tnbc_sfrp4_export")
TCGA_PATIENT_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build TNBC cohort (ER/PR/HER2 all negative) and export patient-level "
            "SFRP4 expression and protein quantification to CSV."
        )
    )
    parser.add_argument("--mrna-csv", type=Path, default=Path("data/data_mrna_seq_v2_rsem.csv"))
    parser.add_argument("--protein-csv", type=Path, default=Path("data/data_protein_quantification.csv"))
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("output/results/tnbc_er_pr_her2_sfrp4_proteins.csv"),
    )
    parser.add_argument("--study-id", type=str, default="brca_tcga")
    parser.add_argument("--cbio-base-url", type=str, default="https://www.cbioportal.org/api")
    parser.add_argument(
        "--her2-attributes",
        nargs="+",
        default=[
            "HER2_STATUS_BY_IHC",
            "IHC_HER2",
            "HER2_FISH_STATUS",
            "NTE_HER2_STATUS",
            "NTE_HER2_STATUS_IHC_POSITIVE",
        ],
        help="HER2 attribute candidates; first available with data is used.",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS certificate verification for API calls if needed by local environment.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def normalize_patient_id(text: str) -> Optional[str]:
    if text is None:
        return None
    match = TCGA_PATIENT_RE.search(str(text).upper())
    return match.group(0) if match else None


def _get_json(url: str, verify_ssl: bool, params: Optional[Dict] = None):
    response = requests.get(url, params=params, timeout=120, verify=verify_ssl)
    response.raise_for_status()
    return response.json()


def fetch_clinical_attributes(cbio_base_url: str, study_id: str, verify_ssl: bool) -> pd.DataFrame:
    url = f"{cbio_base_url}/studies/{study_id}/clinical-attributes"
    rows = _get_json(url, verify_ssl=verify_ssl, params={"projection": "SUMMARY", "pageSize": 10000000})
    return pd.DataFrame(rows)


def fetch_patient_attribute_values(
    cbio_base_url: str,
    study_id: str,
    attribute_id: str,
    verify_ssl: bool,
) -> pd.DataFrame:
    url = f"{cbio_base_url}/studies/{study_id}/clinical-data"
    page = 0
    page_size = 10000
    all_rows: List[Dict] = []

    while True:
        rows = _get_json(
            url,
            verify_ssl=verify_ssl,
            params={
                "attributeId": attribute_id,
                "clinicalDataType": "PATIENT",
                "projection": "SUMMARY",
                "pageSize": page_size,
                "pageNumber": page,
            },
        )
        if not rows:
            break

        all_rows.extend(rows)
        if len(rows) < page_size:
            break
        page += 1

    if not all_rows:
        return pd.DataFrame(columns=["patient_id", "value", "attribute_id"])

    df = pd.DataFrame(all_rows)
    df["patient_id"] = df["patientId"].map(normalize_patient_id)
    df = df[["patient_id", "value"]].dropna(subset=["patient_id"]).drop_duplicates("patient_id")
    df["attribute_id"] = attribute_id
    return df


def normalize_status(value: str) -> str:
    if value is None:
        return ""
    x = str(value).strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", x)


def is_negative_status(value: str) -> bool:
    x = normalize_status(value)
    negatives = {
        "negative",
        "neg",
        "not amplified",
        "non amplified",
        "0",
        "0+",
        "1+",
    }
    return x in negatives


def pick_her2_attribute(cbio_base_url: str, study_id: str, candidates: List[str], verify_ssl: bool) -> str:
    attrs = fetch_clinical_attributes(cbio_base_url, study_id, verify_ssl=verify_ssl)
    available = set(attrs["clinicalAttributeId"].astype(str).tolist()) if not attrs.empty else set()

    for cand in candidates:
        if cand in available:
            return cand

    raise ValueError("No HER2 attribute found from provided --her2-attributes candidates.")


def build_tnbc_receptor_table(args: argparse.Namespace) -> pd.DataFrame:
    er_attr = "ER_STATUS_BY_IHC"
    pr_attr = "PR_STATUS_BY_IHC"
    her2_attr = pick_her2_attribute(
        cbio_base_url=args.cbio_base_url,
        study_id=args.study_id,
        candidates=args.her2_attributes,
        verify_ssl=not args.insecure,
    )

    LOGGER.info("Using receptor attributes: ER=%s PR=%s HER2=%s", er_attr, pr_attr, her2_attr)

    er = fetch_patient_attribute_values(args.cbio_base_url, args.study_id, er_attr, verify_ssl=not args.insecure)
    pr = fetch_patient_attribute_values(args.cbio_base_url, args.study_id, pr_attr, verify_ssl=not args.insecure)
    her2 = fetch_patient_attribute_values(args.cbio_base_url, args.study_id, her2_attr, verify_ssl=not args.insecure)

    er = er.rename(columns={"value": "er_status"})[["patient_id", "er_status"]]
    pr = pr.rename(columns={"value": "pr_status"})[["patient_id", "pr_status"]]
    her2 = her2.rename(columns={"value": "her2_status"})[["patient_id", "her2_status"]]

    receptor = er.merge(pr, on="patient_id", how="outer").merge(her2, on="patient_id", how="outer")
    receptor["er_negative"] = receptor["er_status"].map(is_negative_status)
    receptor["pr_negative"] = receptor["pr_status"].map(is_negative_status)
    receptor["her2_negative"] = receptor["her2_status"].map(is_negative_status)
    receptor["is_tnbc"] = receptor[["er_negative", "pr_negative", "her2_negative"]].all(axis=1)

    tnbc = receptor[receptor["is_tnbc"]].copy()
    tnbc = tnbc[["patient_id", "er_status", "pr_status", "her2_status"]]
    tnbc = tnbc.dropna(subset=["patient_id"]).drop_duplicates("patient_id")
    return tnbc


def extract_sfrp4_by_patient(mrna_csv: Path, chunksize: int = 2000) -> pd.Series:
    sfrp4_row = None

    for chunk in pd.read_csv(mrna_csv, chunksize=chunksize):
        symbol_col = "Hugo_Symbol" if "Hugo_Symbol" in chunk.columns else chunk.columns[0]
        mask = chunk[symbol_col].astype(str).str.upper() == "SFRP4"
        if mask.any():
            sfrp4_row = chunk.loc[mask].iloc[0]
            break

    if sfrp4_row is None:
        raise ValueError("Could not find SFRP4 row in mRNA expression matrix.")

    raw = sfrp4_row.drop(labels=["Hugo_Symbol", "Entrez_Gene_Id"], errors="ignore")
    raw = pd.to_numeric(raw, errors="coerce").dropna()

    patient_to_vals: Dict[str, List[float]] = {}
    for sample_id, value in raw.items():
        patient_id = normalize_patient_id(sample_id)
        if patient_id is None:
            continue
        patient_to_vals.setdefault(patient_id, []).append(float(value))

    patient_expr = {pid: float(pd.Series(vals).median()) for pid, vals in patient_to_vals.items()}
    return pd.Series(patient_expr, name="sfrp4_expression")


def extract_proteins_by_patient(protein_csv: Path, patient_ids: set) -> pd.DataFrame:
    """Extract all protein quantifications for specified TNBC patients."""
    LOGGER.info("Loading protein quantification data from %s", protein_csv)
    prot_df = pd.read_csv(protein_csv, index_col=0)
    
    # Get sample columns that belong to any of the TNBC patients
    sample_cols = []
    for col in prot_df.columns:
        pid = normalize_patient_id(col)
        if pid in patient_ids:
            sample_cols.append(col)
    
    LOGGER.info("Found %d sample columns for %d TNBC patients", len(sample_cols), len(patient_ids))
    
    if not sample_cols:
        LOGGER.warning("No protein samples found for TNBC patients")
        return pd.DataFrame()
    
    # Extract subset and convert to numeric
    subset = prot_df[sample_cols].copy()
    
    # For each protein, aggregate by patient (median across samples)
    patient_protein_data: Dict[str, Dict[str, float]] = {pid: {} for pid in patient_ids}
    
    for protein_name in subset.index:
        row = subset.loc[protein_name]
        for sample_col in sample_cols:
            pid = normalize_patient_id(sample_col)
            if pid is None or pid not in patient_ids:
                continue
            val = pd.to_numeric(row[sample_col], errors="coerce")
            if pd.notna(val):
                if protein_name not in patient_protein_data[pid]:
                    patient_protein_data[pid][protein_name] = []
                patient_protein_data[pid][protein_name].append(float(val))
    
    # Aggregate (median) for each patient-protein pair
    result_rows = []
    for pid in sorted(patient_ids):
        row_data = {"patient_id": pid}
        for protein_name in subset.index:
            if protein_name in patient_protein_data[pid] and patient_protein_data[pid][protein_name]:
                row_data[protein_name] = float(pd.Series(patient_protein_data[pid][protein_name]).median())
        if len(row_data) > 1:  # More than just patient_id
            result_rows.append(row_data)
    
    result_df = pd.DataFrame(result_rows)
    LOGGER.info("Extracted protein data for %d patients", len(result_df))
    return result_df


def main() -> None:
    args = parse_args()
    configure_logging()

    tnbc = build_tnbc_receptor_table(args)
    LOGGER.info("TNBC patients identified: %d", len(tnbc))

    sfrp4 = extract_sfrp4_by_patient(args.mrna_csv)
    LOGGER.info("Patients with SFRP4 expression: %d", len(sfrp4))

    # Extract proteins for all TNBC patients
    tnbc_patient_set = set(tnbc["patient_id"].dropna().unique())
    proteins = extract_proteins_by_patient(args.protein_csv, tnbc_patient_set)

    # Merge all data
    out_df = tnbc.copy()
    
    # Merge SFRP4
    out_df = out_df.merge(
        sfrp4.to_frame().reset_index().rename(columns={"index": "patient_id"}),
        on="patient_id",
        how="left",
    )
    
    # Merge proteins
    if not proteins.empty:
        out_df = out_df.merge(proteins, on="patient_id", how="left")
    
    out_df = out_df.sort_values("patient_id").reset_index(drop=True)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)

    LOGGER.info("Saved TNBC ER/PR/HER2 + SFRP4 + protein table: %s", args.output_csv)
    LOGGER.info("Rows written: %d", len(out_df))
    LOGGER.info("Columns: %d", len(out_df.columns))


if __name__ == "__main__":
    main()
