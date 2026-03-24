from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd
import requests


LOGGER = logging.getLogger("tnbc_cohort_builder")
TCGA_PATIENT_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build TNBC-only cohort from BRCA using ER/PR/HER2 clinical status."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/tnbc_dataset"))
    parser.add_argument(
        "--study-id",
        type=str,
        default="brca_tcga",
        help="cBioPortal study ID used for receptor statuses.",
    )
    parser.add_argument(
        "--project-id",
        type=str,
        default="TCGA-BRCA",
        help="GDC project used for WSI queries.",
    )
    parser.add_argument(
        "--cbio-base-url",
        type=str,
        default="https://www.cbioportal.org/api",
    )
    parser.add_argument(
        "--gdc-files-endpoint",
        type=str,
        default="https://api.gdc.cancer.gov/files",
    )
    parser.add_argument(
        "--gdc-data-endpoint",
        type=str,
        default="https://api.gdc.cancer.gov/data",
    )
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
        "--download-wsi",
        action="store_true",
        help="If set, download WSI files for TNBC patients from the generated manifest.",
    )
    parser.add_argument("--slides-dir", type=Path, default=Path("output/wsi_tnbc"))
    parser.add_argument(
        "--gdc-token",
        type=str,
        default=None,
        help="Optional token for controlled GDC files.",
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
    m = TCGA_PATIENT_RE.search(str(text).upper())
    return m.group(0) if m else None


def _get_json(url: str, verify_ssl: bool, params: Optional[Dict] = None) -> Dict:
    resp = requests.get(url, params=params, timeout=120, verify=verify_ssl)
    resp.raise_for_status()
    return resp.json()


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
    x = re.sub(r"\s+", " ", x)
    return x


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


def build_receptor_table(args: argparse.Namespace) -> pd.DataFrame:
    attrs = fetch_clinical_attributes(args.cbio_base_url, args.study_id, verify_ssl=not args.insecure)
    available = set(attrs["clinicalAttributeId"].astype(str).tolist()) if not attrs.empty else set()

    er_attr = "ER_STATUS_BY_IHC"
    pr_attr = "PR_STATUS_BY_IHC"
    if er_attr not in available or pr_attr not in available:
        raise ValueError("ER_STATUS_BY_IHC or PR_STATUS_BY_IHC not found in cBioPortal study attributes.")

    her2_attr = None
    for cand in args.her2_attributes:
        if cand in available:
            her2_attr = cand
            break
    if her2_attr is None:
        raise ValueError("No HER2 attribute found from provided --her2-attributes candidates.")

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
    receptor["her2_attribute_used"] = her2_attr

    return receptor


def _sample_columns_by_patient(columns: Sequence[str], patient_set: set[str]) -> List[str]:
    keep: List[str] = []
    for c in columns:
        pid = normalize_patient_id(c)
        if pid is not None and pid in patient_set:
            keep.append(c)
    return keep


def filter_mrna_or_protein_wide(input_csv: Path, output_csv: Path, patient_set: set[str]) -> Dict[str, int]:
    df = pd.read_csv(input_csv)
    sample_cols = _sample_columns_by_patient(df.columns.tolist(), patient_set)
    id_cols = [c for c in df.columns if c not in sample_cols]

    filtered = df[id_cols + sample_cols]
    filtered.to_csv(output_csv, index=False)

    return {
        "rows": int(filtered.shape[0]),
        "sample_columns": int(len(sample_cols)),
    }


def filter_mutations(input_csv: Path, output_csv: Path, patient_set: set[str]) -> Dict[str, int]:
    barcode_col = "Tumor_Sample_Barcode"
    mut = pd.read_csv(input_csv)
    if barcode_col not in mut.columns:
        raise ValueError(f"Expected '{barcode_col}' column in {input_csv}")

    mut["patient_id"] = mut[barcode_col].map(normalize_patient_id)
    filtered = mut[mut["patient_id"].isin(patient_set)].copy()
    filtered.drop(columns=["patient_id"], inplace=True)
    filtered.to_csv(output_csv, index=False)

    return {
        "rows": int(filtered.shape[0]),
        "unique_patients": int(filtered[barcode_col].map(normalize_patient_id).nunique()),
    }


def _rank_wsi_hit(hit: Dict) -> tuple:
    sample_types: List[str] = []
    for c in hit.get("cases", []):
        for s in c.get("samples", []):
            sample_types.append(str(s.get("sample_type", "")).lower())
    name = str(hit.get("file_name", "")).lower()
    has_primary = any("primary tumor" in x for x in sample_types)
    valid_ext = name.endswith((".svs", ".tif", ".tiff", ".ndpi"))
    return (0 if valid_ext else 1, 0 if has_primary else 1, name)


def build_tnbc_wsi_manifest(
    patient_ids: Sequence[str],
    project_id: str,
    gdc_files_endpoint: str,
    verify_ssl: bool,
) -> pd.DataFrame:
    rows: List[Dict] = []
    chunk_size = 100

    for i in range(0, len(patient_ids), chunk_size):
        chunk = list(patient_ids[i : i + chunk_size])
        filters = {
            "op": "and",
            "content": [
                {"op": "in", "content": {"field": "cases.submitter_id", "value": chunk}},
                {"op": "in", "content": {"field": "cases.project.project_id", "value": [project_id]}},
                {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
            ],
        }
        payload = {
            "filters": json.dumps(filters),
            "fields": "file_id,file_name,cases.submitter_id,cases.samples.sample_type,cases.project.project_id",
            "format": "JSON",
            "size": "10000",
        }
        data = _get_json(gdc_files_endpoint, verify_ssl=verify_ssl, params=payload)
        rows.extend(data.get("data", {}).get("hits", []))

    if not rows:
        return pd.DataFrame(columns=["patient_id", "file_id", "file_name", "sample_type", "project_id"])

    best_by_patient: Dict[str, Dict] = {}
    for hit in rows:
        cases = hit.get("cases", [])
        if not cases:
            continue
        pid = normalize_patient_id(cases[0].get("submitter_id", ""))
        if pid is None:
            continue

        current = best_by_patient.get(pid)
        if current is None or _rank_wsi_hit(hit) < _rank_wsi_hit(current):
            best_by_patient[pid] = hit

    manifest_rows = []
    for pid, hit in sorted(best_by_patient.items()):
        sample_type = ""
        project = ""
        for c in hit.get("cases", []):
            project = str(c.get("project", {}).get("project_id", ""))
            for s in c.get("samples", []):
                sample_type = str(s.get("sample_type", ""))
                break
            break

        manifest_rows.append(
            {
                "patient_id": pid,
                "file_id": hit.get("file_id", ""),
                "file_name": hit.get("file_name", ""),
                "sample_type": sample_type,
                "project_id": project,
            }
        )

    return pd.DataFrame(manifest_rows)


def download_gdc_file(file_id: str, file_name: str, gdc_data_endpoint: str, out_dir: Path, token: Optional[str], verify_ssl: bool) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / file_name
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    headers = {}
    if token:
        headers["X-Auth-Token"] = token

    url = f"{gdc_data_endpoint}/{file_id}"
    with requests.get(url, headers=headers, stream=True, timeout=240, verify=verify_ssl) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return out_path


def main() -> None:
    args = parse_args()
    configure_logging()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    receptor_df = build_receptor_table(args)
    receptor_out = args.output_dir / "tnbc_receptor_status.csv"
    receptor_df.to_csv(receptor_out, index=False)

    tnbc_patients = sorted(receptor_df.loc[receptor_df["is_tnbc"], "patient_id"].dropna().unique().tolist())
    tnbc_set = set(tnbc_patients)
    LOGGER.info("TNBC patients identified: %d", len(tnbc_patients))

    (args.output_dir / "tnbc_patients.txt").write_text("\n".join(tnbc_patients) + "\n")

    mrna_in = args.data_dir / "data_mrna_seq_v2_rsem.csv"
    prot_in = args.data_dir / "data_protein_quantification.csv"
    mut_in = args.data_dir / "data_mutations.csv"

    mrna_out = args.output_dir / "data_mrna_seq_v2_rsem_tnbc.csv"
    prot_out = args.output_dir / "data_protein_quantification_tnbc.csv"
    mut_out = args.output_dir / "data_mutations_tnbc.csv"

    mrna_stats = filter_mrna_or_protein_wide(mrna_in, mrna_out, tnbc_set)
    prot_stats = filter_mrna_or_protein_wide(prot_in, prot_out, tnbc_set)
    mut_stats = filter_mutations(mut_in, mut_out, tnbc_set)

    manifest_df = build_tnbc_wsi_manifest(
        patient_ids=tnbc_patients,
        project_id=args.project_id,
        gdc_files_endpoint=args.gdc_files_endpoint,
        verify_ssl=not args.insecure,
    )
    manifest_out = args.output_dir / "tnbc_wsi_manifest.csv"
    manifest_df.to_csv(manifest_out, index=False)

    if args.download_wsi and not manifest_df.empty:
        LOGGER.info("Downloading %d WSI files for TNBC patients", len(manifest_df))
        for _, row in manifest_df.iterrows():
            download_gdc_file(
                file_id=str(row["file_id"]),
                file_name=str(row["file_name"]),
                gdc_data_endpoint=args.gdc_data_endpoint,
                out_dir=args.slides_dir,
                token=args.gdc_token,
                verify_ssl=not args.insecure,
            )

    summary = {
        "tnbc_patients": len(tnbc_patients),
        "mrna": mrna_stats,
        "protein": prot_stats,
        "mutations": mut_stats,
        "wsi_manifest_rows": int(manifest_df.shape[0]),
        "her2_attribute_used": str(receptor_df["her2_attribute_used"].iloc[0]) if not receptor_df.empty else "unknown",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    LOGGER.info("Saved receptor table: %s", receptor_out)
    LOGGER.info("Saved TNBC mRNA matrix: %s", mrna_out)
    LOGGER.info("Saved TNBC protein matrix: %s", prot_out)
    LOGGER.info("Saved TNBC mutation table: %s", mut_out)
    LOGGER.info("Saved TNBC WSI manifest: %s", manifest_out)
    LOGGER.info("Saved summary: %s", args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
