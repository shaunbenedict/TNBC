"""
TNBC Multimodal Spatial Pathology & sFRP4 Project
Phase 1 WSI Downloader: Queries GDC for missing TNBC patient slides,
creates GDC manifest, executes gdc-client, and updates cohort metadata.
"""

import os
import sys
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("Phase1_WSI_Downloader")


def query_gdc_for_missing_slides(patient_ids: List[str]) -> List[Dict[str, Any]]:
    """
    Query GDC API for Whole Slide Images (data_type == 'Slide Image')
    associated with the given patient IDs.
    Returns list of hits containing file_id, file_name, file_size, md5, and submitter_id.
    """
    logger.info("Querying GDC API for %d missing patients...", len(patient_ids))
    files_endpt = "https://api.gdc.cancer.gov/files"
    
    # Query in chunks of 50 patients to respect URL/request size limits
    chunk_size = 50
    all_hits = []
    
    for i in range(0, len(patient_ids), chunk_size):
        chunk = patient_ids[i:i + chunk_size]
        filters = {
            "op": "and",
            "content": [
                {
                    "op": "in",
                    "content": {
                        "field": "cases.submitter_id",
                        "value": chunk
                    }
                },
                {
                    "op": "in",
                    "content": {
                        "field": "files.data_type",
                        "value": ["Slide Image"]
                    }
                }
            ]
        }
        params = {
            "filters": json.dumps(filters),
            "fields": "file_id,file_name,file_size,md5sum,cases.submitter_id",
            "format": "JSON",
            "size": "500"
        }
        
        try:
            resp = requests.get(files_endpt, params=params, timeout=25)
            if resp.status_code == 200:
                hits = resp.json()["data"]["hits"]
                all_hits.extend(hits)
            else:
                logger.warning("GDC query chunk %d failed with status %d: %s", i, resp.status_code, resp.text)
        except Exception as e:
            logger.error("Error connecting to GDC for chunk %d: %s", i, e)

    logger.info("Retrieved total of %d slide image records from GDC.", len(all_hits))
    return all_hits


def select_best_slide_per_patient(hits: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    For each patient, pick the highest quality slide:
    Priority:
    1. Primary diagnostic FFPE slide (-DX1)
    2. Other diagnostic FFPE slide (-DX2, etc.)
    3. Frozen section top slide (-TSA, -TS1)
    4. Other tissue sections (-BS, -MS)
    """
    selected = {}
    for h in hits:
        cases = h.get("cases", [])
        if not cases:
            continue
        pid = cases[0]["submitter_id"]
        fname = h["file_name"]
        
        score = 0
        if "-DX1" in fname:
            score = 40
        elif "-DX" in fname:
            score = 30
        elif "-TSA" in fname or "-TS1" in fname:
            score = 20
        elif "-TS" in fname:
            score = 15
        elif "-BS" in fname:
            score = 10
        else:
            score = 5

        # If already selected, only replace if higher score, or equal score with larger file size
        if pid not in selected:
            selected[pid] = {
                "file_id": h["file_id"],
                "file_name": fname,
                "file_size": h["file_size"],
                "md5": h.get("md5sum", ""),
                "score": score,
                "patient_id": pid
            }
        else:
            prev = selected[pid]
            if score > prev["score"] or (score == prev["score"] and h["file_size"] > prev["file_size"]):
                selected[pid] = {
                    "file_id": h["file_id"],
                    "file_name": fname,
                    "file_size": h["file_size"],
                    "md5": h.get("md5sum", ""),
                    "score": score,
                    "patient_id": pid
                }

    logger.info("Selected optimal slides for %d unique patients.", len(selected))
    return selected


def create_gdc_manifest(selected_slides: Dict[str, Dict[str, Any]], manifest_path: Path) -> None:
    """Write standard GDC manifest format: id, filename, md5, size, state."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("id\tfilename\tmd5\tsize\tstate\n")
        for s in selected_slides.values():
            f.write(f"{s['file_id']}\t{s['file_name']}\t{s['md5']}\t{s['file_size']}\tvalidated\n")
    logger.info("Saved GDC download manifest with %d files -> %s", len(selected_slides), manifest_path)


def download_with_gdc_client(
    gdc_client_exe: Path,
    manifest_path: Path,
    download_dir: Path,
    n_processes: int = 8
) -> bool:
    """Execute gdc-client download using the manifest."""
    download_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(gdc_client_exe),
        "download",
        "-m", str(manifest_path),
        "-d", str(download_dir),
        "-n", str(n_processes),
        "--no-annotations",
        "--no-related-files",
        "--retry-amount", "3"
    ]
    logger.info("Executing gdc-client command: %s", " ".join(cmd))
    proc = subprocess.run(cmd)
    return proc.returncode == 0


def flatten_downloaded_slides(download_dir: Path, target_wsi_dir: Path) -> int:
    """Move all downloaded .svs files from download_dir/<UUID>/<file.svs> into target_wsi_dir/<file.svs>."""
    moved_count = 0
    target_wsi_dir.mkdir(parents=True, exist_ok=True)
    if not download_dir.exists():
        return 0
    for svs_file in download_dir.glob("**/*.svs"):
        dest = target_wsi_dir / svs_file.name
        if not dest.exists():
            shutil.move(str(svs_file), str(dest))
            moved_count += 1
            logger.info("Moved slide: %s -> %s", svs_file.name, target_wsi_dir)
        else:
            logger.info("Slide already exists in target: %s", svs_file.name)
            moved_count += 1
    return moved_count


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Phase 1: GDC WSI Downloader for Missing TNBC Patients")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of slides to download (0 = all missing)")
    parser.add_argument("--manifest-only", action="store_true", help="Only generate the GDC manifest without downloading")
    parser.add_argument("--n-processes", type=int, default=8, help="Number of concurrent gdc-client processes")
    args = parser.parse_args()

    workspace_root = Path(r"c:\Users\sshau\Documents\TNBC")
    data_dir = workspace_root / "data"
    wsi_dir = data_dir / "wsi"
    temp_download_dir = data_dir / "wsi_incoming"
    gdc_client_exe = workspace_root / "tools" / "gdc-client.exe"
    output_dir = workspace_root / "output" / "phase1_cohort"

    master_csv = output_dir / "tcga_tnbc_cohort_master.csv"
    if not master_csv.exists():
        logger.error("Master cohort CSV not found. Please run src/phase1_cohort_curation.py first.")
        sys.exit(1)

    df_master = pd.read_csv(master_csv)
    missing_pts = df_master[df_master["HAS_WSI"] == 0]["PATIENT_ID"].tolist()
    logger.info("Total TCGA TNBC patients without WSI: %d", len(missing_pts))

    if not missing_pts:
        logger.info("All TCGA TNBC patients already have verified WSIs! No download needed.")
        return

    # Query GDC
    hits = query_gdc_for_missing_slides(missing_pts)
    selected = select_best_slide_per_patient(hits)

    if args.limit > 0:
        logger.info("Limiting download selection to first %d slides.", args.limit)
        selected = dict(list(selected.items())[:args.limit])

    manifest_path = output_dir / "gdc_manifest_missing_tnbc.txt"
    create_gdc_manifest(selected, manifest_path)

    total_gb = sum(s["file_size"] for s in selected.values()) / (1024 ** 3)
    logger.info("Total download payload: %d slides (%.2f GB)", len(selected), total_gb)

    if args.manifest_only:
        logger.info("Manifest-only mode specified. Manifest saved to: %s", manifest_path)
        return

    # Execute gdc-client
    success = download_with_gdc_client(gdc_client_exe, manifest_path, temp_download_dir, n_processes=args.n_processes)
    
    # Flatten slides into data/wsi
    flattened = flatten_downloaded_slides(temp_download_dir, wsi_dir)
    logger.info("Flattened %d slides into %s", flattened, wsi_dir)

    # Clean up empty temp download folders
    if temp_download_dir.exists():
        shutil.rmtree(temp_download_dir, ignore_errors=True)

    # Re-run Phase 1 QC and Curation to update master tables
    logger.info("Re-running Phase 1 cohort curation to integrate newly downloaded WSIs...")
    from phase1_cohort_curation import main as run_phase1_curation
    run_phase1_curation()
    logger.info("Phase 1 update complete.")


if __name__ == "__main__":
    main()

