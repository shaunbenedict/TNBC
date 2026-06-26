import logging
import re
import json
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence
import pandas as pd
import requests
from .base import BaseDatasetLoader

LOGGER = logging.getLogger("tcga_loader")
TCGA_PATIENT_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")

class TCGADatasetLoader(BaseDatasetLoader):
    """
    Dataset loader for TCGA-BRCA.
    Reads clinical, genomic, proteomic, and WSI metadata, standardizing them.
    Supports API fetching with local caching.
    """
    def __init__(
        self,
        data_dir: Path,
        study_id: str = "brca_tcga",
        project_id: str = "TCGA-BRCA",
        cbio_base_url: str = "https://www.cbioportal.org/api",
        gdc_files_endpoint: str = "https://api.gdc.cancer.gov/files",
        insecure: bool = False
    ):
        super().__init__(data_dir)
        self.study_id = study_id
        self.project_id = project_id
        self.cbio_base_url = cbio_base_url
        self.gdc_files_endpoint = gdc_files_endpoint
        self.verify_ssl = not insecure

        # Cache file paths
        self.cache_dir = self.data_dir / "cache"
        self.receptor_cache = self.cache_dir / f"{self.study_id}_receptors.csv"
        self.wsi_cache = self.cache_dir / f"{self.project_id}_wsi_metadata.csv"

    def _normalize_patient_id(self, text: str) -> Optional[str]:
        if text is None or not isinstance(text, str):
            return None
        m = TCGA_PATIENT_RE.search(text.upper())
        return m.group(0) if m else None

    def _get_json(self, url: str, params: Optional[Dict] = None) -> Dict:
        resp = requests.get(url, params=params, timeout=120, verify=self.verify_ssl)
        resp.raise_for_status()
        return resp.json()

    def _fetch_patient_attribute(self, attribute_id: str) -> pd.DataFrame:
        url = f"{self.cbio_base_url}/studies/{self.study_id}/clinical-data"
        page = 0
        page_size = 10000
        all_rows = []

        while True:
            rows = self._get_json(
                url,
                params={
                    "attributeId": attribute_id,
                    "clinicalDataType": "PATIENT",
                    "projection": "SUMMARY",
                    "pageSize": page_size,
                    "pageNumber": page,
                }
            )
            if not rows:
                break
            all_rows.extend(rows)
            if len(rows) < page_size:
                break
            page += 1

        if not all_rows:
            return pd.DataFrame(columns=["patient_id", "value"])

        df = pd.DataFrame(all_rows)
        df["patient_id"] = df["patientId"].map(self._normalize_patient_id)
        df = df[["patient_id", "value"]].dropna(subset=["patient_id"]).drop_duplicates("patient_id")
        return df

    def _fetch_receptors_from_api(self) -> pd.DataFrame:
        LOGGER.info("Fetching receptor clinical data from cBioPortal API...")
        # Check available attributes
        url = f"{self.cbio_base_url}/studies/{self.study_id}/clinical-attributes"
        attrs = pd.DataFrame(self._get_json(url, params={"projection": "SUMMARY", "pageSize": 1000}))
        available = set(attrs["clinicalAttributeId"].astype(str).tolist()) if not attrs.empty else set()

        er_attr = "ER_STATUS_BY_IHC"
        pr_attr = "PR_STATUS_BY_IHC"
        her2_candidates = ["HER2_STATUS_BY_IHC", "IHC_HER2", "HER2_FISH_STATUS", "NTE_HER2_STATUS"]

        if er_attr not in available or pr_attr not in available:
            raise ValueError(f"ER or PR attributes not found in study {self.study_id}")

        her2_attr = next((c for c in her2_candidates if c in available), None)
        if not her2_attr:
            raise ValueError(f"No HER2 attribute found in study {self.study_id}")

        er_df = self._fetch_patient_attribute(er_attr).rename(columns={"value": "er_status"})
        pr_df = self._fetch_patient_attribute(pr_attr).rename(columns={"value": "pr_status"})
        her2_df = self._fetch_patient_attribute(her2_attr).rename(columns={"value": "her2_status"})

        merged = er_df.merge(pr_df, on="patient_id", how="outer").merge(her2_df, on="patient_id", how="outer")
        return merged

    def _normalize_status(self, value: str) -> str:
        if pd.isna(value) or value is None:
            return "Unknown"
        x = str(value).strip().lower().replace("_", " ").replace("-", " ")
        if x in ["negative", "neg", "not amplified", "non amplified", "0", "0+", "1+"]:
            return "Negative"
        elif x in ["positive", "pos", "amplified", "3+", "2+"]:
            # Note: 2+ is equivocal, but we treat it conservatively as positive unless specified otherwise
            return "Positive"
        return "Unknown"

    def load_clinical(self) -> pd.DataFrame:
        LOGGER.info("Loading TCGA Clinical Data...")
        
        # 1. Read local patient clinical info from path
        local_patient_file = self.data_dir / "brca_tcga_pan_can_atlas_2018" / "data_clinical_patient.txt"
        if not local_patient_file.exists():
            raise FileNotFoundError(f"Missing clinical patient file at {local_patient_file}")

        # Skip comment lines starting with #
        patient_df = pd.read_csv(local_patient_file, sep="\t", comment="#")
        patient_df["patient_id"] = patient_df["PATIENT_ID"].map(self._normalize_patient_id)
        patient_df = patient_df.dropna(subset=["patient_id"]).drop_duplicates("patient_id")

        # Map basic clinical columns
        clinical_base = pd.DataFrame({
            "patient_id": patient_df["patient_id"],
            "gender": patient_df["SEX"].str.upper(),
            "age": pd.to_numeric(patient_df["AGE"], errors="coerce"),
            "stage": patient_df["AJCC_PATHOLOGIC_TUMOR_STAGE"].fillna("Unknown"),
            "survival_status": patient_df["OS_STATUS"].map(
                lambda x: "DECEASED" if str(x).startswith("1") else ("LIVING" if str(x).startswith("0") else "Unknown")
            ),
            "survival_months": pd.to_numeric(patient_df["OS_MONTHS"], errors="coerce"),
            "source_study": "TCGA-BRCA"
        })

        # 2. Get Receptor Status (load from cache or API)
        receptors_df = None
        if self.receptor_cache.exists():
            try:
                LOGGER.info("Loading receptor status from cache: %s", self.receptor_cache)
                receptors_df = pd.read_csv(self.receptor_cache)
            except Exception as e:
                LOGGER.warning("Could not read receptor cache: %s", e)

        if receptors_df is None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                receptors_df = self._fetch_receptors_from_api()
                receptors_df.to_csv(self.receptor_cache, index=False)
                LOGGER.info("Cached receptor status to: %s", self.receptor_cache)
            except Exception as e:
                LOGGER.error("Failed to fetch receptors from API: %s", e)
                # Fail gracefully if we have mock receptors or fallback
                raise RuntimeError(
                    f"Receptor status is required to define the cohort but could not be retrieved and cache is missing. Error: {e}"
                )

        receptors_df["patient_id"] = receptors_df["patient_id"].map(self._normalize_patient_id)
        receptors_df = receptors_df.dropna(subset=["patient_id"]).drop_duplicates("patient_id")

        # Merge
        merged = clinical_base.merge(receptors_df, on="patient_id", how="left")
        merged["er_status"] = merged["er_status"].map(self._normalize_status)
        merged["pr_status"] = merged["pr_status"].map(self._normalize_status)
        merged["her2_status"] = merged["her2_status"].map(self._normalize_status)

        # Standardize Stage
        stage_mapping = {
            "STAGE I": "Stage I", "STAGE IA": "Stage I", "STAGE IB": "Stage I",
            "STAGE II": "Stage II", "STAGE IIA": "Stage II", "STAGE IIB": "Stage II",
            "STAGE III": "Stage III", "STAGE IIIA": "Stage III", "STAGE IIIB": "Stage III", "STAGE IIIC": "Stage III",
            "STAGE IV": "Stage IV", "STAGE X": "Unknown"
        }
        merged["stage"] = merged["stage"].str.upper().map(stage_mapping).fillna("Unknown")

        # Determine TNBC
        merged["is_tnbc"] = (
            (merged["er_status"] == "Negative") &
            (merged["pr_status"] == "Negative") &
            (merged["her2_status"] == "Negative")
        )
        return merged

    def _transpose_expression_matrix(self, df: pd.DataFrame, id_col: str) -> pd.DataFrame:
        df = df.set_index(id_col)
        # Drop Entrez ID if present
        if "Entrez_Gene_Id" in df.columns:
            df = df.drop(columns=["Entrez_Gene_Id"])
        
        # Transpose
        df_t = df.transpose()
        
        # Map sample names to patient IDs (e.g. TCGA-A2-A0D0-01A -> TCGA-A2-A0D0)
        df_t.index = df_t.index.map(self._normalize_patient_id)
        df_t = df_t.loc[df_t.index.dropna()]
        
        # In case of duplicate patient rows (e.g. primary tumor and metastatic sample), average them
        df_t = df_t.groupby(df_t.index).mean()
        df_t.index.name = "patient_id"
        
        # Deduplicate columns (genes/proteins)
        df_t = df_t.T.groupby(level=0).mean().T
        return df_t

    def load_rna(self) -> pd.DataFrame:
        LOGGER.info("Loading TCGA RNA expression matrix...")
        csv_path = self.data_dir / "data_mrna_seq_v2_rsem.csv"
        txt_path = self.data_dir / "brca_tcga_pan_can_atlas_2018" / "data_mrna_seq_v2_rsem.txt"

        if csv_path.exists():
            df = pd.read_csv(csv_path)
            id_col = "Hugo_Symbol"
        elif txt_path.exists():
            df = pd.read_csv(txt_path, sep="\t")
            id_col = "Hugo_Symbol"
        else:
            raise FileNotFoundError(f"No RNA expression file found at {csv_path} or {txt_path}")

        return self._transpose_expression_matrix(df, id_col)

    def load_protein(self) -> pd.DataFrame:
        LOGGER.info("Loading TCGA Protein expression matrix...")
        csv_path = self.data_dir / "data_protein_quantification.csv"
        txt_path = self.data_dir / "brca_tcga_pan_can_atlas_2018" / "data_protein_quantification.txt"

        if csv_path.exists():
            df = pd.read_csv(csv_path)
            id_col = "Composite.Element.REF"
        elif txt_path.exists():
            df = pd.read_csv(txt_path, sep="\t")
            id_col = "Composite.Element.REF"
        else:
            raise FileNotFoundError(f"No Protein expression file found at {csv_path} or {txt_path}")

        # Clean composite element names (e.g. A1BG|A1BG -> A1BG)
        if id_col in df.columns:
            df[id_col] = df[id_col].astype(str).map(lambda x: x.split("|")[0])

        return self._transpose_expression_matrix(df, id_col)

    def load_mutations(self) -> pd.DataFrame:
        LOGGER.info("Loading TCGA mutations...")
        csv_path = self.data_dir / "data_mutations.csv"
        txt_path = self.data_dir / "brca_tcga_pan_can_atlas_2018" / "data_mutations.txt"

        if csv_path.exists():
            df = pd.read_csv(csv_path)
        elif txt_path.exists():
            df = pd.read_csv(txt_path, sep="\t", comment="#")
        else:
            raise FileNotFoundError(f"No mutations file found at {csv_path} or {txt_path}")

        # Map and rename
        col_mapping = {
            "Tumor_Sample_Barcode": "patient_id",
            "Hugo_Symbol": "gene",
            "Variant_Classification": "variant_classification",
            "HGVSp": "hgvsp",
            "HGVSp_Short": "hgvsp",
            "HGVSc": "hgvsc"
        }
        
        # If both HGVSp and HGVSp_Short exist, drop HGVSp_Short to avoid duplicate target column names
        if "HGVSp" in df.columns and "HGVSp_Short" in df.columns:
            df = df.drop(columns=["HGVSp_Short"])

        # Build clean renaming map based on columns that exist in the dataframe
        rename_mapping = {}
        for source, target in col_mapping.items():
            if source in df.columns and target not in rename_mapping.values():
                rename_mapping[source] = target
                
        df = df.rename(columns=rename_mapping)
        
        # Keep only unique standardized target columns
        target_cols = ["patient_id", "gene", "variant_classification", "hgvsp", "hgvsc"]
        keep_cols = [c for c in target_cols if c in df.columns]
        df = df[keep_cols].copy()
        
        # If hgvsp is not present, fill with empty
        if "hgvsp" not in df.columns:
            df["hgvsp"] = ""
        if "hgvsc" not in df.columns:
            df["hgvsc"] = ""

        df["patient_id"] = df["patient_id"].map(self._normalize_patient_id)
        df = df.dropna(subset=["patient_id"])
        return df[["patient_id", "gene", "variant_classification", "hgvsp", "hgvsc"]]

    def _fetch_wsi_metadata_from_gdc(self, patient_ids: Sequence[str]) -> pd.DataFrame:
        LOGGER.info("Querying WSI metadata from GDC API...")
        rows = []
        chunk_size = 100
        patient_list = list(patient_ids)

        for i in range(0, len(patient_list), chunk_size):
            chunk = patient_list[i : i + chunk_size]
            filters = {
                "op": "and",
                "content": [
                    {"op": "in", "content": {"field": "cases.submitter_id", "value": chunk}},
                    {"op": "in", "content": {"field": "cases.project.project_id", "value": [self.project_id]}},
                    {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
                ],
            }
            payload = {
                "filters": json.dumps(filters),
                "fields": "file_id,file_name,cases.submitter_id,cases.samples.sample_type,cases.project.project_id",
                "format": "JSON",
                "size": "10000",
            }
            try:
                data = self._get_json(self.gdc_files_endpoint, params=payload)
                hits = data.get("data", {}).get("hits", [])
                rows.extend(hits)
            except Exception as e:
                LOGGER.error("GDC query error for chunk: %s", e)
                raise e

        if not rows:
            return pd.DataFrame(columns=["patient_id", "slide_id", "file_name", "sample_type", "source_study"])

        # Process and select best slide per patient
        processed_slides = []
        for hit in rows:
            cases = hit.get("cases", [])
            if not cases:
                continue
            pid = self._normalize_patient_id(cases[0].get("submitter_id", ""))
            if not pid:
                continue

            sample_type = ""
            for s in cases[0].get("samples", []):
                sample_type = s.get("sample_type", "")
                break

            processed_slides.append({
                "patient_id": pid,
                "slide_id": hit.get("file_id", ""),
                "file_name": hit.get("file_name", ""),
                "sample_type": sample_type,
                "source_study": "TCGA-BRCA"
            })

        df = pd.DataFrame(processed_slides)
        # Deduplicate to keep one slide per patient (preferably Primary Tumor)
        df["is_primary"] = df["sample_type"].str.lower().str.contains("primary tumor")
        df = df.sort_values(by="is_primary", ascending=False).drop_duplicates("patient_id")
        df = df.drop(columns=["is_primary"])
        return df

    def load_wsi_metadata(self) -> pd.DataFrame:
        LOGGER.info("Loading WSI metadata...")
        wsi_df = None
        if self.wsi_cache.exists():
            try:
                LOGGER.info("Loading WSI metadata from cache: %s", self.wsi_cache)
                wsi_df = pd.read_csv(self.wsi_cache)
            except Exception as e:
                LOGGER.warning("Could not read WSI cache: %s", e)

        if wsi_df is None:
            # We need the list of patients to query GDC
            try:
                # We do a fast load of clinical to get patient IDs
                clinical = self.load_clinical()
                patient_ids = clinical["patient_id"].dropna().unique().tolist()
                wsi_df = self._fetch_wsi_metadata_from_gdc(patient_ids)
                
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                wsi_df.to_csv(self.wsi_cache, index=False)
                LOGGER.info("Cached WSI metadata to: %s", self.wsi_cache)
            except Exception as e:
                LOGGER.error("Failed to fetch WSI metadata from GDC: %s", e)
                raise RuntimeError(
                    f"WSI metadata is required but could not be fetched and cache is missing. Error: {e}"
                )

        wsi_df["patient_id"] = wsi_df["patient_id"].map(self._normalize_patient_id)
        wsi_df = wsi_df.dropna(subset=["patient_id"]).drop_duplicates("patient_id")
        return wsi_df[["patient_id", "slide_id", "file_name", "sample_type", "source_study"]]
