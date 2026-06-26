import logging
import re
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import requests
from .base import BaseDatasetLoader

LOGGER = logging.getLogger("cptac_loader")
CPTAC_PATIENT_RE = re.compile(r"(CPT[0-9]+|C3[A-Z0-9]-[0-9]+)")

class CPTACDatasetLoader(BaseDatasetLoader):
    """
    Dataset loader for CPTAC Breast Cancer cohort.
    Supports dual modes:
    - Uses the official `cptac` Python package for molecular/clinical data if local CSVs are not present.
    - Falls back to local CSV parsing if local files exist (used for mock tests and offline modes).
    """
    def __init__(
        self,
        data_dir: Path,
        cbio_base_url: str = "https://www.cbioportal.org/api",
        insecure: bool = False
    ):
        super().__init__(data_dir)
        self.cbio_base_url = cbio_base_url
        self.verify_ssl = not insecure
        self.cptac_dir = self.data_dir / "cptac_breast"
        
        # Determine if we should use the official python package
        self.use_package = not self.cptac_dir.exists()
        self.brca = None
        
        self.cache_dir = self.data_dir / "cache"
        self.receptor_cache = self.cache_dir / "cptac_receptors.csv"

        if self.use_package:
            LOGGER.info("No local CPTAC directory found. Pipeline will use the official 'cptac' Python library.")
        else:
            LOGGER.info("Found local CPTAC files. Pipeline will read directly from CSV files.")

    def _init_brca(self) -> None:
        if self.brca is None:
            import cptac
            LOGGER.info("Initializing cptac.Brca()...")
            self.brca = cptac.Brca()

    def _normalize_patient_id(self, text: str) -> Optional[str]:
        if text is None or not isinstance(text, str):
            return None
        text_clean = text.strip().upper()
        if text_clean.startswith("X") and len(text_clean) > 1 and text_clean[1].isdigit():
            text_clean = text_clean[1:]
        m = CPTAC_PATIENT_RE.search(text_clean)
        return m.group(0) if m else text_clean

    def _normalize_status(self, value: str) -> str:
        if pd.isna(value) or value is None:
            return "Unknown"
        x = str(value).strip().lower()
        if x in ["negative", "neg", "0", "not amplified", "non amplified", "-"]:
            return "Negative"
        elif x in ["positive", "pos", "+", "amplified", "1", "3+"]:
            return "Positive"
        return "Unknown"

    def _normalize_stage(self, stage_str: str) -> str:
        if pd.isna(stage_str):
            return "Unknown"
        s = str(stage_str).strip().upper()
        if "STAGE I" in s:
            return "Stage I"
        elif "STAGE II" in s:
            return "Stage II"
        elif "STAGE III" in s:
            return "Stage III"
        elif "STAGE IV" in s:
            return "Stage IV"
        return "Unknown"

    # --- cBioPortal API queries for CPTAC receptors ---
    def _fetch_cptac_receptors_from_cbio(self) -> pd.DataFrame:
        LOGGER.info("Fetching CPTAC receptor clinical attributes from cBioPortal API (study: brca_cptac_2020)...")
        study_id = "brca_cptac_2020"
        
        # Helper to fetch attribute values
        def fetch_val(attr_id: str) -> pd.DataFrame:
            url = f"{self.cbio_base_url}/studies/{study_id}/clinical-data"
            resp = requests.get(
                url, 
                params={
                    "attributeId": attr_id,
                    "clinicalDataType": "PATIENT",
                    "projection": "SUMMARY",
                    "pageSize": 10000
                },
                timeout=120,
                verify=self.verify_ssl
            )
            resp.raise_for_status()
            rows = resp.json()
            if not rows:
                return pd.DataFrame(columns=["patient_id", "value"])
            df = pd.DataFrame(rows)
            df["patient_id"] = df["patientId"].map(self._normalize_patient_id)
            return df[["patient_id", "value"]].dropna(subset=["patient_id"]).drop_duplicates("patient_id")

        er_df = fetch_val("ER_UPDATED_CLINICAL_STATUS").rename(columns={"value": "er_status"})
        pr_df = fetch_val("PR_CLINICAL_STATUS").rename(columns={"value": "pr_status"})
        her2_df = fetch_val("ERBB2_UPDATED_CLINICAL_STATUS").rename(columns={"value": "her2_status"})

        merged = er_df.merge(pr_df, on="patient_id", how="outer").merge(her2_df, on="patient_id", how="outer")
        return merged

    # --- Package-based Loading Methods ---
    def _load_clinical_package(self) -> pd.DataFrame:
        self._init_brca()
        df = self.brca.get_clinical(source="mssm")
        
        # Normalize basics
        standardized = pd.DataFrame()
        standardized["patient_id"] = df.index.astype(str).map(self._normalize_patient_id)
        standardized["gender"] = df["sex"].str.upper()
        standardized["age"] = pd.to_numeric(df["age"], errors="coerce")
        standardized["stage"] = df["tumor_stage_pathological"].map(self._normalize_stage)
        
        standardized["survival_status"] = df["vital_status_at_date_of_last_contact"].map(
            lambda x: "DECEASED" if str(x).strip().lower() in ["deceased", "dead", "1"] else "LIVING"
        )
        
        # Convert survival days to months
        days_col = "Overall survival, days"
        if days_col in df.columns:
            standardized["survival_months"] = pd.to_numeric(df[days_col], errors="coerce") / 30.4
        else:
            standardized["survival_months"] = 60.0
            
        standardized["source_study"] = "CPTAC-Breast"

        # Load receptors (cBioPortal API or cache)
        receptors_df = None
        if self.receptor_cache.exists():
            try:
                LOGGER.info("Loading CPTAC receptors from cache: %s", self.receptor_cache)
                receptors_df = pd.read_csv(self.receptor_cache)
            except Exception as e:
                LOGGER.warning("Could not read CPTAC receptors cache: %s", e)

        if receptors_df is None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                receptors_df = self._fetch_cptac_receptors_from_cbio()
                receptors_df.to_csv(self.receptor_cache, index=False)
                LOGGER.info("Cached CPTAC receptors to: %s", self.receptor_cache)
            except Exception as e:
                LOGGER.error("Failed to fetch CPTAC receptors from cBioPortal: %s", e)
                raise RuntimeError(
                    f"Receptors clinical data is required for cohort selection but could not be retrieved. Error: {e}"
                )

        receptors_df["patient_id"] = receptors_df["patient_id"].map(self._normalize_patient_id)
        receptors_df = receptors_df.dropna(subset=["patient_id"]).drop_duplicates("patient_id")

        merged = standardized.merge(receptors_df, on="patient_id", how="left")
        merged["er_status"] = merged["er_status"].map(self._normalize_status)
        merged["pr_status"] = merged["pr_status"].map(self._normalize_status)
        merged["her2_status"] = merged["her2_status"].map(self._normalize_status)

        # Determine TNBC
        merged["is_tnbc"] = (
            (merged["er_status"] == "Negative") &
            (merged["pr_status"] == "Negative") &
            (merged["her2_status"] == "Negative")
        )
        return merged

    def _load_rna_package(self) -> pd.DataFrame:
        self._init_brca()
        df = self.brca.get_transcriptomics(source="washu")
        # Simplify MultiIndex columns (Gene, Ensembl_ID) -> Gene
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = df.index.astype(str).map(self._normalize_patient_id)
        df = df.groupby(df.index).mean()
        df.index.name = "patient_id"
        # Deduplicate columns (genes)
        df = df.T.groupby(level=0).mean().T
        return df

    def _load_protein_package(self) -> pd.DataFrame:
        self._init_brca()
        df = self.brca.get_proteomics(source="umich")
        # Simplify MultiIndex columns (Gene, RefSeq_ID) -> Gene
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = df.index.astype(str).map(self._normalize_patient_id)
        df = df.groupby(df.index).mean()
        df.index.name = "patient_id"
        # Deduplicate columns (proteins)
        df = df.T.groupby(level=0).mean().T
        return df

    def _load_mutations_package(self) -> pd.DataFrame:
        self._init_brca()
        df = self.brca.get_somatic_mutation(source="harmonized")
        
        cdna_col = next((c for c in df.columns if "cdna" in c.lower() or "c.change" in c.lower()), None)
        
        data = {
            "patient_id": df.index.astype(str).map(self._normalize_patient_id).tolist(),
            "gene": df["Gene"].astype(str).tolist() if "Gene" in df.columns else ["Unknown"] * len(df),
            "variant_classification": df["Mutation"].astype(str).tolist() if "Mutation" in df.columns else ["Missense_Mutation"] * len(df),
            "hgvsp": df["Location"].astype(str).tolist() if "Location" in df.columns else [""] * len(df),
            "hgvsc": df[cdna_col].astype(str).tolist() if cdna_col else [""] * len(df)
        }
        
        return pd.DataFrame(data).dropna(subset=["patient_id"])


    # --- Dual-mode Entrypoints ---
    def load_clinical(self) -> pd.DataFrame:
        if self.use_package:
            return self._load_clinical_package()
            
        LOGGER.info("Loading CPTAC Clinical Data from local CSV...")
        df = pd.read_csv(self.cptac_dir / "cptac_clinical.csv")
        col_map = {c.lower(): c for c in df.columns}
        
        id_col = col_map.get("patient_id") or col_map.get("patientid") or col_map.get("case_id") or df.columns[0]
        sex_col = col_map.get("gender") or col_map.get("sex")
        age_col = col_map.get("age") or col_map.get("age_at_diagnosis")
        stage_col = col_map.get("stage") or col_map.get("tumor_stage") or col_map.get("pathologic_stage")
        er_col = col_map.get("er_status") or col_map.get("estrogen_receptor") or col_map.get("er")
        pr_col = col_map.get("pr_status") or col_map.get("progesterone_receptor") or col_map.get("pr")
        her2_col = col_map.get("her2_status") or col_map.get("her2") or col_map.get("her2_status_by_ihc")
        
        status_col = col_map.get("survival_status") or col_map.get("vital_status") or col_map.get("status")
        months_col = col_map.get("survival_months") or col_map.get("overall_survival_months") or col_map.get("os_months")

        standardized = pd.DataFrame()
        standardized["patient_id"] = df[id_col].astype(str).map(self._normalize_patient_id)
        standardized["gender"] = df[sex_col].str.upper() if sex_col else "FEMALE"
        standardized["age"] = pd.to_numeric(df[age_col], errors="coerce") if age_col else 50.0
        standardized["stage"] = df[stage_col].map(self._normalize_stage) if stage_col else "Unknown"
        
        standardized["er_status"] = df[er_col].map(self._normalize_status) if er_col else "Unknown"
        standardized["pr_status"] = df[pr_col].map(self._normalize_status) if pr_col else "Unknown"
        standardized["her2_status"] = df[her2_col].map(self._normalize_status) if her2_col else "Unknown"
        
        if status_col:
            standardized["survival_status"] = df[status_col].map(
                lambda x: "DECEASED" if str(x).strip().lower() in ["deceased", "dead", "1"] else "LIVING"
            )
        else:
            standardized["survival_status"] = "LIVING"
            
        standardized["survival_months"] = pd.to_numeric(df[months_col], errors="coerce") if months_col else 60.0
        standardized["source_study"] = "CPTAC-Breast"

        standardized["is_tnbc"] = (
            (standardized["er_status"] == "Negative") &
            (standardized["pr_status"] == "Negative") &
            (standardized["her2_status"] == "Negative")
        )
        return standardized.drop_duplicates("patient_id")

    def _load_expression_matrix(self, file_path: Path) -> pd.DataFrame:
        df = pd.read_csv(file_path)
        col_map = {c.lower(): c for c in df.columns}
        gene_col = col_map.get("gene") or col_map.get("hugo_symbol") or col_map.get("composite.element.ref") or df.columns[0]
        
        df = df.set_index(gene_col)
        df.index = df.index.astype(str)
        df_t = df.transpose()
        df_t.index = df_t.index.astype(str).map(self._normalize_patient_id)
        df_t = df_t.loc[df_t.index.dropna()]
        df_t = df_t.groupby(df_t.index).mean()
        df_t.index.name = "patient_id"
        # Deduplicate columns (genes/proteins)
        df_t = df_t.T.groupby(level=0).mean().T
        return df_t

    def load_rna(self) -> pd.DataFrame:
        if self.use_package:
            return self._load_rna_package()
            
        LOGGER.info("Loading CPTAC RNA from local CSV...")
        rna_file = self.cptac_dir / "cptac_rna.csv"
        if not rna_file.exists():
            csv_files = list(self.cptac_dir.glob("*rna*.csv"))
            if csv_files:
                rna_file = csv_files[0]
            else:
                raise FileNotFoundError(f"CPTAC RNA file not found in {self.cptac_dir}")
        return self._load_expression_matrix(rna_file)

    def load_protein(self) -> pd.DataFrame:
        if self.use_package:
            return self._load_protein_package()
            
        LOGGER.info("Loading CPTAC Protein from local CSV...")
        protein_file = self.cptac_dir / "cptac_protein.csv"
        if not protein_file.exists():
            csv_files = list(self.cptac_dir.glob("*protein*.csv"))
            if csv_files:
                protein_file = csv_files[0]
            else:
                raise FileNotFoundError(f"CPTAC protein file not found in {self.cptac_dir}")
        return self._load_expression_matrix(protein_file)

    def load_mutations(self) -> pd.DataFrame:
        if self.use_package:
            return self._load_mutations_package()
            
        LOGGER.info("Loading CPTAC Mutations from local CSV...")
        mutations_file = self.cptac_dir / "cptac_mutations.csv"
        if not mutations_file.exists():
            csv_files = list(self.cptac_dir.glob("*mutations*.csv"))
            if csv_files:
                mutations_file = csv_files[0]
            else:
                return pd.DataFrame(columns=["patient_id", "gene", "variant_classification", "hgvsp", "hgvsc"])

        df = pd.read_csv(mutations_file)
        col_map = {c.lower(): c for c in df.columns}
        
        id_col = col_map.get("patient_id") or col_map.get("tumor_sample_barcode") or df.columns[0]
        gene_col = col_map.get("gene") or col_map.get("hugo_symbol") or (df.columns[1] if len(df.columns) > 1 else None)
        class_col = col_map.get("variant_classification") or col_map.get("mutation_type")
        hgvsp_col = col_map.get("hgvsp") or col_map.get("hgvsp_short")
        hgvsc_col = col_map.get("hgvsc")

        standardized = pd.DataFrame()
        standardized["patient_id"] = df[id_col].astype(str).map(self._normalize_patient_id)
        standardized["gene"] = df[gene_col].astype(str) if gene_col else "Unknown"
        standardized["variant_classification"] = df[class_col].astype(str) if class_col else "Missense_Mutation"
        standardized["hgvsp"] = df[hgvsp_col].astype(str) if hgvsp_col else ""
        standardized["hgvsc"] = df[hgvsc_col].astype(str) if hgvsc_col else ""

        return standardized.dropna(subset=["patient_id"])

    def load_wsi_metadata(self) -> pd.DataFrame:
        # Both modes read WSI metadata from local file/cache (TCIA manifest) if present
        wsi_file = self.cptac_dir / "cptac_wsi_metadata.csv"
        if not wsi_file.exists():
            wsi_file = self.cache_dir / "cptac_wsi_metadata.csv"
            
        if not wsi_file.exists():
            # If no slide manifest is present, return an empty template
            return pd.DataFrame(columns=["patient_id", "slide_id", "file_name", "sample_type", "source_study"])

        df = pd.read_csv(wsi_file)
        col_map = {c.lower(): c for c in df.columns}
        
        id_col = col_map.get("patient_id") or col_map.get("case_id") or df.columns[0]
        slide_col = col_map.get("slide_id") or col_map.get("file_id") or col_map.get("image_id")
        file_col = col_map.get("file_name") or col_map.get("image_name")
        type_col = col_map.get("sample_type") or col_map.get("tissue_type")

        standardized = pd.DataFrame()
        standardized["patient_id"] = df[id_col].astype(str).map(self._normalize_patient_id)
        standardized["slide_id"] = df[slide_col].astype(str) if slide_col else df.index.astype(str)
        standardized["file_name"] = df[file_col].astype(str) if file_col else df[slide_col].astype(str) + ".svs"
        standardized["sample_type"] = df[type_col].astype(str) if type_col else "Primary Tumor"
        standardized["source_study"] = "CPTAC-Breast"

        return standardized.dropna(subset=["patient_id"]).drop_duplicates("patient_id")
