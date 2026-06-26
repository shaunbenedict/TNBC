import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd

class StandardizedPatientDatabase:
    """
    Manages loading, saving, and querying of the Standardized Patient Database.
    Relational clinical, mutation, and WSI data are stored in a SQLite database.
    High-dimensional RNA and protein matrices are stored in compressed CSV files.
    """
    def __init__(self, db_dir: Path):
        self.db_dir = Path(db_dir)
        self.db_path = self.db_dir / "patient_database.db"
        self.rna_path = self.db_dir / "rna_expression.csv.gz"
        self.protein_path = self.db_dir / "protein_expression.csv.gz"

    def save(
        self,
        clinical: pd.DataFrame,
        rna: pd.DataFrame,
        protein: pd.DataFrame,
        mutations: pd.DataFrame,
        wsi_metadata: pd.DataFrame,
        extra_metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Saves all DataFrames to the database directory.
        """
        self.db_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save Relational Data to SQLite
        conn = sqlite3.connect(self.db_path)
        try:
            # Save clinical data
            clinical.to_sql("clinical", conn, if_exists="replace", index=False)
            
            # Save mutations data
            mutations.to_sql("mutations", conn, if_exists="replace", index=False)
            
            # Save WSI metadata
            wsi_metadata.to_sql("wsi_metadata", conn, if_exists="replace", index=False)

            # Create indices for fast querying
            cursor = conn.cursor()
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_clinical_patient ON clinical(patient_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_mutations_patient_gene ON mutations(patient_id, gene)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_wsi_patient ON wsi_metadata(patient_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_wsi_slide ON wsi_metadata(slide_id)")
            
            # Save study metadata
            study_summary = {
                "patient_count": int(clinical["patient_id"].nunique()),
                "tnbc_count": int(clinical["is_tnbc"].sum()) if "is_tnbc" in clinical.columns else 0,
                "rna_genes": int(rna.shape[1]),
                "protein_count": int(protein.shape[1]),
                "mutations_count": int(mutations.shape[0]),
                "wsi_count": int(wsi_metadata.shape[0]),
                "studies": list(clinical["source_study"].unique()) if "source_study" in clinical.columns else []
            }
            if extra_metadata:
                study_summary.update(extra_metadata)
                
            metadata_rows = [{"key": k, "value": json.dumps(v)} for k, v in study_summary.items()]
            metadata_df = pd.DataFrame(metadata_rows)
            metadata_df.to_sql("study_metadata", conn, if_exists="replace", index=False)
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_metadata_key ON study_metadata(key)")
            conn.commit()
        finally:
            conn.close()

        # 2. Save Expression Data to Compressed CSVs
        rna.to_csv(self.rna_path, compression="gzip", index=True)
        protein.to_csv(self.protein_path, compression="gzip", index=True)

    def load_clinical(self) -> pd.DataFrame:
        """Loads clinical table from SQLite."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        try:
            df = pd.read_sql_query("SELECT * FROM clinical", conn)
            # Reconvert is_tnbc to boolean (SQLite stores as 0/1)
            if "is_tnbc" in df.columns:
                df["is_tnbc"] = df["is_tnbc"].astype(bool)
            return df
        finally:
            conn.close()

    def load_mutations(self, genes: Optional[List[str]] = None) -> pd.DataFrame:
        """Loads mutations, optionally filtered by a list of gene symbols."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        try:
            if genes:
                placeholders = ",".join("?" for _ in genes)
                query = f"SELECT * FROM mutations WHERE gene IN ({placeholders})"
                return pd.read_sql_query(query, conn, params=genes)
            else:
                return pd.read_sql_query("SELECT * FROM mutations", conn)
        finally:
            conn.close()

    def load_wsi_metadata(self) -> pd.DataFrame:
        """Loads Whole Slide Image metadata from SQLite."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        try:
            return pd.read_sql_query("SELECT * FROM wsi_metadata", conn)
        finally:
            conn.close()

    def load_rna(self, genes: Optional[List[str]] = None) -> pd.DataFrame:
        """Loads RNA expression matrix, optionally filtered for specific genes."""
        if not self.rna_path.exists():
            raise FileNotFoundError(f"RNA expression file not found at {self.rna_path}")
        
        # If specific genes are requested, we can use usecols to optimize load
        if genes:
            # We must always load the index column (patient_id, which is col 0)
            # We first peek at headers
            headers = pd.read_csv(self.rna_path, compression="gzip", nrows=0).columns.tolist()
            index_col = headers[0]
            keep_cols = [index_col] + [g for g in genes if g in headers]
            df = pd.read_csv(self.rna_path, compression="gzip", usecols=keep_cols)
            df.set_index(index_col, inplace=True)
            return df
        else:
            df = pd.read_csv(self.rna_path, compression="gzip")
            df.set_index(df.columns[0], inplace=True)
            return df

    def load_protein(self, proteins: Optional[List[str]] = None) -> pd.DataFrame:
        """Loads protein expression matrix, optionally filtered for specific proteins."""
        if not self.protein_path.exists():
            raise FileNotFoundError(f"Protein expression file not found at {self.protein_path}")
        
        if proteins:
            headers = pd.read_csv(self.protein_path, compression="gzip", nrows=0).columns.tolist()
            index_col = headers[0]
            keep_cols = [index_col] + [p for p in proteins if p in headers]
            df = pd.read_csv(self.protein_path, compression="gzip", usecols=keep_cols)
            df.set_index(index_col, inplace=True)
            return df
        else:
            df = pd.read_csv(self.protein_path, compression="gzip")
            df.set_index(df.columns[0], inplace=True)
            return df

    def get_tnbc_cohort(self) -> List[str]:
        """Returns patient_ids belonging to the TNBC cohort."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT patient_id FROM clinical WHERE is_tnbc = 1")
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_summary(self) -> Dict[str, Any]:
        """Loads processing summary and metrics from SQLite."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        try:
            df = pd.read_sql_query("SELECT * FROM study_metadata", conn)
            summary = {}
            for _, row in df.iterrows():
                try:
                    summary[row["key"]] = json.loads(row["value"])
                except json.JSONDecodeError:
                    summary[row["key"]] = row["value"]
            return summary
        finally:
            conn.close()
