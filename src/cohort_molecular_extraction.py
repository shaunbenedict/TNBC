import argparse
import logging
from pathlib import Path
import pandas as pd
import sys
import sqlite3
from typing import List

# Add current workspace to path to allow importing src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.loader import StandardizedPatientDatabase

LOGGER = logging.getLogger("cohort_molecular_extraction")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 & 3: TNBC Cohort Selection and Patient Molecular Extraction."
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=Path("output/standardized_db"),
        help="Directory containing the standardized patient database"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/cohort_extraction"),
        help="Directory to save extraction outputs"
    )
    return parser.parse_args()

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def aggregate_mutations(mutations_df: pd.DataFrame, tnbc_patient_ids: List[str]) -> pd.DataFrame:
    """
    Groups somatic mutations by patient and aggregates them into semicolon-separated strings.
    """
    if mutations_df.empty:
        return pd.DataFrame(columns=["mutated_genes", "mutation_details"], index=pd.Index([], name="patient_id"))
        
    # Filter for TNBC patients
    tnbc_muts = mutations_df[mutations_df["patient_id"].isin(tnbc_patient_ids)].copy()
    
    if tnbc_muts.empty:
        return pd.DataFrame(
            data={"mutated_genes": "", "mutation_details": ""},
            index=pd.Index(tnbc_patient_ids, name="patient_id")
        )
        
    # Helper to clean and format mutation details
    # E.g. TP53:p.R273H or TP53 if variant is missing
    def make_detail(row):
        gene = str(row["gene"]).strip()
        hgvsp = str(row["hgvsp"]).strip() if pd.notna(row["hgvsp"]) else ""
        if hgvsp and hgvsp.lower() != "none" and hgvsp.lower() != "":
            return f"{gene}:{hgvsp}"
        return gene

    tnbc_muts["detail"] = tnbc_muts.apply(make_detail, axis=1)
    
    # Group by patient_id
    grouped = tnbc_muts.groupby("patient_id").agg(
        mutated_genes=("gene", lambda g: ";".join(sorted(g.dropna().unique()))),
        mutation_details=("detail", lambda d: ";".join(sorted(d.dropna().unique())))
    )
    
    # Reindex to ensure all TNBC patients are present (even those without mutations)
    grouped = grouped.reindex(tnbc_patient_ids).fillna("")
    return grouped

def main() -> None:
    args = parse_args()
    configure_logging()
    
    LOGGER.info("Starting Phase 2 & 3: Cohort Selection & Molecular Extraction...")
    LOGGER.info("Database directory: %s", args.db_dir.resolve())
    LOGGER.info("Output directory: %s", args.output_dir.resolve())
    
    # 1. Initialize Database
    try:
        db = StandardizedPatientDatabase(args.db_dir)
    except Exception as e:
        LOGGER.error("Failed to initialize database: %s", e)
        sys.exit(1)
        
    # 2. Phase 2: TNBC Cohort Selection
    LOGGER.info("Selecting TNBC Cohort (ER-/PR-/HER2-)...")
    try:
        tnbc_patient_ids = db.get_tnbc_cohort()
        LOGGER.info("Identified %d TNBC patients.", len(tnbc_patient_ids))
    except Exception as e:
        LOGGER.error("Failed to fetch TNBC cohort: %s", e)
        sys.exit(1)
        
    # Create output directories
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("output/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save patient IDs file
    patient_ids_file = args.output_dir / "tnbc_patient_ids.txt"
    with open(patient_ids_file, "w") as f:
        for pid in sorted(tnbc_patient_ids):
            f.write(f"{pid}\n")
    LOGGER.info("Saved TNBC patient IDs to %s", patient_ids_file)
    
    # Save clinical cohort table
    try:
        clinical_df = db.load_clinical()
        tnbc_clinical = clinical_df[clinical_df["patient_id"].isin(tnbc_patient_ids)].copy()
        tnbc_clinical = tnbc_clinical.sort_values("patient_id").reset_index(drop=True)
        tnbc_clinical.to_csv(args.output_dir / "tnbc_cohort_clinical.csv", index=False)
        LOGGER.info("Saved TNBC clinical details to %s", args.output_dir / "tnbc_cohort_clinical.csv")
    except Exception as e:
        LOGGER.warning("Could not save clinical subset: %s", e)
        tnbc_clinical = pd.DataFrame(columns=["patient_id"])
        
    # 3. Phase 3: Molecular Extraction
    LOGGER.info("Extracting molecular profiles for TNBC patients...")
    
    # 3.1 Extract SFRP4 mRNA expression
    try:
        rna_df = db.load_rna(genes=["SFRP4"])
        if "SFRP4" in rna_df.columns:
            rna_df = rna_df.rename(columns={"SFRP4": "SFRP4_mrna"})
        else:
            LOGGER.warning("SFRP4 not found in RNA expression matrix. Creating empty column.")
            rna_df["SFRP4_mrna"] = pd.NA
    except Exception as e:
        LOGGER.error("Failed to load RNA expression: %s", e)
        rna_df = pd.DataFrame(index=pd.Index(tnbc_patient_ids, name="patient_id"))
        rna_df["SFRP4_mrna"] = pd.NA
        
    # 3.2 Extract somatic mutation profile
    try:
        mutations_df = db.load_mutations()
        mut_aggregated = aggregate_mutations(mutations_df, tnbc_patient_ids)
        LOGGER.info("Successfully aggregated mutation profiles.")
    except Exception as e:
        LOGGER.error("Failed to load or aggregate mutations: %s", e)
        mut_aggregated = pd.DataFrame(
            data={"mutated_genes": "", "mutation_details": ""},
            index=pd.Index(tnbc_patient_ids, name="patient_id")
        )
        
    # 3.3 Extract protein abundances
    try:
        protein_df = db.load_protein()
        # Filter for TNBC cohort
        protein_df = protein_df.loc[protein_df.index.isin(tnbc_patient_ids)]
        # Prefix protein columns to avoid namespace collisions with mRNA
        protein_df = protein_df.add_prefix("prot_")
        LOGGER.info("Loaded protein abundances for %d proteins.", len(protein_df.columns))
    except Exception as e:
        LOGGER.error("Failed to load protein abundances: %s", e)
        protein_df = pd.DataFrame(index=pd.Index(tnbc_patient_ids, name="patient_id"))
        
    # 4. Merge Molecular Table
    LOGGER.info("Building Patient Molecular Table...")
    
    # Start with base clinical info
    molecular_table = tnbc_clinical[["patient_id", "source_study"]].copy()
    
    # Merge SFRP4 mRNA
    molecular_table = molecular_table.merge(
        rna_df[["SFRP4_mrna"]], left_on="patient_id", right_index=True, how="left"
    )
    
    # Merge mutations
    molecular_table = molecular_table.merge(
        mut_aggregated, left_on="patient_id", right_index=True, how="left"
    )
    
    # Merge proteins
    if not protein_df.empty:
        molecular_table = molecular_table.merge(
            protein_df, left_on="patient_id", right_index=True, how="left"
        )
        
    # Sort and reset index
    molecular_table = molecular_table.sort_values("patient_id").reset_index(drop=True)
    
    # Save outputs
    output_csv = args.output_dir / "patient_molecular_table.csv"
    molecular_table.to_csv(output_csv, index=False)
    LOGGER.info("Saved Patient Molecular Table to %s", output_csv)
    
    # Write a copy to output/results/tnbc_patient_molecular_table.csv for downstream pipelines
    results_csv = results_dir / "tnbc_patient_molecular_table.csv"
    molecular_table.to_csv(results_csv, index=False)
    LOGGER.info("Saved copy of Patient Molecular Table to %s", results_csv)
    
    print(f"""
======================================================================
COHORT SELECTION & MOLECULAR EXTRACTION COMPLETE
======================================================================
TNBC Patients Selected:    {len(tnbc_patient_ids)}
Somatic Mutations Linked:  {len(molecular_table[molecular_table['mutated_genes'] != ''])}
mRNA Columns:              1 (SFRP4_mrna)
Protein Columns:           {len(protein_df.columns)} (prefixed with 'prot_')
Output Table Location:     {output_csv.resolve()}
======================================================================
""")

if __name__ == "__main__":
    main()
