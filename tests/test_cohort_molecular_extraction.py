import os
import sys
import shutil
from pathlib import Path
import pandas as pd

# Add workspace to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

def test_extraction():
    db_dir = Path("mock_output")
    output_dir = Path("mock_cohort_extraction")
    
    # Clean previous output
    if output_dir.exists():
        shutil.rmtree(output_dir)
        
    # Run command
    cmd = f"{sys.executable} src/cohort_molecular_extraction.py --db-dir {db_dir} --output-dir {output_dir}"
    print(f"Running command: {cmd}")
    status = os.system(cmd)
    assert status == 0, "cohort_molecular_extraction.py script failed to execute!"
    
    # 1. Verify Patient IDs
    patient_ids_file = output_dir / "tnbc_patient_ids.txt"
    assert patient_ids_file.exists(), "tnbc_patient_ids.txt was not created!"
    with open(patient_ids_file, "r") as f:
        patient_ids = [line.strip() for line in f if line.strip()]
        
    expected_ids = ["CPT0001", "CPT0002", "TCGA-AA-0001", "TCGA-AA-0002"]
    assert sorted(patient_ids) == sorted(expected_ids), f"Expected {expected_ids}, got {patient_ids}"
    print("TNBC Patient IDs verified successfully.")
    
    # 2. Verify Clinical Cohort Table
    clinical_file = output_dir / "tnbc_cohort_clinical.csv"
    assert clinical_file.exists()
    clinical_df = pd.read_csv(clinical_file)
    assert len(clinical_df) == 4
    assert set(clinical_df["patient_id"]) == set(expected_ids)
    print("TNBC clinical details verified successfully.")
    
    # 3. Verify Patient Molecular Table
    mol_file = output_dir / "patient_molecular_table.csv"
    assert mol_file.exists()
    mol_df = pd.read_csv(mol_file)
    assert len(mol_df) == 4
    
    # Check expected columns
    expected_base_cols = ["patient_id", "source_study", "SFRP4_mrna", "mutated_genes", "mutation_details"]
    for col in expected_base_cols:
        assert col in mol_df.columns, f"Missing column {col} in molecular table"
        
    # Check that protein columns are prefixed with prot_
    protein_cols = [c for c in mol_df.columns if c.startswith("prot_")]
    assert len(protein_cols) > 0, "No protein columns found!"
    assert "prot_SFRP4" in protein_cols, "Missing prot_SFRP4 column!"
    
    # Check mutation aggregation values
    # TCGA-AA-0001 has TP53 mutation
    aa1_mut = mol_df.loc[mol_df["patient_id"] == "TCGA-AA-0001", "mutated_genes"].values[0]
    aa1_detail = mol_df.loc[mol_df["patient_id"] == "TCGA-AA-0001", "mutation_details"].values[0]
    assert aa1_mut == "TP53"
    assert aa1_detail == "TP53:p.R273H"
    
    # CPT0002 has no somatic mutations
    cpt2_mut = mol_df.loc[mol_df["patient_id"] == "CPT0002", "mutated_genes"].values[0]
    # In pandas, empty string or NaN
    assert pd.isna(cpt2_mut) or cpt2_mut == ""
    
    print("Patient Molecular Table structure and values verified successfully.")
    print("\n[SUCCESS] ALL COHORT MOLECULAR EXTRACTION TESTS PASSED!")

if __name__ == "__main__":
    test_extraction()
