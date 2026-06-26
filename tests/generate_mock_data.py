import os
import shutil
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import sys

# Add workspace to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.loader import StandardizedPatientDatabase

def create_mock_tcga(mock_dir: Path) -> None:
    tcga_dir = mock_dir / "brca_tcga_pan_can_atlas_2018"
    tcga_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Clinical patient file
    patients = [f"TCGA-AA-000{i}" for i in range(1, 6)]
    clinical_patient_content = """#Patient Identifier\tSex\tDiagnosis Age\tNeoplasm Disease Stage American Joint Committee on Cancer Code\tOverall Survival Status\tOverall Survival (Months)
#Identifier\tSex\tAge\tStage\tStatus\tMonths
#STRING\tSTRING\tNUMBER\tSTRING\tSTRING\tNUMBER~
#1\t1\t1\t1\t1\t1
PATIENT_ID\tSEX\tAGE\tAJCC_PATHOLOGIC_TUMOR_STAGE\tOS_STATUS\tOS_MONTHS
"""
    # 3 females, 2 males. Some living, some deceased.
    clinical_patient_content += "TCGA-AA-0001\tFemale\t45\tSTAGE IIA\t0:LIVING\t120.5\n"
    clinical_patient_content += "TCGA-AA-0002\tFemale\t54\tSTAGE IIIB\t1:DECEASED\t24.3\n"
    clinical_patient_content += "TCGA-AA-0003\tFemale\t62\tSTAGE IA\t0:LIVING\t88.1\n"
    clinical_patient_content += "TCGA-AA-0004\tMale\t70\tSTAGE IV\t1:DECEASED\t12.2\n"
    clinical_patient_content += "TCGA-AA-0005\tMale\t58\tSTAGE IIB\t0:LIVING\t45.0\n"
    
    with open(tcga_dir / "data_clinical_patient.txt", "w") as f:
        f.write(clinical_patient_content)
        
    # 2. Receptors (cached)
    cache_dir = mock_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # We will make TCGA-AA-0001 and TCGA-AA-0002 TNBC (Negative for all three)
    receptors_data = {
        "patient_id": patients,
        "er_status": ["Negative", "Negative", "Positive", "Negative", "Positive"],
        "pr_status": ["Negative", "Negative", "Positive", "Positive", "Negative"],
        "her2_status": ["Negative", "Negative", "Negative", "Positive", "Positive"]
    }
    pd.DataFrame(receptors_data).to_csv(cache_dir / "brca_tcga_receptors.csv", index=False)
    
    # 3. RNA expression matrix (wide)
    genes = ["SFRP4", "TP53", "BRCA1", "BRCA2", "EGFR", "GAPDH"]
    samples = [f"{p}-01" for p in patients]
    rna_data = {"Hugo_Symbol": genes, "Entrez_Gene_Id": [1, 2, 3, 4, 5, 6]}
    for s in samples:
        rna_data[s] = np.random.uniform(0.1, 10.0, len(genes))
    pd.DataFrame(rna_data).to_csv(mock_dir / "data_mrna_seq_v2_rsem.csv", index=False)
    
    # 4. Protein quantification (wide)
    proteins = ["SFRP4", "TP53", "BRCA1", "EGFR"]
    prot_data = {"Composite.Element.REF": [f"{p}|{p}" for p in proteins]}
    for s in samples:
        prot_data[s] = np.random.uniform(-2.0, 2.0, len(proteins))
    pd.DataFrame(prot_data).to_csv(mock_dir / "data_protein_quantification.csv", index=False)
    
    # 5. Mutations
    mut_data = {
        "Tumor_Sample_Barcode": ["TCGA-AA-0001-01", "TCGA-AA-0002-01", "TCGA-AA-0003-01"],
        "Hugo_Symbol": ["TP53", "BRCA1", "TP53"],
        "Variant_Classification": ["Missense_Mutation", "Nonsense_Mutation", "Missense_Mutation"],
        "HGVSp": ["p.R273H", "p.Q175X", "p.R175H"],
        "HGVSc": ["c.818G>A", "c.523C>T", "c.524G>A"]
    }
    pd.DataFrame(mut_data).to_csv(mock_dir / "data_mutations.csv", index=False)
    
    # 6. WSI Metadata (cached)
    wsi_data = {
        "patient_id": patients,
        "slide_id": [f"gdc-wsi-uuid-000{i}" for i in range(1, 6)],
        "file_name": [f"TCGA-AA-000{i}.svs" for i in range(1, 6)],
        "sample_type": ["Primary Tumor"] * 5,
        "source_study": ["TCGA-BRCA"] * 5
    }
    pd.DataFrame(wsi_data).to_csv(cache_dir / "TCGA-BRCA_wsi_metadata.csv", index=False)

def create_mock_cptac(mock_dir: Path) -> None:
    cptac_dir = mock_dir / "cptac_breast"
    cptac_dir.mkdir(parents=True, exist_ok=True)
    
    patients = [f"CPT000{i}" for i in range(1, 6)]
    
    # 1. Clinical
    clinical_data = {
        "Patient_ID": patients,
        "Gender": ["FEMALE"] * 5,
        "Age": [48, 61, 55, 39, 67],
        "Stage": ["Stage IIA", "Stage IIB", "Stage IIIA", "Stage I", "Stage IIIB"],
        "ER_Status": ["-", "-", "+", "-", "+"],
        "PR_Status": ["-", "-", "-", "-", "+"],
        "HER2_Status": ["-", "-", "-", "+", "-"], # CPT0001 and CPT0002 are TNBC (Negative/Negative/Negative)
        "Survival_Status": ["LIVING", "LIVING", "DECEASED", "LIVING", "DECEASED"],
        "Survival_Months": [45.2, 52.8, 18.1, 60.0, 31.4]
    }
    pd.DataFrame(clinical_data).to_csv(cptac_dir / "cptac_clinical.csv", index=False)
    
    # 2. RNA
    genes = ["SFRP4", "TP53", "BRCA1", "EGFR", "GAPDH", "ACTB"]
    rna_data = {"Gene": genes}
    for p in patients:
        rna_data[p] = np.random.uniform(0.1, 15.0, len(genes))
    pd.DataFrame(rna_data).to_csv(cptac_dir / "cptac_rna.csv", index=False)
    
    # 3. Protein
    proteins = ["SFRP4", "TP53", "EGFR", "ACTB"]
    prot_data = {"Gene": proteins}
    for p in patients:
        prot_data[p] = np.random.uniform(-3.0, 3.0, len(proteins))
    pd.DataFrame(prot_data).to_csv(cptac_dir / "cptac_protein.csv", index=False)
    
    # 4. Mutations
    mut_data = {
        "Patient_ID": ["CPT0001", "CPT0003"],
        "Gene": ["TP53", "EGFR"],
        "Variant_Classification": ["Missense_Mutation", "Missense_Mutation"],
        "HGVSp": ["p.R282W", "p.L858R"],
        "HGVSc": ["c.844C>T", "c.2573T>G"]
    }
    pd.DataFrame(mut_data).to_csv(cptac_dir / "cptac_mutations.csv", index=False)
    
    # 5. WSI
    wsi_data = {
        "Patient_ID": patients,
        "Slide_ID": [f"cptac-wsi-uuid-000{i}" for i in range(1, 6)],
        "File_Name": [f"CPT000{i}.svs" for i in range(1, 6)],
        "Sample_Type": ["Primary Tumor"] * 5
    }
    pd.DataFrame(wsi_data).to_csv(cptac_dir / "cptac_wsi_metadata.csv", index=False)

def run_verifications(output_dir: Path) -> None:
    print("\n--- RUNNING DATABASE VERIFICATION CHECKS ---")
    db = StandardizedPatientDatabase(output_dir)
    
    # Check clinical
    clinical = db.load_clinical()
    print(f"Loaded clinical data size: {clinical.shape}")
    assert clinical.shape[0] == 10, "Expected 10 total patients (5 TCGA + 5 CPTAC)"
    assert set(clinical["source_study"].unique()) == {"TCGA-BRCA", "CPTAC-Breast"}, "Expected both studies"
    print("Clinical records verified successfully.")
    
    # Check TNBC detection
    tnbc = db.get_tnbc_cohort()
    print(f"TNBC cohort size: {len(tnbc)} patients ({tnbc})")
    # Expected: TCGA-AA-0001, TCGA-AA-0002, CPT0001, CPT0002 (4 patients)
    assert len(tnbc) == 4, "Expected exactly 4 TNBC patients"
    assert "TCGA-AA-0001" in tnbc and "CPT0001" in tnbc, "Expected TCGA-AA-0001 and CPT0001 to be in TNBC cohort"
    print("TNBC cohort detection verified successfully.")
    
    # Check mutations
    mutations = db.load_mutations()
    print(f"Loaded mutations size: {mutations.shape}")
    assert mutations.shape[0] == 5, "Expected 5 total mutations (3 TCGA + 2 CPTAC)"
    assert "variant_classification" in mutations.columns
    print("Mutations verified successfully.")
    
    # Check WSI metadata
    wsi = db.load_wsi_metadata()
    print(f"Loaded WSI size: {wsi.shape}")
    assert wsi.shape[0] == 10, "Expected 10 WSI slides cataloged"
    print("WSI metadata verified successfully.")
    
    # Check expression matrices and alignment
    rna = db.load_rna()
    print(f"Loaded RNA matrix size: {rna.shape}")
    assert rna.shape[0] == 10, "Expected 10 patients in RNA matrix"
    assert "SFRP4" in rna.columns, "Expected SFRP4 to be in RNA columns"
    # GAPDH should be present in both, ACTB only in CPTAC (so should be NaN for TCGA)
    assert "GAPDH" in rna.columns
    assert "ACTB" in rna.columns
    assert pd.isna(rna.loc["TCGA-AA-0001", "ACTB"]), "TCGA patients should have NaN for CPTAC-only gene ACTB"
    print("RNA expression matrix verified successfully.")
    
    protein = db.load_protein()
    print(f"Loaded Protein matrix size: {protein.shape}")
    assert protein.shape[0] == 10, "Expected 10 patients in Protein matrix"
    assert "SFRP4" in protein.columns, "Expected SFRP4 to be in Protein columns"
    print("Protein expression matrix verified successfully.")
    
    # Test partial loading/filtering
    rna_sfrp4 = db.load_rna(genes=["SFRP4"])
    assert rna_sfrp4.shape == (10, 1), "Filtered RNA load should return 10 patients x 1 gene"
    print("Partial expression loading verified successfully.")
    
    print("\n[SUCCESS] ALL DATABASE INTEGRITY CHECKS PASSED!")

def main():
    mock_dir = Path("mock_data")
    output_dir = Path("mock_output")
    
    # Clean old mock dirs if present
    if mock_dir.exists():
        shutil.rmtree(mock_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
        
    print(f"Generating mock data in: {mock_dir.resolve()}")
    create_mock_tcga(mock_dir)
    create_mock_cptac(mock_dir)
    
    # Now execute pipeline script using os.system
    cmd = f"{sys.executable} src/run_pipeline.py --data-dir {mock_dir} --output-dir {output_dir}"
    print(f"Running command: {cmd}")
    status = os.system(cmd)
    if status != 0:
        print("[ERROR] Pipeline execution failed!")
        sys.exit(1)
        
    # Run assertions
    run_verifications(output_dir)

if __name__ == "__main__":
    main()
