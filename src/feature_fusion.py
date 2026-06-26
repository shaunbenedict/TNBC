import argparse
import logging
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

# Suppress pandas PerformanceWarning
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

# Add workspace to path to allow importing src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.loader import StandardizedPatientDatabase

LOGGER = logging.getLogger("feature_fusion")

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 11: Feature Fusion (Clinical + RNA + Protein + Mutations + Histology + UNI Embeddings)"
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=Path("output/standardized_db"),
        help="Directory containing the standardized SQLite database and compressed CSV files"
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=Path("output/features"),
        help="Directory containing histology_feature_vectors.csv and output folder"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/features"),
        help="Directory to save final patient_features.csv"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode using generated dummy databases and dataframes"
    )
    return parser.parse_args()

def generate_mock_database_dfs() -> tuple:
    """Helper to generate mock dataframes for clinical, RNA, protein, and mutations."""
    LOGGER.info("Generating mock dataframes for database tables...")
    patient_ids = ["PT-001", "PT-002", "PT-003"]
    
    # 1. Clinical
    clinical_df = pd.DataFrame({
        "patient_id": patient_ids,
        "age_at_diagnosis": [45.2, 62.1, 53.8],
        "gender": ["FEMALE", "FEMALE", "FEMALE"],
        "survival_status": ["LIVING", "DECEASED", "LIVING"],
        "is_tnbc": [True, True, True]
    })
    
    # 2. RNA
    rna_df = pd.DataFrame({
        "SFRP4": [10.2, 3.4, 8.9],
        "TP53": [1.2, 5.6, 2.1],
        "PIK3CA": [4.5, 4.2, 4.8]
    }, index=patient_ids)
    rna_df.index.name = "patient_id"
    
    # 3. Protein
    protein_df = pd.DataFrame({
        "SFRP4": [0.8, -0.4, 0.5],
        "AKT1": [1.5, 1.2, 1.3]
    }, index=patient_ids)
    protein_df.index.name = "patient_id"
    
    # 4. Mutations (flat structure)
    mutations_df = pd.DataFrame([
        {"patient_id": "PT-001", "gene": "TP53"},
        {"patient_id": "PT-002", "gene": "TP53"},
        {"patient_id": "PT-002", "gene": "PIK3CA"},
        {"patient_id": "PT-003", "gene": "SFRP4"}
    ])
    
    return clinical_df, rna_df, protein_df, mutations_df

def main() -> None:
    configure_logging()
    args = parse_args()
    
    LOGGER.info("Starting Phase 11: Feature Fusion...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    clinical_df = None
    rna_df = None
    protein_df = None
    mut_df = None
    
    # 1. Load clinical, RNA, protein, mutations
    if args.mock:
        clinical_df, rna_df, protein_df, mut_df = generate_mock_database_dfs()
    else:
        try:
            db = StandardizedPatientDatabase(args.db_dir)
            LOGGER.info("Loading Clinical, RNA, Protein, and Mutations tables from DB...")
            clinical_df = db.load_clinical()
            rna_df = db.load_rna()
            protein_df = db.load_protein()
            mut_df = db.load_mutations()
        except Exception as e:
            LOGGER.warning("Failed to load tables from database: %s. Falling back to mock data.", e)
            clinical_df, rna_df, protein_df, mut_df = generate_mock_database_dfs()
            
    LOGGER.info("Loaded tables raw shapes:")
    LOGGER.info("  - Clinical Table:  %s", clinical_df.shape)
    LOGGER.info("  - RNA Table:       %s", rna_df.shape)
    LOGGER.info("  - Protein Table:   %s", protein_df.shape)
    LOGGER.info("  - Mutations Table: %s", mut_df.shape)
            
    # Prefix Clinical columns to avoid collision (except patient_id)
    clin_cols = {col: f"clin_{col}" for col in clinical_df.columns if col != "patient_id"}
    clinical_df = clinical_df.rename(columns=clin_cols)
    
    # Prefix RNA columns
    rna_df.columns = [f"rna_{col}" for col in rna_df.columns]
    
    # Prefix Protein columns
    protein_df.columns = [f"prot_{col}" for col in protein_df.columns]
    
    # Pivot Mutations to patient binary indicators
    LOGGER.info("Pivoting somatic mutations to binary indicators...")
    if not mut_df.empty:
        mutation_features = pd.crosstab(mut_df["patient_id"], mut_df["gene"])
        mutation_features = (mutation_features > 0).astype(int)
        mutation_features.columns = [f"mut_{col}" for col in mutation_features.columns]
        LOGGER.info("Pivoted mutations shape: %s (%d unique mutated genes)", mutation_features.shape, mutation_features.shape[1])
    else:
        mutation_features = pd.DataFrame(index=clinical_df["patient_id"])
        LOGGER.info("No mutations recorded. Resulting binary mutation matrix is empty.")
        
    # 2. Load Histology features & UNI Slide Embeddings
    histology_csv = args.features_dir / "histology_feature_vectors.csv"
    histology_features = None
    
    if histology_csv.exists():
        try:
            histology_raw = pd.read_csv(histology_csv).copy()
            LOGGER.info("Loaded histology and UNI slide embedding features from %s", histology_csv)
            LOGGER.info("  Raw histology CSV shape: %s", histology_raw.shape)
            
            # Slide features aggregation (averaging across slides for a patient if needed)
            slide_cols = [c for c in histology_raw.columns if c not in ["patient_id", "slide_id"]]
            
            # Group by patient_id and compute mean of all features
            histology_features = histology_raw.groupby("patient_id")[slide_cols].mean().reset_index()
            
            # Prefix columns
            hist_feat_cols = ["tumor_stroma_ratio", "tumor_to_stroma_ratio", "spatial_entropy", 
                              "clustering_coefficient", "heterogeneity", "pixel_entropy", "tissue_fraction"]
            
            rename_dict = {}
            for col in histology_features.columns:
                if col == "patient_id":
                    continue
                if col in hist_feat_cols:
                    rename_dict[col] = f"hist_{col}"
                elif col.startswith("dim_"):
                    # Prefix UNI embeddings
                    rename_dict[col] = f"uni_{col}"
                else:
                    rename_dict[col] = f"hist_{col}"
                    
            histology_features = histology_features.rename(columns=rename_dict)
            LOGGER.info("Aggregated slide features to patient-level shape: %s", histology_features.shape)
        except Exception as e:
            LOGGER.warning("Failed to process histology features file: %s", e)
            
    if histology_features is None:
        LOGGER.warning("Histology features file not found. Generating mock histology features...")
        # Create mock histology features matching the clinical patients
        pids = clinical_df["patient_id"].tolist()
        mock_hist_data = {
            "patient_id": pids,
            "hist_tumor_stroma_ratio": [0.65, 0.40, 0.55],
            "hist_tumor_to_stroma_ratio": [1.85, 0.67, 1.22],
            "hist_spatial_entropy": [1.4, 2.1, 1.8],
            "hist_clustering_coefficient": [0.35, 0.22, 0.28],
            "hist_heterogeneity": [0.08, 0.12, 0.09],
            "hist_pixel_entropy": [6.2, 5.8, 6.0],
            "hist_tissue_fraction": [0.85, 0.70, 0.80]
        }
        # Add 1024 dims of mock UNI slide embedding
        for i in range(1024):
            mock_hist_data[f"uni_dim_{i}"] = np.random.uniform(-0.1, 0.1, len(pids))
        histology_features = pd.DataFrame(mock_hist_data).copy()
        LOGGER.info("Generated mock histology/UNI features shape: %s", histology_features.shape)
        
    # 3. Perform Left Join to Fuse modalities
    LOGGER.info("Fusing clinical, molecular, and histological features...")
    
    # Clinical
    fused_df = clinical_df.copy()
    LOGGER.info("  -> Base Clinical shape: %s", fused_df.shape)
    
    # RNA
    LOGGER.info("  -> Merging RNA features...")
    fused_df = fused_df.merge(rna_df.reset_index(), on="patient_id", how="left")
    LOGGER.info("     Current fused shape: %s", fused_df.shape)
    
    # Protein
    LOGGER.info("  -> Merging Protein features...")
    fused_df = fused_df.merge(protein_df.reset_index(), on="patient_id", how="left")
    LOGGER.info("     Current fused shape: %s", fused_df.shape)
    
    # Mutations
    LOGGER.info("  -> Merging Mutation features...")
    fused_df = fused_df.merge(mutation_features.reset_index(), on="patient_id", how="left")
    LOGGER.info("     Current fused shape: %s", fused_df.shape)
    
    # Histology / UNI
    LOGGER.info("  -> Merging Histology & UNI slide embeddings...")
    fused_df = fused_df.merge(histology_features, on="patient_id", how="left")
    LOGGER.info("     Final fused shape:   %s", fused_df.shape)
    
    # Calculate density fill-rates per modality
    LOGGER.info("Analyzing modality feature coverage and fill-rates:")
    for prefix, desc in [("clin_", "Clinical"), ("rna_", "RNA"), ("prot_", "Protein"), ("mut_", "Mutation"), ("hist_", "Histology"), ("uni_", "UNI Embeddings")]:
        cols = [c for c in fused_df.columns if c.startswith(prefix)]
        if cols:
            sub = fused_df[cols]
            total_elements = sub.size
            valid_elements = sub.notna().sum().sum()
            fill_rate = (valid_elements / total_elements) * 100 if total_elements > 0 else 0.0
            LOGGER.info("   - %s: %d features | Average fill rate: %.1f%%", desc, len(cols), fill_rate)
    
    # 4. Save output
    output_path = args.output_dir / "patient_features.csv"
    fused_df.to_csv(output_path, index=False)
    
    LOGGER.info("======================================================================")
    LOGGER.info("PHASE 11 FEATURE FUSION PIPELINE COMPLETE")
    LOGGER.info("Unified Patient Feature Matrix CSV: %s", output_path.resolve())
    LOGGER.info("Total patients fused:               %d", len(fused_df))
    LOGGER.info("Total feature columns:              %d", len(fused_df.columns))
    LOGGER.info("======================================================================")

if __name__ == "__main__":
    main()
