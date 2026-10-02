import argparse
import logging
from pathlib import Path
import pandas as pd
import sys

# Add current workspace to path to allow importing src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.loader import TCGADatasetLoader, CPTACDatasetLoader, StandardizedPatientDatabase

LOGGER = logging.getLogger("run_pipeline")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dataset Loader and Orchestrator for Phase 1, Phase 8 (Feature Extraction), and Phase 9 (Attention MIL)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing source datasets")
    parser.add_argument("--output-dir", type=Path, default=Path("output/standardized_db"), help="Directory to save the standardized database")
    
    # TCGA specific params
    parser.add_argument("--study-id", type=str, default="brca_tcga", help="cBioPortal TCGA Study ID")
    parser.add_argument("--project-id", type=str, default="TCGA-BRCA", help="GDC Project ID")
    
    # API endpoints
    parser.add_argument("--cbio-base-url", type=str, default="https://www.cbioportal.org/api")
    parser.add_argument("--gdc-files-endpoint", type=str, default="https://api.gdc.cancer.gov/files")
    
    parser.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification for API calls")
    parser.add_argument("--no-tcga", action="store_true", help="Skip loading TCGA-BRCA dataset")
    parser.add_argument("--no-cptac", action="store_true", help="Skip loading CPTAC-Breast dataset")
    
    # Phase 8 & 9 Orchestration params
    parser.add_argument("--run-loader", action="store_true", default=None, help="Run Phase 1 Dataset Loader (defaults to True if no other phases are specified)")
    parser.add_argument("--run-feature-extraction", action="store_true", help="Run Phase 8: UNI Feature Extraction")
    parser.add_argument("--run-attention-mil", action="store_true", help="Run Phase 9: Attention MIL")
    parser.add_argument("--run-histology-features", action="store_true", help="Run Phase 10: Histology Features")
    parser.add_argument("--run-feature-fusion", action="store_true", help="Run Phase 11: Feature Fusion")
    parser.add_argument("--patches-dir", type=Path, default=Path("output/patches_512"), help="Directory containing patches")
    parser.add_argument("--features-dir", type=Path, default=Path("output/features"), help="Directory containing extracted features")
    parser.add_argument("--cohort-dir", type=Path, default=Path("output/cohort_extraction"), help="Directory containing cohort information")
    parser.add_argument("--mock-embeddings", action="store_true", help="Generate mock embeddings during feature extraction")
    parser.add_argument("--target-variable", type=str, default="SFRP4_mrna_class", help="Target classification variable for Attention MIL")
    parser.add_argument("--mil-epochs", type=int, default=20, help="Number of epochs for Attention MIL training")
    
    # Phase 12 & 13 Orchestration params
    parser.add_argument("--run-statistical-analysis", action="store_true", help="Run Phase 12: Statistical Analysis")
    parser.add_argument("--run-ml-prediction", action="store_true", help="Run Phase 13: Machine Learning Prediction")
    parser.add_argument("--analysis-dir", type=Path, default=Path("output/analysis"), help="Directory to save statistical and ML analysis outputs")
    parser.add_argument("--ml-modalities", type=str, default="all", help="Modalities to include in ML training ('all', 'clinical+histology', etc.)")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of cross-validation folds for ML prediction")
    
    # Phase 14 & 15 Orchestration params
    parser.add_argument("--run-explainability", action="store_true", help="Run Phase 14: Model Explainability (SHAP)")
    parser.add_argument("--run-external-validation", action="store_true", help="Run Phase 15: External Validation (Train TCGA, Validate CPTAC)")
    parser.add_argument("--train-size", type=int, default=75, help="Number of training cases to select")
    parser.add_argument("--val-size", type=int, default=76, help="Number of external validation cases to select")
    
    return parser.parse_args()

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def load_env_file(env_path: Path = Path(".env")) -> None:
    import os
    if env_path.exists():
        try:
            with open(env_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip().strip('"').strip("'")
                        if key:
                            os.environ[key] = val
                            LOGGER.info("Loaded environment variable %s from %s", key, env_path.name)
        except Exception as e:
            LOGGER.warning("Failed to load .env file: %s", e)

def run_script_main(main_func, args_list: list) -> None:
    import sys
    old_argv = sys.argv
    sys.argv = args_list
    try:
        main_func()
    finally:
        sys.argv = old_argv

def main() -> None:
    configure_logging()
    load_env_file()
    args = parse_args()
    
    run_loader = args.run_loader
    if run_loader is None:
        run_loader = not (
            args.run_feature_extraction or 
            args.run_attention_mil or 
            args.run_histology_features or 
            args.run_feature_fusion or
            args.run_statistical_analysis or
            args.run_ml_prediction or
            args.run_explainability or
            args.run_external_validation
        )
        
    if run_loader:
        LOGGER.info("Starting Phase 1 Dataset Loader Pipeline...")
        LOGGER.info("Input data directory: %s", args.data_dir.resolve())
        LOGGER.info("Output database directory: %s", args.output_dir.resolve())
        
        clinical_dfs = []
        rna_dfs = []
        protein_dfs = []
        mutation_dfs = []
        wsi_dfs = []
        
        loaded_studies = []
        
        # 1. Load TCGA BRCA
        tcga_dir = args.data_dir / "brca_tcga_pan_can_atlas_2018"
        if not args.no_tcga:
            if tcga_dir.exists():
                LOGGER.info("Found TCGA-BRCA directory, loading...")
                try:
                    tcga_loader = TCGADatasetLoader(
                        data_dir=args.data_dir,
                        study_id=args.study_id,
                        project_id=args.project_id,
                        cbio_base_url=args.cbio_base_url,
                        gdc_files_endpoint=args.gdc_files_endpoint,
                        insecure=args.insecure
                    )
                    tcga_data = tcga_loader.load_all()
                    
                    clinical_dfs.append(tcga_data["clinical"])
                    rna_dfs.append(tcga_data["rna"])
                    protein_dfs.append(tcga_data["protein"])
                    mutation_dfs.append(tcga_data["mutations"])
                    wsi_dfs.append(tcga_data["wsi_metadata"])
                    
                    loaded_studies.append("TCGA-BRCA")
                    LOGGER.info("Successfully loaded TCGA-BRCA: %d patients", len(tcga_data["clinical"]))
                except Exception as e:
                    LOGGER.error("Error loading TCGA-BRCA: %s", e, exc_info=True)
                    raise e
            else:
                LOGGER.warning("TCGA-BRCA directory not found at: %s", tcga_dir)
        else:
            LOGGER.info("TCGA-BRCA load skipped via --no-tcga flag")

        # 2. Load CPTAC Breast
        if not args.no_cptac:
            LOGGER.info("Loading CPTAC-Breast dataset...")
            try:
                cptac_loader = CPTACDatasetLoader(
                    data_dir=args.data_dir,
                    cbio_base_url=args.cbio_base_url,
                    insecure=args.insecure
                )
                cptac_data = cptac_loader.load_all()
                
                clinical_dfs.append(cptac_data["clinical"])
                rna_dfs.append(cptac_data["rna"])
                protein_dfs.append(cptac_data["protein"])
                mutation_dfs.append(cptac_data["mutations"])
                wsi_dfs.append(cptac_data["wsi_metadata"])
                
                loaded_studies.append("CPTAC-Breast")
                LOGGER.info("Successfully loaded CPTAC-Breast: %d patients", len(cptac_data["clinical"]))
            except Exception as e:
                LOGGER.error("Error loading CPTAC-Breast: %s", e, exc_info=True)
                raise e
        else:
            LOGGER.info("CPTAC-Breast load skipped via --no-cptac flag")

        if not loaded_studies:
            LOGGER.error("No datasets were loaded! Verify your parameters and flags.")
            sys.exit(1)
            
        # 3. Merge Datasets
        LOGGER.info("Merging loaded cohorts: %s", loaded_studies)
        
        # Relational clinical, mutations, WSI
        merged_clinical = pd.concat(clinical_dfs, ignore_index=True)
        merged_mutations = pd.concat(mutation_dfs, ignore_index=True)
        merged_wsi = pd.concat(wsi_dfs, ignore_index=True)
        
        # Expression matrices: Outer join on columns (genes/proteins) to keep all features
        LOGGER.info("Aligning and merging RNA matrices...")
        merged_rna = pd.concat(rna_dfs, axis=0, join="outer")
        
        LOGGER.info("Aligning and merging Protein matrices...")
        merged_protein = pd.concat(protein_dfs, axis=0, join="outer")
        
        # 4. Save to Standardized Database
        db = StandardizedPatientDatabase(args.output_dir)
        LOGGER.info("Saving standardized patient database to %s...", args.output_dir)
        
        extra_metadata = {
            "loaded_studies": loaded_studies,
            "rna_overlap_genes": int(sum(rna_dfs[0].columns.isin(rna_dfs[1].columns))) if len(rna_dfs) > 1 else int(rna_dfs[0].shape[1]),
            "protein_overlap_proteins": int(sum(protein_dfs[0].columns.isin(protein_dfs[1].columns))) if len(protein_dfs) > 1 else int(protein_dfs[0].shape[1])
        }
        
        db.save(
            clinical=merged_clinical,
            rna=merged_rna,
            protein=merged_protein,
            mutations=merged_mutations,
            wsi_metadata=merged_wsi,
            extra_metadata=extra_metadata
        )
        
        # 5. Display Report
        summary = db.get_summary()
        
        report = f"""
======================================================================
PHASE 1 PIPELINE RUN COMPLETE
======================================================================
Database Location:     {db.db_path.resolve()}
Studies Loaded:        {", ".join(summary['studies'])}
Unique Patients:       {summary['patient_count']}
TNBC Cohort Patients:  {summary['tnbc_count']}
WSI Slides Cataloged:  {summary['wsi_count']}
Mutations Recorded:    {summary['mutations_count']}
RNA Matrix Shape:      {merged_rna.shape[0]} patients x {summary['rna_genes']} genes
Protein Matrix Shape:  {merged_protein.shape[0]} patients x {summary['protein_count']} proteins
======================================================================
"""
        print(report)
        LOGGER.info("Phase 1 Loader Pipeline executed successfully!")
        
    # Phase 8: Feature Extraction
    if args.run_feature_extraction:
        LOGGER.info("Starting Phase 8 Feature Extraction via orchestrator...")
        from src.uni_feature_extraction import main as run_feature_extraction
        feat_args = [
            "src/uni_feature_extraction.py",
            "--patches-dir", str(args.patches_dir),
            "--output-dir", str(args.features_dir)
        ]
        if args.mock_embeddings:
            feat_args.append("--mock")
        run_script_main(run_feature_extraction, feat_args)
        
    # Phase 9: Attention MIL
    if args.run_attention_mil:
        LOGGER.info("Starting Phase 9 Attention MIL via orchestrator...")
        from src.attention_mil import main as run_attention_mil
        mil_args = [
            "src/attention_mil.py",
            "--features-dir", str(args.features_dir),
            "--cohort-dir", str(args.cohort_dir),
            "--target-variable", args.target_variable,
            "--epochs", str(args.mil_epochs),
            "--output-dir", str(args.output_dir.parent / "models")
        ]
        run_script_main(run_attention_mil, mil_args)

    # Phase 10: Histology Features
    if args.run_histology_features:
        LOGGER.info("Starting Phase 10 Histology Features via orchestrator...")
        from src.histology_features import main as run_histology_features
        hist_args = [
            "src/histology_features.py",
            "--patches-dir", str(args.patches_dir),
            "--features-dir", str(args.features_dir),
            "--output-dir", str(args.features_dir)
        ]
        if args.mock_embeddings:
            hist_args.append("--mock")
        run_script_main(run_histology_features, hist_args)

    # Phase 11: Feature Fusion
    if args.run_feature_fusion:
        LOGGER.info("Starting Phase 11 Feature Fusion via orchestrator...")
        from src.feature_fusion import main as run_feature_fusion
        fusion_args = [
            "src/feature_fusion.py",
            "--db-dir", str(args.output_dir),
            "--features-dir", str(args.features_dir),
            "--output-dir", str(args.features_dir)
        ]
        if args.mock_embeddings:
            fusion_args.append("--mock")
        run_script_main(run_feature_fusion, fusion_args)
 
    # Phase 12: Statistical Analysis
    if args.run_statistical_analysis:
        LOGGER.info("Starting Phase 12 Statistical Analysis via orchestrator...")
        from src.statistical_analysis import main as run_statistical_analysis
        
        # Resolve feature file path: if mock, we can check if it exists in features-dir
        feat_file = args.features_dir / "patient_features.csv"
        
        analysis_args = [
            "src/statistical_analysis.py",
            "--features-file", str(feat_file),
            "--output-dir", str(args.analysis_dir)
        ]
        run_script_main(run_statistical_analysis, analysis_args)

    # Phase 13: Machine Learning Prediction
    if args.run_ml_prediction:
        LOGGER.info("Starting Phase 13 Machine Learning Prediction via orchestrator...")
        from src.ml_prediction import main as run_ml_prediction
        
        feat_file = args.features_dir / "patient_features.csv"
        
        ml_args = [
            "src/ml_prediction.py",
            "--features-file", str(feat_file),
            "--output-dir", str(args.analysis_dir),
            "--modalities", args.ml_modalities,
            "--cv-folds", str(args.cv_folds)
        ]
        run_script_main(run_ml_prediction, ml_args)
 
    # Phase 14: Model Explainability (SHAP)
    if args.run_explainability:
        LOGGER.info("Starting Phase 14 Model Explainability via orchestrator...")
        from src.explainability import main as run_explainability
        
        feat_file = args.features_dir / "patient_features.csv"
        
        explain_args = [
            "src/explainability.py",
            "--features-file", str(feat_file),
            "--output-dir", str(args.analysis_dir),
            "--modalities", args.ml_modalities
        ]
        run_script_main(run_explainability, explain_args)

    # Phase 15: External Validation
    if args.run_external_validation:
        LOGGER.info("Starting Phase 15 External Validation via orchestrator...")
        from src.external_validation import main as run_external_validation
        
        feat_file = args.features_dir / "patient_features.csv"
        
        val_args = [
            "src/external_validation.py",
            "--features-file", str(feat_file),
            "--output-dir", str(args.analysis_dir),
            "--modalities", args.ml_modalities,
            "--train-size", str(args.train_size),
            "--val-size", str(args.val_size)
        ]
        run_script_main(run_external_validation, val_args)

    LOGGER.info("Pipeline execution finished.")

if __name__ == "__main__":
    main()
