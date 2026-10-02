import os
import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import shutil
from unittest.mock import patch, MagicMock

# Add workspace to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import src.uni_feature_extraction as uni_feature_extraction
import src.attention_mil as attention_mil
import src.run_pipeline as run_pipeline
import src.histology_features as histology_features
import src.feature_fusion as feature_fusion
import src.statistical_analysis as statistical_analysis
import src.ml_prediction as ml_prediction
import src.explainability as explainability
import src.external_validation as external_validation

class TestFeaturesMIL(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("tests/test_output_mil")
        self.test_dir.mkdir(parents=True, exist_ok=True)
        
        self.patches_dir = self.test_dir / "patches"
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        
        self.cohort_dir = self.test_dir / "cohort_extraction"
        self.cohort_dir.mkdir(parents=True, exist_ok=True)
        
        self.features_dir = self.test_dir / "features"
        self.features_dir.mkdir(parents=True, exist_ok=True)
        
        self.models_dir = self.test_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # 1. Create a dummy tile manifest
        self.tile_manifest_path = self.patches_dir / "tile_manifest.csv"
        # 3 slides, 2 patients, different number of tiles
        tiles_data = [
            {"patient_id": "PT-001", "slide_id": "SL-001", "x": 100, "y": 200, "tile_filename": "tile_1.png"},
            {"patient_id": "PT-001", "slide_id": "SL-001", "x": 300, "y": 400, "tile_filename": "tile_2.png"},
            {"patient_id": "PT-001", "slide_id": "SL-002", "x": 100, "y": 200, "tile_filename": "tile_3.png"},
            {"patient_id": "PT-002", "slide_id": "SL-003", "x": 500, "y": 600, "tile_filename": "tile_4.png"},
            {"patient_id": "PT-002", "slide_id": "SL-003", "x": 700, "y": 800, "tile_filename": "tile_5.png"},
            {"patient_id": "PT-002", "slide_id": "SL-003", "x": 900, "y": 100, "tile_filename": "tile_6.png"},
        ]
        pd.DataFrame(tiles_data).to_csv(self.tile_manifest_path, index=False)

        # Create dummy tile image files
        for tile in tiles_data:
            p_dir = self.patches_dir / tile["patient_id"]
            p_dir.mkdir(parents=True, exist_ok=True)
            with open(p_dir / tile["tile_filename"], "w") as f:
                f.write("dummy image data")

        # 2. Create dummy clinical and molecular tables
        self.molecular_path = self.cohort_dir / "patient_molecular_table.csv"
        self.clinical_path = self.cohort_dir / "tnbc_cohort_clinical.csv"
        
        # Patient molecular data
        mol_data = [
            {"patient_id": "PT-001", "SFRP4_mrna": 12.5},
            {"patient_id": "PT-002", "SFRP4_mrna": 2.1},
        ]
        pd.DataFrame(mol_data).to_csv(self.molecular_path, index=False)

        # Patient clinical data
        clin_data = [
            {"patient_id": "PT-001", "survival_status": "LIVING", "is_tnbc": True},
            {"patient_id": "PT-002", "survival_status": "DECEASED", "is_tnbc": True},
        ]
        pd.DataFrame(clin_data).to_csv(self.clinical_path, index=False)

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_phase8_mock_extraction(self):
        # Run mock feature extraction
        test_args = [
            "--patches-dir", str(self.patches_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        
        with patch("sys.argv", ["src/uni_feature_extraction.py"] + test_args):
            uni_feature_extraction.main()

        # Check feature files are created
        feature_manifest_path = self.features_dir / "feature_manifest.csv"
        self.assertTrue(feature_manifest_path.exists())
        
        manifest_df = pd.read_csv(feature_manifest_path)
        self.assertEqual(len(manifest_df), 3) # 3 slides
        
        # Check pt files are valid dictionary structures
        emb_dir = self.features_dir / "UNI_embeddings"
        self.assertTrue(emb_dir.exists())
        
        pt_files = list(emb_dir.glob("*.pt"))
        self.assertEqual(len(pt_files), 3)
        
        # Load one and check contents
        data = torch.load(pt_files[0])
        self.assertIn("patient_id", data)
        self.assertIn("slide_id", data)
        self.assertIn("embeddings", data)
        self.assertIn("tile_filenames", data)
        self.assertIn("coords", data)
        
        self.assertEqual(data["embeddings"].shape[1], 1024)
        
    def test_phase9_attention_mil(self):
        # First generate mock features
        test_feat_args = [
            "--patches-dir", str(self.patches_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/uni_feature_extraction.py"] + test_feat_args):
            uni_feature_extraction.main()
            
        # Run Attention MIL on the generated mock features
        test_mil_args = [
            "--features-dir", str(self.features_dir),
            "--cohort-dir", str(self.cohort_dir),
            "--output-dir", str(self.models_dir),
            "--target-variable", "SFRP4_mrna_class",
            "--epochs", "2",
            "--lr", "0.01"
        ]
        
        with patch("sys.argv", ["src/attention_mil.py"] + test_mil_args):
            attention_mil.main()

        # Verify outputs are written
        model_checkpoint = self.models_dir / "attention_mil.pt"
        self.assertTrue(model_checkpoint.exists(), "Model checkpoint was not saved!")
        
        slide_embeddings = self.features_dir / "slide_embeddings.csv"
        tile_attention = self.features_dir / "tile_attention_weights.csv"
        
        self.assertTrue(slide_embeddings.exists())
        self.assertTrue(tile_attention.exists())
        
        # Check shapes & columns
        slide_df = pd.read_csv(slide_embeddings)
        self.assertEqual(len(slide_df), 3) # 3 slides
        self.assertIn("dim_0", slide_df.columns)
        self.assertIn("dim_1023", slide_df.columns)
        
        tile_df = pd.read_csv(tile_attention)
        self.assertEqual(len(tile_df), 6) # 6 tiles total
        self.assertIn("attention_weight", tile_df.columns)
        self.assertIn("scaled_attention_weight", tile_df.columns)

    def test_phase10_histology_features(self):
        # First generate mock features
        test_feat_args = [
            "--patches-dir", str(self.patches_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/uni_feature_extraction.py"] + test_feat_args):
            uni_feature_extraction.main()
            
        # Run histology features computation on generated mock features
        test_hist_args = [
            "--patches-dir", str(self.patches_dir),
            "--features-dir", str(self.features_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/histology_features.py"] + test_hist_args):
            histology_features.main()
            
        output_file = self.features_dir / "histology_feature_vectors.csv"
        self.assertTrue(output_file.exists())
        
        df = pd.read_csv(output_file)
        self.assertEqual(len(df), 3)
        self.assertIn("tumor_stroma_ratio", df.columns)
        self.assertIn("tumor_to_stroma_ratio", df.columns)
        self.assertIn("spatial_entropy", df.columns)
        self.assertIn("clustering_coefficient", df.columns)
        self.assertIn("heterogeneity", df.columns)
        self.assertIn("pixel_entropy", df.columns)
        self.assertIn("tissue_fraction", df.columns)
        self.assertIn("dim_0", df.columns)
        self.assertIn("dim_1023", df.columns)

    def test_phase11_feature_fusion(self):
        # Run feature fusion in mock mode
        test_fusion_args = [
            "--features-dir", str(self.features_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/feature_fusion.py"] + test_fusion_args):
            feature_fusion.main()
            
        patient_features = self.features_dir / "patient_features.csv"
        self.assertTrue(patient_features.exists())
        
        # Check shapes & columns
        df = pd.read_csv(patient_features)
        self.assertEqual(len(df), 3) # 3 mock patients
        
        # Check prefixes are correct
        self.assertIn("clin_age_at_diagnosis", df.columns)
        self.assertIn("rna_SFRP4", df.columns)
        self.assertIn("prot_SFRP4", df.columns)
        self.assertIn("mut_TP53", df.columns)
        self.assertIn("hist_tumor_stroma_ratio", df.columns)
        self.assertIn("uni_dim_0", df.columns)
        self.assertIn("uni_dim_1023", df.columns)

    def test_pipeline_orchestration(self):
        # Run run_pipeline.py with flags to run Phase 8, 9, 10, 11, 12, 13, 14, and 15
        test_pipeline_args = [
            "--run-feature-extraction",
            "--run-attention-mil",
            "--run-histology-features",
            "--run-feature-fusion",
            "--run-statistical-analysis",
            "--run-ml-prediction",
            "--run-explainability",
            "--run-external-validation",
            "--patches-dir", str(self.patches_dir),
            "--features-dir", str(self.features_dir),
            "--cohort-dir", str(self.cohort_dir),
            "--mock-embeddings",
            "--target-variable", "survival_status_class",
            "--mil-epochs", "2",
            "--output-dir", str(self.test_dir / "standardized_db"),
            "--analysis-dir", str(self.test_dir / "analysis"),
            "--cv-folds", "2"
        ]
        
        with patch("sys.argv", ["src/run_pipeline.py"] + test_pipeline_args):
            run_pipeline.main()

        # Verify outputs are generated
        feature_manifest_path = self.features_dir / "feature_manifest.csv"
        self.assertTrue(feature_manifest_path.exists())
        
        model_checkpoint = self.test_dir / "models" / "attention_mil.pt"
        self.assertTrue(model_checkpoint.exists())
        
        slide_embeddings = self.features_dir / "slide_embeddings.csv"
        self.assertTrue(slide_embeddings.exists())

        histology_vectors = self.features_dir / "histology_feature_vectors.csv"
        self.assertTrue(histology_vectors.exists())
        
        # Check histology columns
        df_hist = pd.read_csv(histology_vectors)
        self.assertEqual(len(df_hist), 3)
        self.assertIn("tumor_stroma_ratio", df_hist.columns)
        
        # Verify patient features csv
        patient_features = self.features_dir / "patient_features.csv"
        self.assertTrue(patient_features.exists())
        df_patient = pd.read_csv(patient_features)
        self.assertIn("clin_age_at_diagnosis", df_patient.columns)
        self.assertIn("rna_SFRP4", df_patient.columns)
        
        # Verify analysis outputs
        stats_csv = self.test_dir / "analysis" / "statistical_summary.csv"
        self.assertTrue(stats_csv.exists())
        
        ml_csv = self.test_dir / "analysis" / "ml_metrics_all.csv"
        self.assertTrue(ml_csv.exists())

        # Verify SHAP explainability outputs
        shap_summary = self.test_dir / "analysis" / "shap_summary_plot.png"
        shap_importance = self.test_dir / "analysis" / "shap_importance_plot.png"
        self.assertTrue(shap_summary.exists())
        self.assertTrue(shap_importance.exists())

        # Verify external validation outputs
        ext_val_csv = self.test_dir / "analysis" / "ml_external_validation_metrics_all.csv"
        self.assertTrue(ext_val_csv.exists())

    def test_phase12_statistical_analysis(self):
        # Generate mock features first
        test_fusion_args = [
            "--features-dir", str(self.features_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/feature_fusion.py"] + test_fusion_args):
            feature_fusion.main()

        # Run statistical analysis
        test_stats_args = [
            "--features-file", str(self.features_dir / "patient_features.csv"),
            "--output-dir", str(self.test_dir / "analysis")
        ]
        with patch("sys.argv", ["src/statistical_analysis.py"] + test_stats_args):
            statistical_analysis.main()

        # Check outputs
        summary_csv = self.test_dir / "analysis" / "statistical_summary.csv"
        self.assertTrue(summary_csv.exists())
        
        # Check heatmaps exist
        pearson_map = self.test_dir / "analysis" / "pearson_correlation_heatmap.png"
        spearman_map = self.test_dir / "analysis" / "spearman_correlation_heatmap.png"
        self.assertTrue(pearson_map.exists())
        self.assertTrue(spearman_map.exists())

    def test_phase13_ml_prediction(self):
        # Generate mock features first
        test_fusion_args = [
            "--features-dir", str(self.features_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/feature_fusion.py"] + test_fusion_args):
            feature_fusion.main()

        # Run ML prediction (with 2 folds for testing speed/robustness on small mock datasets)
        test_ml_args = [
            "--features-file", str(self.features_dir / "patient_features.csv"),
            "--output-dir", str(self.test_dir / "analysis"),
            "--cv-folds", "2",
            "--modalities", "all"
        ]
        with patch("sys.argv", ["src/ml_prediction.py"] + test_ml_args):
            ml_prediction.main()

        # Check outputs
        metrics_csv = self.test_dir / "analysis" / "ml_metrics_all.csv"
        self.assertTrue(metrics_csv.exists())
        
        roc_plot = self.test_dir / "analysis" / "xgboost_roc_all.png"
        pr_plot = self.test_dir / "analysis" / "xgboost_pr_all.png"
        imp_plot = self.test_dir / "analysis" / "xgboost_feature_importance_all.png"
        
        self.assertTrue(roc_plot.exists())
        self.assertTrue(pr_plot.exists())
        self.assertTrue(imp_plot.exists())

    def test_phase14_explainability(self):
        # Generate mock features first
        test_fusion_args = [
            "--features-dir", str(self.features_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/feature_fusion.py"] + test_fusion_args):
            feature_fusion.main()

        # Run explainability script
        test_explain_args = [
            "--features-file", str(self.features_dir / "patient_features.csv"),
            "--output-dir", str(self.test_dir / "analysis"),
            "--modalities", "all"
        ]
        with patch("sys.argv", ["src/explainability.py"] + test_explain_args):
            explainability.main()

        # Check outputs
        summary_plot = self.test_dir / "analysis" / "shap_summary_plot.png"
        importance_plot = self.test_dir / "analysis" / "shap_importance_plot.png"
        self.assertTrue(summary_plot.exists())
        self.assertTrue(importance_plot.exists())

    def test_phase15_external_validation(self):
        # Generate mock features first
        test_fusion_args = [
            "--features-dir", str(self.features_dir),
            "--output-dir", str(self.features_dir),
            "--mock"
        ]
        with patch("sys.argv", ["src/feature_fusion.py"] + test_fusion_args):
            feature_fusion.main()

        # Run external validation script
        test_val_args = [
            "--features-file", str(self.features_dir / "patient_features.csv"),
            "--output-dir", str(self.test_dir / "analysis"),
            "--modalities", "all"
        ]
        with patch("sys.argv", ["src/external_validation.py"] + test_val_args):
            external_validation.main()

        # Check outputs
        metrics_csv = self.test_dir / "analysis" / "ml_external_validation_metrics_all.csv"
        self.assertTrue(metrics_csv.exists())
        
        roc_plot = self.test_dir / "analysis" / "external_validation_roc_all.png"
        pr_plot = self.test_dir / "analysis" / "external_validation_pr_all.png"
        self.assertTrue(roc_plot.exists())
        self.assertTrue(pr_plot.exists())

if __name__ == "__main__":
    unittest.main()
