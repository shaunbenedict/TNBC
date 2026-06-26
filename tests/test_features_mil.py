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
            {"patient_id": "PT-001", "survival_status": "LIVING"},
            {"patient_id": "PT-002", "survival_status": "DECEASED"},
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
        # Run run_pipeline.py with flags to run Phase 8, 9, 10, and 11
        test_pipeline_args = [
            "--run-feature-extraction",
            "--run-attention-mil",
            "--run-histology-features",
            "--run-feature-fusion",
            "--patches-dir", str(self.patches_dir),
            "--features-dir", str(self.features_dir),
            "--cohort-dir", str(self.cohort_dir),
            "--mock-embeddings",
            "--target-variable", "survival_status_class",
            "--mil-epochs", "2",
            "--output-dir", str(self.test_dir / "standardized_db")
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
        self.assertIn("prot_SFRP4", df_patient.columns)
        self.assertIn("mut_TP53", df_patient.columns)
        self.assertIn("hist_tumor_stroma_ratio", df_patient.columns)
        self.assertIn("uni_dim_0", df_patient.columns)
        self.assertIn("uni_dim_1023", df_patient.columns)

if __name__ == "__main__":
    unittest.main()
