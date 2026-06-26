import os
import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
import shutil
from unittest.mock import patch, MagicMock

# Add workspace to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import src.wsi_download_qc as wsi_download_qc

class TestWSIDownloadQC(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("tests/test_output")
        self.test_dir.mkdir(parents=True, exist_ok=True)
        
        self.cohort_dir = self.test_dir / "cohort_extraction"
        self.cohort_dir.mkdir(parents=True, exist_ok=True)
        
        self.db_dir = self.test_dir / "standardized_db"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        
        self.slides_dir = self.test_dir / "wsi"
        self.slides_dir.mkdir(parents=True, exist_ok=True)
        
        self.patches_dir = self.test_dir / "patches"
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Create a dummy cohort file
        self.cohort_file = self.cohort_dir / "tnbc_patient_ids.txt"
        with open(self.cohort_file, "w") as f:
            f.write("TCGA-AA-0001\nTCGA-AA-0002\n")
            
        # 2. Create a dummy patient database (SQLite)
        self.db_path = self.db_dir / "patient_database.db"
        import sqlite3
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DROP TABLE IF EXISTS wsi_metadata")
        cursor.execute("""
            CREATE TABLE wsi_metadata (
                patient_id TEXT,
                slide_id TEXT,
                file_name TEXT,
                sample_type TEXT,
                source_study TEXT
            )
        """)
        cursor.executemany("""
            INSERT INTO wsi_metadata VALUES (?, ?, ?, ?, ?)
        """, [
            ("TCGA-AA-0001", "uuid-0001", "TCGA-AA-0001.svs", "Primary Tumor", "TCGA-BRCA"),
            ("TCGA-AA-0002", "uuid-0002", "TCGA-AA-0002.svs", "Primary Tumor", "TCGA-BRCA"),
            ("TCGA-AA-0003", "uuid-0003", "TCGA-AA-0003.svs", "Primary Tumor", "TCGA-BRCA")
        ])
        conn.commit()
        conn.close()

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    @patch("src.wsi_download_qc.verify_slide_integrity")
    @patch("src.wsi_download_qc.download_gdc_file")
    @patch("src.wsi_download_qc.compute_quality_masks")
    @patch("src.wsi_download_qc.extract_quality_patches")
    def test_pipeline_flow(self, mock_extract, mock_qc, mock_download, mock_verify):
        # Configure mocks
        mock_verify.return_value = True
        
        def side_effect_download(file_id, out_path, position=0, *args, **kwargs):
            with open(out_path, "w") as f:
                f.write("dummy slide data")
            return out_path
        mock_download.side_effect = side_effect_download
        
        # Mock quality control masks
        mock_qc.return_value = (np.ones((100, 100), dtype=bool), 16.0, MagicMock())
        
        # Mock patch extraction to write some dummy patch files and masks
        def side_effect_extract(slide_path, out_dir, good_mask, D, *args, **kwargs):
            out_dir.mkdir(parents=True, exist_ok=True)
            patient_id = kwargs.get("patient_id", "TCGA-AA-0001")
            slide_id = kwargs.get("slide_id", "uuid-0001")
            tile_manifest_rows = kwargs.get("tile_manifest_rows", None)
            
            for i in range(5):
                x, y = i*10, i*10
                filename = f"{patient_id}_{slide_id}_x{x}_y{y}.png"
                with open(out_dir / filename, "w") as f:
                    f.write("dummy patch data")
                # Write a mock mask file as well
                mask_filename = f"{patient_id}_{slide_id}_x{x}_y{y}_mask.png"
                with open(out_dir / mask_filename, "w") as f:
                    f.write("dummy mask data")
                    
                if tile_manifest_rows is not None:
                    tile_manifest_rows.append({
                        "patient_id": patient_id,
                        "slide_id": slide_id,
                        "x": x,
                        "y": y,
                        "tumor_area": 100.0,
                        "stroma_area": 200.0,
                        "tumor_stroma_ratio": 100.0 / 300.0,
                        "tile_filename": filename,
                        "mask_filename": mask_filename
                    })
            return 5
        mock_extract.side_effect = side_effect_extract

        # Run script main logic with test arguments
        test_args = [
            "--cohort-dir", str(self.cohort_dir),
            "--db-dir", str(self.db_dir),
            "--slides-dir", str(self.slides_dir),
            "--patches-dir", str(self.patches_dir),
            "--max-downloads", "2",
            "--max-patches-per-slide", "10",
            "--blur-threshold", "100.0"
        ]
        
        with patch("sys.argv", ["src/wsi_download_qc.py"] + test_args):
            wsi_download_qc.main()
            
        # Check that files were created
        slide_manifest = self.slides_dir / "slide_manifest.csv"
        patch_manifest = self.patches_dir / "patch_manifest.csv"
        
        self.assertTrue(slide_manifest.exists(), "slide_manifest.csv was not created!")
        self.assertTrue(patch_manifest.exists(), "patch_manifest.csv was not created!")
        
        # Verify slide manifest contents
        slide_df = pd.read_csv(slide_manifest)
        self.assertEqual(len(slide_df), 2, "Expected 2 patient slides in manifest")
        self.assertListEqual(sorted(slide_df["patient_id"].tolist()), ["TCGA-AA-0001", "TCGA-AA-0002"])
        self.assertListEqual(sorted(slide_df["download_status"].tolist()), ["Downloaded", "Downloaded"])
        
        # Verify patch manifest contents
        patch_df = pd.read_csv(patch_manifest)
        self.assertEqual(len(patch_df), 2, "Expected 2 entries in patch manifest")
        self.assertListEqual(sorted(patch_df["patient_id"].tolist()), ["TCGA-AA-0001", "TCGA-AA-0002"])
        self.assertListEqual(patch_df["total_patches_extracted"].tolist(), [5, 5])
        
        # Verify tile manifest contents
        tile_manifest = self.patches_dir / "tile_manifest.csv"
        self.assertTrue(tile_manifest.exists(), "tile_manifest.csv was not created!")
        tile_df = pd.read_csv(tile_manifest)
        self.assertEqual(len(tile_df), 10, "Expected 10 total tiles in tile manifest")
        
        # Check dummy patches and masks exist
        patient_1_files = list((self.patches_dir / "TCGA-AA-0001").glob("*.png"))
        self.assertEqual(len(patient_1_files), 10, "Expected 5 patches and 5 masks (10 total files)")
        
        patient_1_patches = list((self.patches_dir / "TCGA-AA-0001").glob("*_mask.png"))
        self.assertEqual(len(patient_1_patches), 5, "Expected 5 mask files")

if __name__ == "__main__":
    unittest.main()
