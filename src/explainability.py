import os
import logging
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
import shap

LOGGER = logging.getLogger("explainability")

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 14: Explainability via SHAP")
    parser.add_argument(
        "--features-file",
        type=Path,
        default=Path("output/features/patient_features.csv"),
        help="Path to fused patient features CSV"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/analysis"),
        help="Directory to save SHAP explainability outputs"
    )
    parser.add_argument(
        "--modalities",
        type=str,
        default="all",
        help="Modalities to include in X: 'all', 'clinical+histology', etc."
    )
    return parser.parse_args()

def run_explainability(features_file: Path, output_dir: Path, modalities: str = "all") -> None:
    LOGGER.info("Starting Phase 14: Model Explainability (SHAP)...")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Fused Features
    if not features_file.exists():
        raise FileNotFoundError(f"Fused features file not found at {features_file}")
        
    df = pd.read_csv(features_file)
    LOGGER.info("Loaded patient feature table with shape: %s", df.shape)

    # Filter to ONLY TNBC patients who have WSI data (histology columns not null)
    if "clin_is_tnbc" in df.columns:
        df = df[df["clin_is_tnbc"].astype(str).str.lower().isin(["true", "1.0", "1"])].copy()
        LOGGER.info("Filtered to ONLY TNBC patients. Count: %d", len(df))
    else:
        LOGGER.warning("'clin_is_tnbc' column not found in patient features. Skipping TNBC cohort filter.")

    hist_cols_check = [c for c in df.columns if c.startswith("hist_")]
    if hist_cols_check:
        df = df[df[hist_cols_check[0]].notna()].copy()
        LOGGER.info("Filtered to patients with associated WSI data. Count: %d", len(df))
    else:
        LOGGER.warning("No histology ('hist_*') columns found. Skipping WSI association filter.")

    # 2. Target Definition
    target_col = "rna_SFRP4"
    if target_col not in df.columns:
        if "SFRP4" in df.columns:
            target_col = "SFRP4"
        else:
            rna_cols = [c for c in df.columns if "SFRP4" in c]
            if rna_cols:
                target_col = rna_cols[0]
            else:
                raise ValueError("Could not find any SFRP4 column in features for explainability target.")

    # Filter to patients who have target expression
    valid_df = df[df[target_col].notna()].copy()
    if len(valid_df) < 2:
        LOGGER.warning("Too few patients (%d) have valid target values. Cannot generate SHAP explanations. Exiting.", len(valid_df))
        return

    median_val = valid_df[target_col].median()
    y = (valid_df[target_col] > median_val).astype(int).values

    # 3. Feature Prep
    leak_cols = [c for c in valid_df.columns if "SFRP4" in c or c == "SFRP4_mrna_class"]
    drop_cols = ["patient_id", "slide_id"] + leak_cols
    X_raw = valid_df.drop(columns=[c for c in drop_cols if c in valid_df.columns])

    # Modality filter
    all_features = X_raw.columns.tolist()
    selected_features = []
    if modalities == "all":
        selected_features = all_features
    elif modalities == "clinical+histology":
        selected_features = [c for c in all_features if c.startswith("clin_") or c.startswith("hist_")]
    elif modalities == "histology+uni":
        selected_features = [c for c in all_features if c.startswith("hist_") or c.startswith("uni_")]
    elif modalities == "molecular_only":
        selected_features = [c for c in all_features if c.startswith("rna_") or c.startswith("prot_") or c.startswith("mut_")]
    else:
        mods = modalities.split(",")
        for m in mods:
            m = m.strip()
            selected_features.extend([c for c in all_features if c.startswith(f"{m}_") or m in c])

    if not selected_features:
        selected_features = all_features

    X_filtered = X_raw[selected_features].copy()

    # Encode categorical columns
    categorical_cols = X_filtered.select_dtypes(include=["object"]).columns.tolist()
    if categorical_cols:
        X_encoded = pd.get_dummies(X_filtered, columns=categorical_cols, drop_first=True)
    else:
        X_encoded = X_filtered.copy()

    # Drop all-NaN and constant columns
    nans_per_col = X_encoded.isna().sum()
    all_nan_cols = nans_per_col[nans_per_col == len(X_encoded)].index.tolist()
    if all_nan_cols:
         X_encoded = X_encoded.drop(columns=all_nan_cols)
    constant_cols = [c for c in X_encoded.columns if X_encoded[c].nunique(dropna=True) <= 1]
    if constant_cols:
        X_encoded = X_encoded.drop(columns=constant_cols)

    # Clean columns for XGBoost
    clean_cols = []
    for c in X_encoded.columns:
        c_str = str(c).replace("[", "_").replace("]", "_").replace("<", "_").replace(">", "_")
        clean_cols.append(c_str)
    X_encoded.columns = clean_cols

    LOGGER.info("Prepared feature matrix X shape for explainability: %s", X_encoded.shape)

    # 4. Train final XGBoost model
    LOGGER.info("Training final XGBoost model for SHAP calculations...")
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    model.fit(X_encoded.values, y)
    y_pred = model.predict(X_encoded.values)

    # 5. SHAP Calculations
    LOGGER.info("Computing SHAP values using TreeExplainer...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_encoded)

    # Note: For binary classification, TreeExplainer on XGBClassifier outputs values 
    # directly for the positive class (or shape [N, F] which corresponds to class 1).
    # If the output shap_values is a list (e.g. for multi-class or some setups), we extract positive class.
    # In shap >= 0.36.0, for binary models, shape is usually (N, F).
    LOGGER.info("SHAP values shape: %s", shap_values.shape)

    # 6. Generate Global Explanations
    # A. Summary Beeswarm Plot
    plt.figure(figsize=(10, 8))
    # We use shap.plots.beeswarm or shap.summary_plot
    shap.summary_plot(shap_values, X_encoded, max_display=20, show=False)
    plt.title("SHAP Summary Plot (Feature Attribution & Values)", fontsize=14, pad=15)
    plt.tight_layout()
    summary_path = output_dir / "shap_summary_plot.png"
    plt.savefig(summary_path, dpi=300)
    plt.close()
    LOGGER.info("Saved SHAP summary beeswarm plot to %s", summary_path.resolve())

    # B. Importance Bar Plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_encoded, plot_type="bar", max_display=20, show=False)
    plt.title("SHAP Feature Importance (Mean Absolute Attribution)", fontsize=14, pad=15)
    plt.tight_layout()
    importance_path = output_dir / "shap_importance_plot.png"
    plt.savefig(importance_path, dpi=300)
    plt.close()
    LOGGER.info("Saved SHAP importance bar plot to %s", importance_path.resolve())

    # 7. Generate Individual Explanations (Waterfall / Force Plots)
    # Find a correctly predicted High and Low patient index
    high_indices = np.where((y == 1) & (y_pred == 1))[0]
    low_indices = np.where((y == 0) & (y_pred == 0))[0]

    # Fallback to standard indices if no correct predictions exist (edge cases for tiny mock datasets)
    high_idx = high_indices[0] if len(high_indices) > 0 else (np.where(y == 1)[0][0] if len(np.where(y == 1)[0]) > 0 else 0)
    low_idx = low_indices[0] if len(low_indices) > 0 else (np.where(y == 0)[0][0] if len(np.where(y == 0)[0]) > 0 else 0)

    # A. Waterfall Plot for High Patient
    if len(X_encoded) > high_idx:
        try:
            plt.figure(figsize=(10, 7))
            # In shap >= 0.36.0, we pass an Explanations object slice to waterfall
            shap.plots.waterfall(shap_values[high_idx], max_display=15, show=False)
            plt.title(f"SHAP Waterfall explanation for Patient (High SFRP4 class, index {high_idx})", fontsize=12, pad=15)
            plt.tight_layout()
            waterfall_high_path = output_dir / "shap_waterfall_patient_high.png"
            plt.savefig(waterfall_high_path, dpi=300)
            plt.close()
            LOGGER.info("Saved SHAP waterfall plot (High class) to %s", waterfall_high_path.resolve())
        except Exception as e:
            LOGGER.warning("Could not generate waterfall plot for High patient: %s", e)

    # B. Waterfall Plot for Low Patient
    if len(X_encoded) > low_idx:
        try:
            plt.figure(figsize=(10, 7))
            shap.plots.waterfall(shap_values[low_idx], max_display=15, show=False)
            plt.title(f"SHAP Waterfall explanation for Patient (Low SFRP4 class, index {low_idx})", fontsize=12, pad=15)
            plt.tight_layout()
            waterfall_low_path = output_dir / "shap_waterfall_patient_low.png"
            plt.savefig(waterfall_low_path, dpi=300)
            plt.close()
            LOGGER.info("Saved SHAP waterfall plot (Low class) to %s", waterfall_low_path.resolve())
        except Exception as e:
            LOGGER.warning("Could not generate waterfall plot for Low patient: %s", e)

    # C. Force Plots (Interactive HTML and Static Image)
    # Generate force plot for the high patient
    if len(X_encoded) > high_idx:
        try:
            # We can generate a static force plot using matplotlib
            plt.figure(figsize=(12, 4))
            shap.force_plot(
                explainer.expected_value, 
                shap_values.values[high_idx], 
                X_encoded.iloc[high_idx], 
                matplotlib=True, 
                show=False
            )
            plt.tight_layout()
            force_img_path = output_dir / "shap_force_plot.png"
            plt.savefig(force_img_path, dpi=300)
            plt.close()
            LOGGER.info("Saved SHAP static force plot image to %s", force_img_path.resolve())

            # Save interactive HTML force plot
            html_path = output_dir / "shap_force_plot_patient.html"
            shap.save_html(
                str(html_path), 
                shap.force_plot(explainer.expected_value, shap_values.values[high_idx], X_encoded.iloc[high_idx])
            )
            LOGGER.info("Saved SHAP interactive HTML force plot to %s", html_path.resolve())
        except Exception as e:
            LOGGER.warning("Could not generate force plots: %s", e)

    LOGGER.info("PHASE 14 EXPLAINABILITY PIPELINE COMPLETE")

def main() -> None:
    configure_logging()
    args = parse_args()
    run_explainability(args.features_file, args.output_dir, args.modalities)

if __name__ == "__main__":
    main()
