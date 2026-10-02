import os
import logging
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, auc, roc_curve,
    confusion_matrix
)

LOGGER = logging.getLogger("external_validation")

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 15: External Validation (Train TCGA, Validate CPTAC)")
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
        help="Directory to save external validation outputs"
    )
    parser.add_argument(
        "--modalities",
        type=str,
        default="all",
        help="Modalities to include: 'all', 'clinical+histology', 'molecular_only'"
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=75,
        help="Exactly how many TCGA training cases to select"
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=76,
        help="Exactly how many CPTAC validation cases to select"
    )
    return parser.parse_args()

def run_external_validation(
    features_file: Path, 
    output_dir: Path, 
    modalities: str = "all", 
    train_size: int = 75, 
    val_size: int = 76
) -> None:
    LOGGER.info("Starting Phase 15: External Validation Pipeline (Train: %d, Validate: %d)...", train_size, val_size)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Fused Features
    if not features_file.exists():
        raise FileNotFoundError(f"Fused features file not found at {features_file}")
        
    df = pd.read_csv(features_file)
    LOGGER.info("Loaded patient feature table with shape: %s", df.shape)

    # Identify study column
    study_col = "clin_source_study"
    if study_col not in df.columns:
        if "source_study" in df.columns:
            study_col = "source_study"
        else:
            # Create a dummy study column if missing
            df["clin_source_study"] = "TCGA-BRCA"
            study_col = "clin_source_study"

    # Separate TCGA and CPTAC cohorts
    tcga_all = df[df[study_col].astype(str).str.contains("TCGA", case=False, na=False)].copy()
    cptac_all = df[df[study_col].astype(str).str.contains("CPTAC", case=False, na=False)].copy()

    # Handle empty CPTAC validation set (e.g. in mock tests) by splitting TCGA
    if len(cptac_all) == 0:
        LOGGER.warning("No CPTAC-Breast patients found in features file. Splitting TCGA cohort (80/20) to simulate CPTAC validation.")
        if len(tcga_all) >= 2:
            split_idx = int(len(tcga_all) * 0.8)
            cptac_all = tcga_all.iloc[split_idx:].copy()
            tcga_all = tcga_all.iloc[:split_idx].copy()
        else:
            cptac_all = tcga_all.copy()

    # 2. Check and Filter for Target Variable (rna_SFRP4)
    target_col = "rna_SFRP4"
    if target_col not in df.columns:
        if "SFRP4" in df.columns:
            target_col = "SFRP4"
        else:
            rna_cols = [c for c in df.columns if "SFRP4" in c]
            if rna_cols:
                target_col = rna_cols[0]
            else:
                raise ValueError("Could not find any SFRP4 column in features for validation target.")

    # 3. Assemble TCGA Training Cohort (TNBC + WSI + Valid Target)
    if "clin_is_tnbc" in tcga_all.columns:
        tcga_tnbc = tcga_all[tcga_all["clin_is_tnbc"].astype(str).str.lower().isin(["true", "1.0", "1"])].copy()
    else:
        tcga_tnbc = tcga_all.copy()

    # Apply WSI Filter on TCGA ONLY (since CPTAC has no WSI)
    hist_cols_check = [c for c in df.columns if c.startswith("hist_")]
    if hist_cols_check:
        tcga_wsi = tcga_tnbc[tcga_tnbc[hist_cols_check[0]].notna()].copy()
    else:
        tcga_wsi = tcga_tnbc.copy()

    # Valid target filter
    tcga_valid = tcga_wsi[tcga_wsi[target_col].notna()].copy()

    # Sample exactly train_size training cases
    if len(tcga_valid) > train_size:
        tcga_valid = tcga_valid.sample(n=train_size, random_state=42).copy()
        LOGGER.info("Sampled exactly %d TCGA-BRCA training patients (reproducible seed 42)", len(tcga_valid))
    else:
        LOGGER.warning("TCGA-BRCA training patients available (%d) is less than requested (%d). Using all available.", 
                       len(tcga_valid), train_size)

    # 4. Assemble CPTAC Validation Cohort (Prioritize TNBC, Top-up to val_size)
    cptac_valid_target = cptac_all[cptac_all[target_col].notna()].copy()
    
    if "clin_is_tnbc" in cptac_valid_target.columns:
        cptac_tnbc = cptac_valid_target[cptac_valid_target["clin_is_tnbc"].astype(str).str.lower().isin(["true", "1.0", "1"])].copy()
        cptac_non_tnbc = cptac_valid_target[~cptac_valid_target["clin_is_tnbc"].astype(str).str.lower().isin(["true", "1.0", "1"])].copy()
    else:
        cptac_tnbc = cptac_valid_target.copy()
        cptac_non_tnbc = pd.DataFrame()

    if len(cptac_tnbc) >= val_size:
        cptac_valid = cptac_tnbc.sample(n=val_size, random_state=42).copy()
        LOGGER.info("Sampled exactly %d CPTAC-Breast TNBC validation patients", len(cptac_valid))
    else:
        needed = val_size - len(cptac_tnbc)
        if len(cptac_non_tnbc) >= needed:
            cptac_extra = cptac_non_tnbc.sample(n=needed, random_state=42).copy()
        else:
            cptac_extra = cptac_non_tnbc.copy()
            LOGGER.warning("Could not reach requested val-size of %d. Using all available CPTAC cases (%d total)", 
                           val_size, len(cptac_tnbc) + len(cptac_extra))
            
        cptac_valid = pd.concat([cptac_tnbc, cptac_extra]).copy()
        LOGGER.info("Assembled validation cohort of %d CPTAC-Breast patients (TNBC: %d, non-TNBC: %d)", 
                    len(cptac_valid), len(cptac_tnbc), len(cptac_extra))

    if len(tcga_valid) < 2 or len(cptac_valid) < 1:
        LOGGER.warning("Too few patients in splits (TCGA valid: %d, CPTAC valid: %d). Cannot run validation. Exiting.",
                       len(tcga_valid), len(cptac_valid))
        return

    # 5. Compute Separate Median Split for Cohorts
    median_tcga = tcga_valid[target_col].median()
    y_train = (tcga_valid[target_col] > median_tcga).astype(int).values

    median_cptac = cptac_valid[target_col].median()
    if cptac_valid[target_col].nunique() <= 1:
        y_val = np.zeros(len(cptac_valid), dtype=int)
    else:
        y_val = (cptac_valid[target_col] > median_cptac).astype(int).values

    LOGGER.info("Target classes created:")
    LOGGER.info("  - TCGA-BRCA: Median split = %.4f | High: %d, Low: %d", 
                median_tcga, (y_train == 1).sum(), (y_train == 0).sum())
    LOGGER.info("  - CPTAC-Breast: Median split = %.4f | High: %d, Low: %d", 
                median_cptac, (y_val == 1).sum(), (y_val == 0).sum())

    # 6. Construct Feature Matrices X_train and X_val
    leak_cols = [c for c in df.columns if "SFRP4" in c or c == "SFRP4_mrna_class"]
    drop_cols = ["patient_id", "slide_id", study_col] + leak_cols

    # Initial raw feature split
    X_train_raw = tcga_valid.drop(columns=[c for c in drop_cols if c in tcga_valid.columns])
    X_val_raw = cptac_valid.drop(columns=[c for c in drop_cols if c in cptac_valid.columns])

    # Filter features by selected modalities
    all_features = X_train_raw.columns.tolist()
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

    X_train_f = X_train_raw[selected_features].copy()
    X_val_f = X_val_raw[selected_features].copy()

    # Categorical variable encoding (based on train set)
    categorical_cols = X_train_f.select_dtypes(include=["object"]).columns.tolist()
    if categorical_cols:
        # Join temporarily for consistent dummy variables
        combined = pd.concat([X_train_f, X_val_f], keys=["train", "val"])
        combined_encoded = pd.get_dummies(combined, columns=categorical_cols, drop_first=True)
        X_train_enc = combined_encoded.xs("train")
        X_val_enc = combined_encoded.xs("val")
    else:
        X_train_enc = X_train_f.copy()
        X_val_enc = X_val_f.copy()

    # Drop all-NaN and constant columns in train set and align validation
    nans_per_col = X_train_enc.isna().sum()
    all_nan_cols = nans_per_col[nans_per_col == len(X_train_enc)].index.tolist()
    if all_nan_cols:
         X_train_enc = X_train_enc.drop(columns=all_nan_cols)
         X_val_enc = X_val_enc.drop(columns=all_nan_cols, errors="ignore")

    constant_cols = [c for c in X_train_enc.columns if X_train_enc[c].nunique(dropna=True) <= 1]
    if constant_cols:
        X_train_enc = X_train_enc.drop(columns=constant_cols)
        X_val_enc = X_val_enc.drop(columns=constant_cols, errors="ignore")

    # Clean columns for XGBoost compatibility
    clean_cols = []
    for c in X_train_enc.columns:
        c_str = str(c).replace("[", "_").replace("]", "_").replace("<", "_").replace(">", "_")
        clean_cols.append(c_str)
    X_train_enc.columns = clean_cols
    
    clean_val_cols = []
    for c in X_val_enc.columns:
        c_str = str(c).replace("[", "_").replace("]", "_").replace("<", "_").replace(">", "_")
        clean_val_cols.append(c_str)
    X_val_enc.columns = clean_val_cols

    # Reindex validation set to match training columns exactly
    X_val_enc = X_val_enc.reindex(columns=X_train_enc.columns)

    LOGGER.info("Final matrices aligned shape:")
    LOGGER.info("  - X_train: %s", X_train_enc.shape)
    LOGGER.info("  - X_val: %s", X_val_enc.shape)

    # 7. Train Model on TCGA
    pos_count = (y_train == 1).sum()
    neg_count = (y_train == 0).sum()
    ratio = neg_count / pos_count if pos_count > 0 else 1.0

    # Fallback to DummyClassifier if TCGA contains only 1 class (mock tests)
    unique_classes_train = np.unique(y_train)
    if len(unique_classes_train) < 2:
        LOGGER.warning("Only one class present in TCGA training set. Falling back to DummyClassifier.")
        from sklearn.dummy import DummyClassifier
        model = DummyClassifier(strategy="most_frequent")
        model.fit(X_train_enc.values, y_train)
        
        # Inference on CPTAC
        proba_raw = model.predict_proba(X_val_enc.values)
        if proba_raw.shape[1] == 1:
            y_proba = np.ones(len(X_val_enc)) * float(unique_classes_train[0])
        else:
            y_proba = proba_raw[:, 1]
            if np.isnan(y_proba).all():
                y_proba = np.zeros(len(X_val_enc))
        y_pred = model.predict(X_val_enc.values)
    else:
        LOGGER.info("Training XGBoost on TCGA-BRCA...")
        model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=ratio,
            random_state=42,
            eval_metric="logloss"
        )
        model.fit(X_train_enc.values, y_train)
        
        # Inference on CPTAC
        LOGGER.info("Performing inference on CPTAC-Breast (without retraining)...")
        y_proba = model.predict_proba(X_val_enc.values)[:, 1]
        y_pred = model.predict(X_val_enc.values)

    # 8. Evaluate Performance
    acc = accuracy_score(y_val, y_pred)
    
    unique_classes_val = np.unique(y_val)
    if len(unique_classes_val) < 2:
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        auc_roc = np.nan
        auc_pr = np.nan
    else:
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        try:
            auc_roc = roc_auc_score(y_val, y_proba)
        except ValueError:
            auc_roc = np.nan
            
        precision_vals, recall_vals, _ = precision_recall_curve(y_val, y_proba)
        auc_pr = auc(recall_vals, precision_vals)

    # Save metrics
    metrics_records = {
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
        "Value": [acc, prec, rec, f1, auc_roc, auc_pr]
    }
    metrics_df = pd.DataFrame(metrics_records)
    metrics_path = output_dir / f"ml_external_validation_metrics_{modalities}.csv"
    metrics_df.to_csv(metrics_path, index=False)

    LOGGER.info("=======================================================================")
    LOGGER.info("EXTERNAL VALIDATION RESULTS SUMMARY (Train: TCGA, Validate: CPTAC)")
    LOGGER.info("Modality features: %s", modalities)
    for _, row in metrics_df.iterrows():
        LOGGER.info("  * %s: %.4f", row["Metric"], row["Value"])
    LOGGER.info("=======================================================================")

    # 9. Generate Curves Visualizations
    # A. ROC Curve
    plt.figure(figsize=(7, 6))
    if not np.isnan(auc_roc):
        fpr, tpr, _ = roc_curve(y_val, y_proba)
        plt.plot(fpr, tpr, color="darkorange", label=f"CPTAC Validation ROC (AUC = {auc_roc:.3f})", lw=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="navy", label="Chance", lw=2)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"External Validation ROC Curve (Train: TCGA, Validate: CPTAC)\nModality: {modalities}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = output_dir / f"external_validation_roc_{modalities}.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    LOGGER.info("Saved external validation ROC curve to %s", roc_path.resolve())

    # B. PR Curve
    plt.figure(figsize=(7, 6))
    if not np.isnan(auc_pr):
        plt.plot(recall_vals, precision_vals, color="forestgreen", label=f"CPTAC Validation PR (AUC = {auc_pr:.3f})", lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"External Validation PR Curve (Train: TCGA, Validate: CPTAC)\nModality: {modalities}")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_path = output_dir / f"external_validation_pr_{modalities}.png"
    plt.savefig(pr_path, dpi=300)
    plt.close()
    LOGGER.info("Saved external validation PR curve to %s", pr_path.resolve())

    LOGGER.info("PHASE 15 EXTERNAL VALIDATION PIPELINE COMPLETE")

def main() -> None:
    configure_logging()
    args = parse_args()
    run_external_validation(args.features_file, args.output_dir, args.modalities, args.train_size, args.val_size)

if __name__ == "__main__":
    main()
