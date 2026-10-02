import os
import logging
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, auc, roc_curve,
    confusion_matrix, classification_report
)

LOGGER = logging.getLogger("ml_prediction")

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 13: Machine Learning (SFRP4 Prediction via XGBoost)")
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
        help="Directory to save machine learning outputs"
    )
    parser.add_argument(
        "--modalities",
        type=str,
        default="all",
        help="Modalities to include in X: 'all', 'clinical+histology', 'histology+uni', 'molecular_only'"
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds"
    )
    return parser.parse_args()

def run_ml_prediction(features_file: Path, output_dir: Path, modalities: str = "all", cv_folds: int = 5) -> None:
    LOGGER.info("Starting Phase 13: Machine Learning Prediction Pipeline...")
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

    # 2. Check and Filter for Target Variable (rna_SFRP4)
    target_col = "rna_SFRP4"
    if target_col not in df.columns:
        # Check if there is an un-prefixed version
        if "SFRP4" in df.columns:
            target_col = "SFRP4"
        else:
            rna_cols = [c for c in df.columns if "SFRP4" in c]
            if rna_cols:
                target_col = rna_cols[0]
            else:
                raise ValueError("Could not find any SFRP4 column in features for machine learning target.")

    LOGGER.info("Using target column: '%s'", target_col)

    # Filter to patients who have target expression
    valid_df = df[df[target_col].notna()].copy()
    if len(valid_df) < 2:
        LOGGER.warning("Too few patients (%d) have valid target values. Cannot train robust XGBoost model. Exiting.", len(valid_df))
        return

    LOGGER.info("Patients with valid target for training: %d (out of %d)", len(valid_df), len(df))

    # 3. Create Binary Target Label (High vs Low split on median)
    median_val = valid_df[target_col].median()
    y = (valid_df[target_col] > median_val).astype(int).values
    
    # 4. Construct Input Feature Matrix X
    # Drop target column and leak-prone columns (anything containing SFRP4 to avoid leakage)
    leak_cols = [c for c in valid_df.columns if "SFRP4" in c or c == "SFRP4_mrna_class"]
    drop_cols = ["patient_id", "slide_id"] + leak_cols
    
    # Initial raw feature set
    X_raw = valid_df.drop(columns=[c for c in drop_cols if c in valid_df.columns])
    
    # Filter features by selected modalities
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
        # Custom modal selection (e.g. comma separated)
        mods = modalities.split(",")
        for m in mods:
            m = m.strip()
            selected_features.extend([c for c in all_features if c.startswith(f"{m}_") or m in c])

    if not selected_features:
        LOGGER.warning("No features match modality selector '%s'. Falling back to all features.", modalities)
        selected_features = all_features

    X_filtered = X_raw[selected_features].copy()
    LOGGER.info("Filtered features by modality '%s'. Candidate count: %d", modalities, X_filtered.shape[1])

    # Categorical variable encoding (e.g., clin_gender, clin_source_study)
    categorical_cols = X_filtered.select_dtypes(include=["object"]).columns.tolist()
    if categorical_cols:
        LOGGER.info("Encoding categorical columns: %s", categorical_cols)
        # Use pandas dummy encoding
        X_encoded = pd.get_dummies(X_filtered, columns=categorical_cols, drop_first=True)
    else:
        X_encoded = X_filtered.copy()

    # Drop constant features and all-NaN features
    # Since pandas 3.0, numeric_only=True may be needed or we handle it row-wise. 
    # Let's drop columns that are completely missing
    nans_per_col = X_encoded.isna().sum()
    all_nan_cols = nans_per_col[nans_per_col == len(X_encoded)].index.tolist()
    if all_nan_cols:
         X_encoded = X_encoded.drop(columns=all_nan_cols)
         LOGGER.info("Dropped %d features that were 100%% missing.", len(all_nan_cols))

    # Drop constant columns (0 variance)
    constant_cols = [c for c in X_encoded.columns if X_encoded[c].nunique(dropna=True) <= 1]
    if constant_cols:
        X_encoded = X_encoded.drop(columns=constant_cols)
        LOGGER.info("Dropped %d constant features with zero variance.", len(constant_cols))

    # Ensure all column names are strings and clean up character sets for XGBoost compatibility
    # XGBoost can complain if column names contain [, ], or <
    clean_cols = []
    for c in X_encoded.columns:
        c_str = str(c).replace("[", "_").replace("]", "_").replace("<", "_").replace(">", "_")
        clean_cols.append(c_str)
    X_encoded.columns = clean_cols

    LOGGER.info("Final processed feature matrix X shape: %s", X_encoded.shape)

    X_arr = X_encoded.values

    # 5. Cross-Validation Loop
    # Adjust cv_folds dynamically based on class sizes
    pos_count = (y == 1).sum()
    neg_count = (y == 0).sum()
    min_class_size = min(pos_count, neg_count)
    
    if min_class_size < 2:
        LOGGER.warning("Class size is too small (min class size: %d). Falling back to standard KFold.", min_class_size)
        from sklearn.model_selection import KFold
        cv_folds = min(cv_folds, len(y))
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_splitter = cv.split(X_arr)
    else:
        cv_folds = min(cv_folds, min_class_size)
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_splitter = cv.split(X_arr, y)
    
    cv_metrics = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "roc_auc": [],
        "pr_auc": []
    }

    tprs = []
    mean_fpr = np.linspace(0, 1, 100)
    
    y_real_all = []
    y_proba_all = []
    
    
    LOGGER.info("Running %d-Fold Cross-Validation...", cv_folds)
    for fold, (train_idx, val_idx) in enumerate(cv_splitter):
        X_train, y_train = X_arr[train_idx], y[train_idx]
        X_val, y_val = X_arr[val_idx], y[val_idx]
        
        # Check if we have both classes in y_train
        unique_classes = np.unique(y_train)
        if len(unique_classes) < 2:
            LOGGER.warning("  Fold %d: Only one class present in training fold (%s). Falling back to DummyClassifier.", 
                           fold + 1, str(unique_classes))
            from sklearn.dummy import DummyClassifier
            model = DummyClassifier(strategy="most_frequent")
            model.fit(X_train, y_train)
            
            # Predict probabilities
            proba_raw = model.predict_proba(X_val)
            if proba_raw.shape[1] == 1:
                y_proba = np.ones(len(X_val)) * float(unique_classes[0])
            else:
                y_proba = proba_raw[:, 1]
            y_pred = model.predict(X_val)
        else:
            # Initialize XGBoost
            pos_count = (y_train == 1).sum()
            neg_count = (y_train == 0).sum()
            ratio = neg_count / pos_count if pos_count > 0 else 1.0
            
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
            model.fit(X_train, y_train)
            y_proba = model.predict_proba(X_val)[:, 1]
            y_pred = model.predict(X_val)
        
        # Save predictions for pooled evaluation
        y_real_all.extend(y_val)
        y_proba_all.extend(y_proba)
        
        # Metrics
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        try:
            auc_roc = roc_auc_score(y_val, y_proba)
        except ValueError:
            auc_roc = np.nan
            
        precision_vals, recall_vals, _ = precision_recall_curve(y_val, y_proba)
        auc_pr = auc(recall_vals, precision_vals)
        
        cv_metrics["accuracy"].append(acc)
        cv_metrics["precision"].append(prec)
        cv_metrics["recall"].append(rec)
        cv_metrics["f1"].append(f1)
        cv_metrics["roc_auc"].append(auc_roc)
        cv_metrics["pr_auc"].append(auc_pr)
        
        # Interpolate ROC curve for plotting average ROC later
        fpr, tpr, _ = roc_curve(y_val, y_proba)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        
        LOGGER.info("  Fold %d: Accuracy=%.3f, Precision=%.3f, Recall=%.3f, F1=%.3f, ROC-AUC=%.3f, PR-AUC=%.3f",
                    fold + 1, acc, prec, rec, f1, auc_roc, auc_pr)

    # 6. Save Overall Performance Metrics
    metrics_summary = {
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
        "Mean": [
            np.nanmean(cv_metrics["accuracy"]),
            np.nanmean(cv_metrics["precision"]),
            np.nanmean(cv_metrics["recall"]),
            np.nanmean(cv_metrics["f1"]),
            np.nanmean(cv_metrics["roc_auc"]),
            np.nanmean(cv_metrics["pr_auc"])
        ],
        "Std": [
            np.nanstd(cv_metrics["accuracy"]),
            np.nanstd(cv_metrics["precision"]),
            np.nanstd(cv_metrics["recall"]),
            np.nanstd(cv_metrics["f1"]),
            np.nanstd(cv_metrics["roc_auc"]),
            np.nanstd(cv_metrics["pr_auc"])
        ]
    }
    
    metrics_df = pd.DataFrame(metrics_summary)
    metrics_path = output_dir / f"ml_metrics_{modalities}.csv"
    metrics_df.to_csv(metrics_path, index=False)
    
    LOGGER.info("=======================================================================")
    LOGGER.info("CROSS-VALIDATION RESULTS SUMMARY (%s modalities)", modalities)
    for _, row in metrics_df.iterrows():
        LOGGER.info("  * %s: %.3f ± %.3f", row["Metric"], row["Mean"], row["Std"])
    LOGGER.info("=======================================================================")

    # 7. Generate Visualizations
    y_real_all = np.array(y_real_all)
    y_proba_all = np.array(y_proba_all)
    
    # A. ROC Curve (folds and mean)
    plt.figure(figsize=(7, 6))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    std_auc = np.std(cv_metrics["roc_auc"])
    
    plt.plot(mean_fpr, mean_tpr, color="b", label=f"Mean ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})", lw=2, alpha=.8)
    plt.plot([0, 1], [0, 1], linestyle="--", lw=2, color="r", label="Chance", alpha=.8)
    
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Receiver Operating Characteristic (ROC) Curve\nTarget: Predict High vs Low SFRP4 ({modalities} features)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = output_dir / f"xgboost_roc_{modalities}.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    LOGGER.info("Saved ROC curve to %s", roc_path.resolve())

    # B. Precision-Recall Curve
    plt.figure(figsize=(7, 6))
    precision_all, recall_all, _ = precision_recall_curve(y_real_all, y_proba_all)
    pr_auc_pooled = auc(recall_all, precision_all)
    
    plt.plot(recall_all, precision_all, color="green", label=f"Pooled PR Curve (AUC = {pr_auc_pooled:.2f})", lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall (PR) Curve\nTarget: Predict High vs Low SFRP4 ({modalities} features)")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_path = output_dir / f"xgboost_pr_{modalities}.png"
    plt.savefig(pr_path, dpi=300)
    plt.close()
    LOGGER.info("Saved PR curve to %s", pr_path.resolve())

    # 8. Feature Importances (Train on full dataset)
    LOGGER.info("Training final model on full dataset to calculate feature importances...")
    final_model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    final_model.fit(X_encoded.values, y)
    
    importances = final_model.feature_importances_
    feat_imp = pd.Series(importances, index=X_encoded.columns).sort_values(ascending=False)
    
    imp_path = output_dir / f"xgboost_importances_{modalities}.csv"
    feat_imp.to_frame("Importance").reset_index(names="Feature").to_csv(imp_path, index=False)
    LOGGER.info("Saved feature importances table to %s", imp_path.resolve())
    
    # Plot top 20 features
    plt.figure(figsize=(10, 8))
    top_n = min(20, len(feat_imp))
    sns.barplot(x=feat_imp.head(top_n).values, y=feat_imp.head(top_n).index, palette="viridis", hue=feat_imp.head(top_n).index, legend=False)
    plt.xlabel("Relative Feature Importance (MDI / Gain)")
    plt.title(f"Top {top_n} Predictive Features for High SFRP4\nModel: XGBoost Classifier ({modalities} features)")
    plt.tight_layout()
    imp_plot_path = output_dir / f"xgboost_feature_importance_{modalities}.png"
    plt.savefig(imp_plot_path, dpi=300)
    plt.close()
    LOGGER.info("Saved feature importance bar plot to %s", imp_plot_path.resolve())

    # Log top 10 features
    LOGGER.info("Top 10 most predictive features:")
    for rank, (feat, imp) in enumerate(feat_imp.head(10).items()):
        LOGGER.info("  %d. %s (score = %.4f)", rank + 1, feat, imp)
        
    LOGGER.info("PHASE 13 MACHINE LEARNING PIPELINE COMPLETE")

def main() -> None:
    configure_logging()
    args = parse_args()
    run_ml_prediction(args.features_file, args.output_dir, args.modalities, args.cv_folds)

if __name__ == "__main__":
    main()
