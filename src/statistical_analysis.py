import os
import logging
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, mannwhitneyu
from sklearn.decomposition import PCA

LOGGER = logging.getLogger("statistical_analysis")

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 12: Statistical Analysis (Correlations & Mann-Whitney U)")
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
        help="Directory to save statistical analysis outputs"
    )
    return parser.parse_args()

def run_statistical_analysis(features_file: Path, output_dir: Path) -> None:
    LOGGER.info("Starting Phase 12: Statistical Analysis...")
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
            # Fallback to whatever rna_* or SFRP4 column is available, otherwise error
            rna_cols = [c for c in df.columns if "SFRP4" in c]
            if rna_cols:
                target_col = rna_cols[0]
            else:
                raise ValueError("Could not find any SFRP4 column in features for statistical analysis.")

    LOGGER.info("Using target column: '%s' for statistical analysis", target_col)

    # Filter to patients who have target expression
    valid_df = df[df[target_col].notna()].copy()
    if len(valid_df) < 2:
        LOGGER.warning("Too few patients (%d) have valid target values. Cannot run robust statistical analysis. Exiting.", len(valid_df))
        return

    LOGGER.info("Patients with valid '%s': %d (out of %d)", target_col, len(valid_df), len(df))

    # 3. Create Median Split for High/Low Groups
    median_val = valid_df[target_col].median()
    valid_df["SFRP4_mrna_class"] = (valid_df[target_col] > median_val).astype(int)
    LOGGER.info("SFRP4 expression split: Threshold = %.4f | High Cohort: %d, Low Cohort: %d",
                median_val, (valid_df["SFRP4_mrna_class"] == 1).sum(), (valid_df["SFRP4_mrna_class"] == 0).sum())

    # 4. Identify Feature Subsets
    hist_cols = [c for c in valid_df.columns if c.startswith("hist_")]
    clin_cols = [c for c in valid_df.columns if c.startswith("clin_") and c not in ["clin_is_tnbc"]]
    uni_cols = [c for c in valid_df.columns if c.startswith("uni_")]
    prot_cols = [c for c in valid_df.columns if c.startswith("prot_")]

    LOGGER.info("Detected features for analysis:")
    LOGGER.info("  - Clinical continuous candidates: %s", [c for c in clin_cols if valid_df[c].dtype in [np.float64, np.int64]])
    LOGGER.info("  - Histology compartment/graph metrics: %d features", len(hist_cols))
    LOGGER.info("  - UNI Embedding dimensions: %d features", len(uni_cols))
    LOGGER.info("  - Protein counterparts: %d features", len(prot_cols))

    # Filter clinical columns to numeric only for correlations
    numeric_clin_cols = [c for c in clin_cols if valid_df[c].dtype in [np.float64, np.int64] and valid_df[c].nunique() > 1]
    
    # We will build a focused list of features to correlate
    core_features = hist_cols.copy()
    for col in ["clin_age", "clin_survival_months"]:
        if col in numeric_clin_cols:
            core_features.append(col)
            
    # Add protein counterpart if present
    protein_sfrp4 = "prot_SFRP4"
    if protein_sfrp4 in df.columns:
        core_features.append(protein_sfrp4)
    elif "prot_SFRP4" in valid_df.columns:
        core_features.append("prot_SFRP4")

    # For UNI embeddings, we run PCA on the valid_df subset to extract the first 3 Principal Components
    uni_pc_df = pd.DataFrame(index=valid_df.index)
    if len(uni_cols) > 0:
        try:
            # Impute NaNs in UNI embeddings for PCA (should be mostly filled if histology file existed, otherwise simple fill)
            uni_matrix = valid_df[uni_cols].fillna(0).values
            pca = PCA(n_components=min(3, len(uni_cols)))
            pca_feats = pca.fit_transform(uni_matrix)
            for i in range(pca_feats.shape[1]):
                col_name = f"uni_PC{i+1}"
                valid_df[col_name] = pca_feats[:, i]
                core_features.append(col_name)
            LOGGER.info("Computed PCA components on UNI embeddings for visualization: %s", [f"uni_PC{i+1}" for i in range(pca_feats.shape[1])])
        except Exception as e:
            LOGGER.warning("Could not compute PCA on UNI embeddings: %s", e)

    # 5. Compute Pearson and Spearman Correlations
    stats_records = []
    
    for feat in core_features:
        # Drop pairwise NaNs
        temp = valid_df[[target_col, feat]].dropna()
        if len(temp) < 2:
            continue
            
        try:
            p_coef, p_val = pearsonr(temp[target_col], temp[feat])
        except Exception:
            p_coef, p_val = np.nan, np.nan
            
        try:
            s_coef, s_val = spearmanr(temp[target_col], temp[feat])
        except Exception:
            s_coef, s_val = np.nan, np.nan
            
        # Mann-Whitney U test between High vs Low groups
        group_high = temp[temp.index.isin(valid_df[valid_df["SFRP4_mrna_class"] == 1].index)][feat]
        group_low = temp[temp.index.isin(valid_df[valid_df["SFRP4_mrna_class"] == 0].index)][feat]
        
        if len(group_high) >= 1 and len(group_low) >= 1:
            try:
                mwu_stat, mwu_pval = mannwhitneyu(group_high, group_low, alternative="two-sided")
            except Exception:
                mwu_stat, mwu_pval = np.nan, np.nan
        else:
            mwu_stat, mwu_pval = np.nan, np.nan
            
        stats_records.append({
            "Feature": feat,
            "Pearson_Coefficient": p_coef,
            "Pearson_Pvalue": p_val,
            "Spearman_Coefficient": s_coef,
            "Spearman_Pvalue": s_val,
            "MannWhitney_U": mwu_stat,
            "MannWhitney_Pvalue": mwu_pval
        })

    stats_summary_df = pd.DataFrame(stats_records)
    summary_path = output_dir / "statistical_summary.csv"
    stats_summary_df.to_csv(summary_path, index=False)
    LOGGER.info("Saved statistical summaries to %s", summary_path.resolve())

    # Log some key findings
    significant_features = stats_summary_df[stats_summary_df["MannWhitney_Pvalue"] < 0.05]
    LOGGER.info("Identified %d features with significant differences (p < 0.05) between High & Low SFRP4 groups.", len(significant_features))
    for _, row in significant_features.iterrows():
        LOGGER.info("  * Significant: %s | Mann-Whitney p = %.4f | Spearman R = %.3f", 
                    row["Feature"], row["MannWhitney_Pvalue"], row["Spearman_Coefficient"])

    # 6. Generate Plot Visualizations
    # A. Heatmaps
    if len(stats_summary_df) > 1:
        # Prepare correlation matrix among core features + target_col
        plot_features = [target_col] + [r["Feature"] for r in stats_records]
        
        # Pearson heatmap
        plt.figure(figsize=(10, 8))
        corr_matrix_pearson = valid_df[plot_features].corr(method="pearson")
        sns.heatmap(corr_matrix_pearson, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5, cbar_kws={"shrink": .8})
        plt.title("Pearson Correlation Heatmap (Selected Modality Features & SFRP4)")
        plt.tight_layout()
        plt_path = output_dir / "pearson_correlation_heatmap.png"
        plt.savefig(plt_path, dpi=300)
        plt.close()
        LOGGER.info("Saved Pearson correlation heatmap to %s", plt_path.resolve())

        # Spearman heatmap
        plt.figure(figsize=(10, 8))
        corr_matrix_spearman = valid_df[plot_features].corr(method="spearman")
        sns.heatmap(corr_matrix_spearman, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5, cbar_kws={"shrink": .8})
        plt.title("Spearman Rank Correlation Heatmap (Selected Modality Features & SFRP4)")
        plt.tight_layout()
        plt_path = output_dir / "spearman_correlation_heatmap.png"
        plt.savefig(plt_path, dpi=300)
        plt.close()
        LOGGER.info("Saved Spearman correlation heatmap to %s", plt_path.resolve())

    # B. Scatter Plots for Top Correlated
    # Find features with strongest Spearman correlation
    if not stats_summary_df.empty:
        non_target_summary = stats_summary_df[stats_summary_df["Feature"] != protein_sfrp4] if protein_sfrp4 in stats_summary_df["Feature"].values else stats_summary_df
        if not non_target_summary.empty:
            best_feat_row = non_target_summary.loc[non_target_summary["Spearman_Coefficient"].abs().idxmax()]
            best_feat = best_feat_row["Feature"]
            best_r = best_feat_row["Spearman_Coefficient"]
            
            plt.figure(figsize=(7, 6))
            temp_scatter = valid_df[[target_col, best_feat]].dropna()
            sns.regplot(data=temp_scatter, x=best_feat, y=target_col, scatter_kws={"alpha":0.6, "color":"darkblue"}, line_kws={"color":"red"})
            plt.title(f"Scatter Plot: {target_col} vs {best_feat}\n(Spearman R = {best_r:.3f})")
            plt.xlabel(best_feat)
            plt.ylabel(target_col)
            plt.tight_layout()
            scatter_path = output_dir / f"scatter_sfrp4_vs_{best_feat.replace(':', '_')}.png"
            plt.savefig(scatter_path, dpi=300)
            plt.close()
            LOGGER.info("Saved scatter plot to %s", scatter_path.resolve())

    # C. Scatter Plot: rna_SFRP4 vs prot_SFRP4 (if protein is present)
    if "prot_SFRP4" in valid_df.columns:
        prot_temp = valid_df[[target_col, "prot_SFRP4"]].dropna()
        if len(prot_temp) >= 10:
            plt.figure(figsize=(7, 6))
            sns.regplot(data=prot_temp, x="prot_SFRP4", y=target_col, scatter_kws={"alpha":0.6, "color":"purple"}, line_kws={"color":"orange"})
            r_val, _ = spearmanr(prot_temp["prot_SFRP4"], prot_temp[target_col])
            plt.title(f"Multi-Modal Target Validation\n{target_col} vs prot_SFRP4 (Spearman R = {r_val:.3f})")
            plt.xlabel("prot_SFRP4 (Protein Quantification)")
            plt.ylabel(f"{target_col} (mRNA Gene Expression)")
            plt.tight_layout()
            scatter_path = output_dir / "scatter_sfrp4_rna_vs_protein.png"
            plt.savefig(scatter_path, dpi=300)
            plt.close()
            LOGGER.info("Saved rna vs protein scatter plot to %s", scatter_path.resolve())

    # D. Violin / Boxplots for Significant Features
    # Create comparison plots for top 2 significant histology features
    sig_hist = stats_summary_df[
        (stats_summary_df["Feature"].isin(hist_cols)) & 
        (stats_summary_df["MannWhitney_Pvalue"] < 0.1)
    ].sort_values("MannWhitney_Pvalue")

    if sig_hist.empty:
        # Fallback to any histology features if none are strictly significant
        sig_hist = stats_summary_df[stats_summary_df["Feature"].isin(hist_cols)].head(2)

    for i, (_, row) in enumerate(sig_hist.head(2).iterrows()):
        feat = row["Feature"]
        p_val = row["MannWhitney_Pvalue"]
        
        plt.figure(figsize=(6, 5))
        sns.boxplot(
            data=valid_df, 
            x="SFRP4_mrna_class", 
            y=feat, 
            palette={0: "lightblue", 1: "salmon"},
            hue="SFRP4_mrna_class",
            legend=False
        )
        sns.stripplot(data=valid_df, x="SFRP4_mrna_class", y=feat, color="black", alpha=0.3, jitter=0.2)
        plt.title(f"Distribution comparison: {feat}\n(Mann-Whitney U p-val = {p_val:.4f})")
        plt.xticks([0, 1], ["Low SFRP4", "High SFRP4"])
        plt.xlabel("SFRP4 Cohort Group")
        plt.ylabel(feat)
        plt.tight_layout()
        box_path = output_dir / f"distribution_{feat}.png"
        plt.savefig(box_path, dpi=300)
        plt.close()
        LOGGER.info("Saved boxplot visualization to %s", box_path.resolve())

    LOGGER.info("PHASE 12 STATISTICAL ANALYSIS PIPELINE COMPLETE")

def main() -> None:
    configure_logging()
    args = parse_args()
    run_statistical_analysis(args.features_file, args.output_dir)

if __name__ == "__main__":
    main()
