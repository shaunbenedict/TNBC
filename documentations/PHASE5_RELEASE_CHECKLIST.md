# Phase 5 Release Gate Checklist

**Project**: TNBC–sFRP4 Computational Pathology Research Pipeline  
**Phase**: 5.2 Release Gate Verification  
**Date**: October 17, 2026  
**Auditor**: Independent Computational Pathology & Biostatistics Subagent  
**Release Decision**: **CONDITIONAL PASS ACCEPTED — CLEARED FOR PHASE 6**  

---

## 1. Audit Condition Verification Matrix

| Condition ID | Audit Condition Requirement | Implementation Action | Verified Artifact Evidence | Release Status |
| :--- | :--- | :--- | :--- | :---: |
| **COND-01** | **Replace Unsupported CAF Terminology**<br>Replace all CAF-specific claims with peritumoral stromal/connective-tissue terminology. Preserve internal column names if needed. | Preserved column `peritumoral_caf_barrier_density` in code; documented as peritumoral stromal/connective-tissue density (<50 µm margin, HoVer-Net Class 2). Updated all docstrings, explanations, defense handbook, and execution reports. | • [src/phase5_heterogeneity_validator.py:L91-101](file:///c:/Users/sshau/Documents/TNBC/src/phase5_heterogeneity_validator.py#L91-L101)<br>• [documentations/PHASE5_EXPLANATION.md:L73](file:///c:/Users/sshau/Documents/TNBC/documentations/PHASE5_EXPLANATION.md#L73)<br>• [documentations/reports/PHASE5_EXECUTION_REPORT.md:L45](file:///c:/Users/sshau/Documents/TNBC/documentations/reports/PHASE5_EXECUTION_REPORT.md#L45)<br>• [documentations/DEFENSE_HANDBOOK.md:L115](file:///c:/Users/sshau/Documents/TNBC/documentations/DEFENSE_HANDBOOK.md#L115) | **PASSED** |
| **COND-02** | **Correct Cluster Stability Metric**<br>Replace pairwise Jaccard claims with consensus-matrix peer co-clustering probability. | Corrected mathematical formula and descriptions to peer consensus probability: $\text{Stability}_i = \frac{1}{\|C(i)\| - 1} \sum_{j \in C(i), j \neq i} \mathcal{M}(i, j)$ across 1,000 bootstrap iterations ($80\%$ subsampling). Verified numerical reproduction of 0.8385. | • [src/phase5_heterogeneity_validator.py:L280-295](file:///c:/Users/sshau/Documents/TNBC/src/phase5_heterogeneity_validator.py#L280-L295)<br>• [documentations/PHASE5_EXPLANATION.md:L166-172](file:///c:/Users/sshau/Documents/TNBC/documentations/PHASE5_EXPLANATION.md#L166-L172)<br>• [output/phase5_validation/phase5_execution_summary.json](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/phase5_execution_summary.json) | **PASSED** |
| **COND-03** | **Standardize Cohort Accounting**<br>Standardize current canonical flow ($N=673 \to 503 \to 455 \to 336 \to 263$). Retain earlier run ($447/254$) as historical reference. | Formalized cohort-flow accounting in all documentation, code docstrings, and summary JSON. Canonical: 673 total $\to$ 503 matched expression $\to$ 455 high-confidence calls (48 ambiguous excluded) $\to$ 263 high-confidence C1 vs C2 ($150+113$) $\to$ 296 full cohort C1 vs C2 $\to$ 336 sFRP4 tertiles ($168+168$). | • [output/phase5_validation/phase5_execution_summary.json:L71-82](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/phase5_execution_summary.json#L71-L82)<br>• [documentations/PHASE5_EXPLANATION.md:L81](file:///c:/Users/sshau/Documents/TNBC/documentations/PHASE5_EXPLANATION.md#L81)<br>• [documentations/reports/PHASE5_EXECUTION_REPORT.md:L82-88](file:///c:/Users/sshau/Documents/TNBC/documentations/reports/PHASE5_EXECUTION_REPORT.md#L82-L88)<br>• [documentations/DEFENSE_HANDBOOK.md:L127](file:///c:/Users/sshau/Documents/TNBC/documentations/DEFENSE_HANDBOOK.md#L127) | **PASSED** |
| **COND-04** | **Acknowledge Fixed Discovery Taxonomy in CV**<br>State that labels come from a fixed discovery taxonomy; do not claim end-to-end inductive validation. | Reframed surrogate 5-fold CV as evaluating mapping fidelity to a fixed discovery cohort taxonomy ($N=109$). Preserved inner-fold percentile ranking (`stats.percentileofscore`) and model fitting. Preserved Task B independent spatial task (AUC 0.618, F1 0.325/0.375). | • [src/phase5_heterogeneity_validator.py:L1068-1075](file:///c:/Users/sshau/Documents/TNBC/src/phase5_heterogeneity_validator.py#L1068-L1075)<br>• [documentations/PHASE5_EXPLANATION.md:L76-80](file:///c:/Users/sshau/Documents/TNBC/documentations/PHASE5_EXPLANATION.md#L76-L80)<br>• [documentations/reports/PHASE5_EXECUTION_REPORT.md:L52-54](file:///c:/Users/sshau/Documents/TNBC/documentations/reports/PHASE5_EXECUTION_REPORT.md#L52-L54) | **PASSED** |
| **COND-05** | **Fix Duplicate Figure Filename**<br>Ensure each figure file represents its actual metric without filename collision. | Separated `surrogate_classifier_benchmarks.png` (benchmark bar chart comparing Macro AUC, F1, Balanced Acc across models) from `surrogate_classifier_roc_cv.png` (genuine multi-class One-vs-Rest ROC curve with individual class AUCs and chance line). | • [output/phase5_validation/figures/surrogate_classifier_benchmarks.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/surrogate_classifier_benchmarks.png) (234 KB)<br>• [output/phase5_validation/figures/surrogate_classifier_roc_cv.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/surrogate_classifier_roc_cv.png) (350 KB) | **PASSED** |
| **COND-06** | **Pipeline Re-Execution & Output Verification**<br>Re-run pipeline with fixed seeds and verify table/figure/documentation agreement. | Re-executed [src/phase5_heterogeneity_validator.py](file:///c:/Users/sshau/Documents/TNBC/src/phase5_heterogeneity_validator.py) with seed 42. Generated all 10 publication figures, 6 tables, and execution summary JSON cleanly with 0 errors. Verified KM and Forest plot titles/annotations match exact variables. | • [output/phase5_validation/phase5_execution_summary.json](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/phase5_execution_summary.json)<br>• [output/phase5_validation/tables/survival_endpoints_summary.csv](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/tables/survival_endpoints_summary.csv)<br>• [output/phase5_validation/tables/multivariable_cox_models.csv](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/tables/multivariable_cox_models.csv) | **PASSED** |

---

## 2. Cohort Accounting Reconciliation Sign-Off

```
METABRIC Total TNBC Cohort: N = 673
  └── Missing Expression Excluded: N = 170
Matched Microarray Expression Cohort: N = 503
  ├── sFRP4 Tertile Survival Analysis: N = 336 (168 High vs. 168 Low; 167 Mid excluded)
  └── PAM Surrogate Subtype Projection:
        ├── Ambiguous Boundary Cases Excluded (H > 0.85 or max P < 0.50): N = 48 (9.5%)
        └── Canonical High-Confidence Subtype Assignments: N = 455 (90.5%)
              ├── Cluster 3 (Proliferative-Basal): N = 192 (42.2%)
              ├── Cluster 1 (Desmoplastic-Excluded): N = 150 (33.0%)
              └── Cluster 2 (Immunogenic-Inflamed): N = 113 (24.8%)
                    └── High-Confidence C1 vs. C2 Comparison: N = 263 (150 C1 + 113 C2)
  └── Full Matched C1 vs. C2 (including 33 ambiguous C1/C2): N = 296 (167 C1 + 129 C2)
  └── Historical Preliminary Run (pre-spatial boundary recalibration): N = 447 (C1 vs C2 N = 254)
```

---

## 3. Explicitly Accepted Study Limitations

The following methodological limitations are permanently recorded and accepted prior to commencing Phase 6:

1. **In Silico Surrogate Transfer**:
   - METABRIC lacks Whole Slide Images. Classification of METABRIC patients into C1, C2, and C3 is an in silico transcriptomic projection using a 35-gene PAM centroid model, not a direct histological observation.
2. **Fixed Taxonomy in Discovery**:
   - The 3-cluster partition in TCGA-TNBC ($N=109$) represents a fixed reference taxonomy. Cross-validation quantifies the mapping fidelity of 35-gene RNA profiles to this fixed taxonomy rather than an end-to-end inductive discovery process.
3. **Non-Significant Prognostic Findings**:
   - The *sFRP4*-associated C1 phenotype does not reach independent statistical significance in multivariable survival models ($\text{aHR} = 1.205$, $95\%\text{ CI: } [0.856, 1.697]$, $p = 0.2854$). Patient prognosis in METABRIC is dominated by standard clinical staging (NPI $p = 0.0027$, positive lymph nodes $p = 0.0083$).
4. **Histological Specificity of Connective Cell Masks**:
   - HoVer-Net PanNuke Class 2 segments connective/stromal nuclei. In the absence of multiplexed immunohistochemistry ($\alpha$-SMA, FAP, PDGFRA), peritumoral measurements represent generic stromal/connective tissue density rather than confirmed activated CAFs.

---

## 4. Release Decision

### **RELEASE GATE: CLEARED**

All six audit release conditions have been implemented, executed, verified, and reconciled across code, output files, documentation, execution reports, and defense handbooks. Phase 5 is closed and verified. The pipeline is methodologically sound to proceed to Phase 6 under the accepted limitations documented above.
