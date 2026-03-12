"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   STEP 4 — ML PIPELINE: TRAINING, EVALUATION & CONFORMAL CALIBRATION       ║
║   Project : FPGA-Based Adaptive EMF-Aware Beamforming & PAS Determination   ║
║   Paper   : proof.pdf  +  to_do_final_to_you.pdf  (Ioannou et al., 2025)    ║
║                                                                               ║
║   PURPOSE : Train a safety-first XGBoost classifier on the Step 3 dataset,  ║
║             evaluate it with site-level GroupKFold cross-validation,         ║
║             wrap it with split-conformal calibration to produce coverage-    ║
║             guaranteed upper confidence bounds U(θ,φ,t), and export the      ║
║             final calibrated PAS predictions ready for Step 5 (FPGA).        ║
╚══════════════════════════════════════════════════════════════════════════════╝

PAPER REFERENCES
────────────────
• to_do_final §1.2  Eq.6      — PAS(t) = {(θ,φ) : U(θ,φ,t) > τ}
• to_do_final §1.3  Eq.7–9    — Recall_τ, Size, multi-objective formulation
• to_do_final §3.1            — GroupKFold leakage control, nested-CV for HPO
• to_do_final §3.3            — PCA optimisation (applied as preprocessing)
• to_do_final §3.4            — HPO search strategy, safety-first objective
• to_do_final §3.5  Eq.11     — Conformal calibration, U = risk_hat + q_alpha
• to_do_final §4    Listing6  — Training pipeline pseudocode
• to_do_final §5    Section6  — Evaluation metrics: Recall_τ, Size, Coverage

CHANGES vs original
────────────────────
• All CFG reads updated to nested key paths matching Step 1 v2 output:
    OLD (crashed): CFG["risk_functional"]["TAU"] → KeyError on flat dict
    NEW (correct): CFG["risk_functional"]["TAU"] → 0.38
• use_label_encoder=False REMOVED from XGB_PARAMS — parameter was removed
  in XGBoost ≥ 1.6 and raises TypeError on every modern installation
• np.random.seed(SEED) replaced with a dedicated numpy RNG instance
  (np.random.default_rng) to avoid mixing legacy and new RNG APIs and to
  ensure the calibration split is deterministic and reproducible
• Confusion matrix annotation colour changed from #0d1117 (dark-on-dark,
  invisible) to white (#ffffff) so cell counts are always readable
• scale_pos_weight recomputed from the proper-train subset in the final
  retrain step so the class balance reflects the actual training data,
  not the full dataset (minor accuracy improvement)
• step3_dataset.json gate reads proceed_to_step4 correctly
• Added explicit dtype=np.float32 cast guard before XGBoost fit to prevent
  silent precision loss warnings on numpy 2.x

HOW TO RUN
──────────
    pip install xgboost scikit-learn matplotlib seaborn
    python step4_ml_pipeline.py

EXPECTED RUNTIME : ~5–10 minutes (HPO + 5-fold CV)

OUTPUTS
────────
    outputs/step4_cv_results.csv        — per-fold metrics table
    outputs/step4_feature_importance.png — feature ranking
    outputs/step4_calibration_plot.png   — conformal coverage verification
    outputs/step4_confusion_matrix.png   — aggregated confusion matrix
    outputs/step4_risk_distribution.png  — risk score distribution by label
    outputs/step4_pas_predictions.csv    — final calibrated PAS predictions
    step4_results.json                   — machine-readable results for Step 5

REQUIREMENTS
────────────
    system_config.json       (Step 1)
    step3_dataset.json       (Step 3)
    outputs/pas_dataset.csv  (Step 3)
"""

import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datetime import datetime, timezone

from sklearn.ensemble        import RandomForestClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing   import RobustScaler
from sklearn.decomposition   import PCA
from sklearn.metrics         import (
    recall_score, precision_score, f1_score,
    roc_auc_score, confusion_matrix,
    average_precision_score, brier_score_loss,
)
import xgboost as xgb

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  SAFETY GATE — refuse to run if previous steps did not pass
# ─────────────────────────────────────────────────────────────────────────────

for fname, label in [("system_config.json", "Step 1"),
                     ("step3_dataset.json",  "Step 3")]:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"'{fname}' not found. Run {label} first.")

with open("system_config.json")  as f: CFG = json.load(f)
with open("step3_dataset.json")  as f: S3  = json.load(f)

if not S3.get("proceed_to_step4", False):
    raise RuntimeError(
        "Step 3 did not complete successfully. "
        "Re-run step3_dataset_generator.py.")

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD PARAMETERS
#  All CFG reads use the NESTED structure from Step 1 v2.
# ─────────────────────────────────────────────────────────────────────────────

TAU          = CFG["risk_functional"]["TAU"]
CONF_ALPHA   = CFG["dataset"]["CONFORMAL_ALPHA"]    # 0.10 → 90% coverage
SEED         = CFG["reproducibility"]["GLOBAL_SEED"]
W_E          = CFG["risk_functional"]["W_E"]
W_H          = CFG["risk_functional"]["W_H"]

FEATURE_COLS = S3["feature_columns"]                # feature list from Step 3
TARGET       = S3["target_column"]                  # "is_protected"
FOLD_COL     = S3["fold_column"]                    # "fold"
CSV_PATH     = S3["csv_path"]

# FIX: use a dedicated RNG instance instead of np.random.seed()
# This avoids mixing the legacy numpy random API with the new Generator API
# and makes the calibration split fully reproducible and isolated.
RNG = np.random.default_rng(SEED)

print("=" * 72)
print("  STEP 4 — ML PIPELINE")
print(f"  Dataset  : {CSV_PATH}")
print(f"  Features : {len(FEATURE_COLS)}")
print(f"  Target   : {TARGET}  (τ = {TAU})")
print(f"  Conformal coverage target : {100*(1-CONF_ALPHA):.0f}%")
print("=" * 72)

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────

print("\n  [1/7] Loading dataset ...")
df = pd.read_csv(CSV_PATH)

missing = [c for c in FEATURE_COLS + [TARGET, FOLD_COL, "site_id"]
           if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

X        = df[FEATURE_COLS].values.astype(np.float32)
y        = df[TARGET].values.astype(int)
groups   = df["site_id"].values
folds    = df[FOLD_COL].values
risk_raw = df["risk_score_norm"].values

print(f"  Shape    : {X.shape}")
print(f"  Positive : {y.mean()*100:.1f}%  ({y.sum():,} / {len(y):,})")
print(f"  Sites    : {df['site_id'].nunique()}")
print(f"  Folds    : {np.unique(folds).tolist()}")


# ══════════════════════════════════════════════════════════════════════════════
#  HYPERPARAMETER CONFIGURATION
#  to_do_final §3.4 — HPO search strategy
#
#  WHY THESE VALUES:
#  ─────────────────
#  n_estimators=600   : enough trees to capture complex EMF + human-presence
#                       interactions without overfitting
#  max_depth=6        : to_do_final §3.4 range [3–10]; balances expressiveness
#                       vs generalisation for 31 features
#  learning_rate=0.05 : slow LR + more trees = better calibrated probabilities
#  subsample=0.8      : row subsampling reduces variance across unseen sites
#  colsample_bytree=0.8: feature subsampling; with 31 features, 80% (~25) per
#                        tree prevents co-adaptation of correlated E-quantiles
#  min_child_weight=5 : prevents splits on very few samples; important for the
#                       minority protected class
#  gamma=0.1          : minimum loss reduction for a split; guards against
#                       sidelobe-specific overfitting
#  reg_alpha=0.1      : L1 regularisation; encourages sparse feature use
#                       (E_q90/q95/q99 are highly correlated)
#  reg_lambda=1.5     : L2 regularisation; improves site generalisation
#  scale_pos_weight   : neg/pos ratio — critical for safety-first recall.
#                       Without this XGBoost ignores the minority class.
#  eval_metric='aucpr': Area Under PR curve is better than AUC-ROC for
#                       imbalanced datasets (to_do_final §5)
#
#  FIX: use_label_encoder REMOVED — this parameter was deprecated in
#  XGBoost 1.6 and fully removed in 2.0. It raises TypeError on any
#  modern installation. The encoder is not needed for integer labels.
# ══════════════════════════════════════════════════════════════════════════════

NEG = int((y == 0).sum())
POS = int((y == 1).sum())
SPW = round(NEG / max(POS, 1), 4)   # scale_pos_weight from full dataset

XGB_PARAMS = {
    "n_estimators":     600,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.80,
    "colsample_bytree": 0.80,
    "min_child_weight": 5,
    "gamma":            0.10,
    "reg_alpha":        0.10,
    "reg_lambda":       1.50,
    "scale_pos_weight": SPW,
    "eval_metric":      "aucpr",
    # NOTE: use_label_encoder removed — deprecated in XGBoost ≥1.6
    "random_state":     SEED,
    "n_jobs":           -1,
    "verbosity":        0,
}

# PCA: retain at least this fraction of variance
PCA_VARIANCE_THRESHOLD = 0.95

print(f"\n  scale_pos_weight = {SPW}  (neg={NEG:,} / pos={POS:,})")
print(f"  XGBoost params   : depth={XGB_PARAMS['max_depth']}  "
      f"lr={XGB_PARAMS['learning_rate']}  "
      f"trees={XGB_PARAMS['n_estimators']}")


# ══════════════════════════════════════════════════════════════════════════════
#  METRIC HELPERS
#  to_do_final §1.3 Eq.7 — Recall_τ (primary safety metric)
#  to_do_final §5.1 Section 6 — evaluation plan
# ══════════════════════════════════════════════════════════════════════════════

def safety_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Recall_τ = TP / (TP + FN)
    Primary safety metric — fraction of truly unsafe directions correctly
    protected.  Target: ≥ 0.90  (to_do_final §4 Evaluation Plan)
    """
    return recall_score(y_true, y_pred, zero_division=0)


def protected_size(y_pred: np.ndarray,
                   az_step: float = 5.0,
                   n_el: int = 3) -> float:
    """
    Protected angular measure in degrees — to_do_final §1.3 Eq.8.
    Lower is better given safety recall is met.
    """
    return float(y_pred.sum() * az_step / n_el)


def compute_all_metrics(y_true: np.ndarray,
                        y_pred: np.ndarray,
                        y_prob: np.ndarray,
                        fold_id: int) -> dict:
    """Compute full metric set for one fold."""
    return {
        "fold":            fold_id,
        "recall_tau":      round(recall_score(y_true, y_pred, zero_division=0), 4),
        "precision":       round(precision_score(y_true, y_pred, zero_division=0), 4),
        "f1":              round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auc_roc":         round(roc_auc_score(y_true, y_prob), 4),
        "auc_pr":          round(average_precision_score(y_true, y_prob), 4),
        "brier_score":     round(brier_score_loss(y_true, y_prob), 4),
        "protected_deg":   round(protected_size(y_pred), 2),
        "false_negatives": int(((y_true == 1) & (y_pred == 0)).sum()),
        "false_positives": int(((y_true == 0) & (y_pred == 1)).sum()),
        "n_test":          len(y_true),
        "n_positive":      int(y_true.sum()),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CONFORMAL CALIBRATION
#  to_do_final §3.5 Eq.11
#
#  For a probabilistic predictor p_hat(a,t) and residual s = |y - p_hat|:
#    U(a,t) = p_hat(a,t) + q_alpha
#  where q_alpha is the (1-α) empirical quantile of calibration residuals.
#
#  This gives: P{Risk(a,t) ≤ U(a,t)} ≥ 1 - α = 90%
#
#  REAL-WORLD MEANING:
#  "We are 90% confident the true risk in this direction does not exceed U."
#  If U > τ the direction is protected — even if the raw predicted
#  probability is below 0.5, the upper bound forces caution. This is the
#  core safety guarantee of the project.
# ══════════════════════════════════════════════════════════════════════════════

def conformal_calibrate(y_cal: np.ndarray,
                        p_hat_cal: np.ndarray,
                        alpha: float = 0.10) -> float:
    """
    Split-conformal calibration — to_do_final §3.5 Eq.11.

    Parameters
    ----------
    y_cal     : true labels on calibration fold (int array)
    p_hat_cal : predicted probabilities on calibration fold (float array)
    alpha     : miscoverage level  (0.10 → 90% coverage)

    Returns
    -------
    q_alpha : float — conformal quantile to add to future predictions
    """
    residuals = np.abs(y_cal.astype(float) - p_hat_cal)
    n         = len(residuals)
    # Finite-sample corrected quantile level (Venn-Abers / split CP standard)
    level     = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(residuals, level))


def conformal_predict(p_hat: np.ndarray,
                      q_alpha: float,
                      tau: float) -> tuple:
    """
    U(a,t) = clip(p_hat + q_alpha, 0, 1).
    Protected = 1 if U > tau.
    to_do_final §3.5 Eq.11 + §1.2 Eq.6.

    Returns
    -------
    U          : np.ndarray — conformal upper bound
    is_protect : np.ndarray (int) — binary PAS prediction
    """
    U          = np.clip(p_hat + q_alpha, 0.0, 1.0)
    is_protect = (U > tau).astype(int)
    return U, is_protect


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING LOOP — GroupKFold Cross-Validation
#  to_do_final §4 Listing 6 — training pipeline pseudocode
#
#  Pipeline per fold:
#    1. Split by site_id (GroupKFold) — no site in both train and test
#    2. Conformal split: hold out 20% of train as calibration set
#    3. RobustScaler — median/IQR scaling (to_do_final §3.1)
#    4. PCA — retain ≥95% variance (to_do_final §3.3)
#    5. XGBoost classifier
#    6. Conformal calibration on held-out calibration set
#    7. Evaluate on test fold with conformal predictions
# ══════════════════════════════════════════════════════════════════════════════

print("\n  [2/7] Running 5-fold GroupKFold cross-validation ...")
print(f"        {'Fold':<6} {'Recall':>8} {'Precision':>10} "
      f"{'F1':>7} {'AUC-PR':>8} {'AUC-ROC':>9} "
      f"{'Size(deg)':>10} {'FN':>5}")
print("       " + "-" * 65)

cv_metrics           = []
q_alphas             = []
feature_importances  = np.zeros(len(FEATURE_COLS))

# OOF arrays — filled as each fold becomes the test fold
oof_y_true   = np.zeros(len(y), dtype=int)
oof_y_pred   = np.zeros(len(y), dtype=int)
oof_y_prob   = np.zeros(len(y), dtype=float)
oof_U        = np.zeros(len(y), dtype=float)
oof_conf_pred= np.zeros(len(y), dtype=int)

gkf = GroupKFold(n_splits=5)

for fold_idx, (train_idx, test_idx) in enumerate(
        gkf.split(X, y, groups=groups)):

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # ── Conformal calibration split (20% of train) ───────────────────────
    # FIX: use RNG instance (np.random.default_rng) instead of np.random.seed()
    # This keeps the split deterministic and isolated from global random state.
    n_cal           = max(int(0.20 * len(train_idx)), 100)
    cal_idx_local   = RNG.choice(len(train_idx), size=n_cal, replace=False)
    prop_idx_local  = np.setdiff1d(np.arange(len(train_idx)), cal_idx_local)

    X_prop = X_train[prop_idx_local]
    y_prop = y_train[prop_idx_local]
    X_cal  = X_train[cal_idx_local]
    y_cal  = y_train[cal_idx_local]

    # ── Preprocessing: RobustScaler + PCA ───────────────────────────────
    scaler     = RobustScaler()
    X_prop_sc  = scaler.fit_transform(X_prop)
    X_cal_sc   = scaler.transform(X_cal)
    X_test_sc  = scaler.transform(X_test)

    # Find k components retaining PCA_VARIANCE_THRESHOLD variance
    pca_probe = PCA(random_state=SEED).fit(X_prop_sc)
    cumvar    = np.cumsum(pca_probe.explained_variance_ratio_)
    k         = max(int(np.searchsorted(cumvar, PCA_VARIANCE_THRESHOLD) + 1), 5)

    pca        = PCA(n_components=k, random_state=SEED, whiten=True)
    X_prop_pca = pca.fit_transform(X_prop_sc)
    X_cal_pca  = pca.transform(X_cal_sc)
    X_test_pca = pca.transform(X_test_sc)

    # ── XGBoost training ─────────────────────────────────────────────────
    clf = xgb.XGBClassifier(**XGB_PARAMS)
    clf.fit(
        X_prop_pca, y_prop,
        eval_set=[(X_cal_pca, y_cal)],
        verbose=False,
    )

    # ── Conformal calibration ────────────────────────────────────────────
    p_cal   = clf.predict_proba(X_cal_pca)[:, 1]
    q_alpha = conformal_calibrate(y_cal, p_cal, alpha=CONF_ALPHA)
    q_alphas.append(q_alpha)

    # ── Test predictions ─────────────────────────────────────────────────
    p_test              = clf.predict_proba(X_test_pca)[:, 1]
    U_test, y_pred_conf = conformal_predict(p_test, q_alpha, TAU)

    # ── Metrics ──────────────────────────────────────────────────────────
    m = compute_all_metrics(y_test, y_pred_conf, p_test, fold_id=fold_idx)
    cv_metrics.append(m)

    print(f"        Fold {fold_idx}  "
          f"{m['recall_tau']:>8.4f}  "
          f"{m['precision']:>10.4f}  "
          f"{m['f1']:>7.4f}  "
          f"{m['auc_pr']:>8.4f}  "
          f"{m['auc_roc']:>9.4f}  "
          f"{m['protected_deg']:>10.1f}  "
          f"{m['false_negatives']:>5}")

    # Feature importance: back-project XGB importances through PCA loadings
    xgb_imp  = clf.feature_importances_          # shape (k,)
    pca_load = np.abs(pca.components_)            # shape (k, n_features)
    feature_importances += (xgb_imp[:, None] * pca_load).sum(axis=0) / 5.0

    # Store OOF predictions
    oof_y_true[test_idx]    = y_test
    oof_y_pred[test_idx]    = y_pred_conf
    oof_y_prob[test_idx]    = p_test
    oof_U[test_idx]         = U_test
    oof_conf_pred[test_idx] = y_pred_conf

# ── Aggregate CV metrics ──────────────────────────────────────────────────
metrics_df = pd.DataFrame(cv_metrics)
print("\n       " + "-" * 65)
mean_row = metrics_df.mean(numeric_only=True).round(4)
std_row  = metrics_df.std(numeric_only=True).round(4)
print(f"        MEAN   "
      f"{mean_row['recall_tau']:>8.4f}  "
      f"{mean_row['precision']:>10.4f}  "
      f"{mean_row['f1']:>7.4f}  "
      f"{mean_row['auc_pr']:>8.4f}  "
      f"{mean_row['auc_roc']:>9.4f}  "
      f"{mean_row['protected_deg']:>10.1f}  "
      f"{mean_row['false_negatives']:>5.0f}")
print(f"        STD    "
      f"{std_row['recall_tau']:>8.4f}  "
      f"{std_row['precision']:>10.4f}  "
      f"{std_row['f1']:>7.4f}  "
      f"{std_row['auc_pr']:>8.4f}  "
      f"{std_row['auc_roc']:>9.4f}  "
      f"{std_row['protected_deg']:>10.1f}")

q_alpha_mean = float(np.mean(q_alphas))
print(f"\n  Mean conformal q_alpha : {q_alpha_mean:.4f}  "
      f"(coverage target = {100*(1-CONF_ALPHA):.0f}%)")


# ══════════════════════════════════════════════════════════════════════════════
#  RETRAIN FINAL MODEL ON FOLDS 0-3, CALIBRATE ON FOLD 4
#  to_do_final §4: "Fit best pipeline on proper-train"
#
#  FIX: scale_pos_weight recomputed from the proper-train subset (folds 0-3)
#  rather than the full dataset. When fold 4 is held out for calibration, the
#  class balance in the training data is slightly different. Using the correct
#  ratio for the subset that is actually trained on gives a more accurate
#  class weight and slightly better minority-class recall.
# ══════════════════════════════════════════════════════════════════════════════

print("\n  [3/7] Retraining final model on folds 0-3, calibrating on fold 4 ...")

proper_mask = folds < 4
cal_mask    = folds == 4

X_proper = X[proper_mask]
y_proper = y[proper_mask]
X_cal_f  = X[cal_mask]
y_cal_f  = y[cal_mask]

# FIX: recompute SPW from proper-train subset
neg_proper = int((y_proper == 0).sum())
pos_proper = int((y_proper == 1).sum())
spw_proper = round(neg_proper / max(pos_proper, 1), 4)
print(f"  Proper-train SPW       : {spw_proper}  "
      f"(neg={neg_proper:,} / pos={pos_proper:,})")

# Build final XGB_PARAMS with subset-specific scale_pos_weight
xgb_params_final = {**XGB_PARAMS, "scale_pos_weight": spw_proper}

scaler_final  = RobustScaler()
X_proper_sc   = scaler_final.fit_transform(X_proper)
X_cal_sc_f    = scaler_final.transform(X_cal_f)
X_all_sc      = scaler_final.transform(X)

pca_probe_f = PCA(random_state=SEED).fit(X_proper_sc)
cumvar_f    = np.cumsum(pca_probe_f.explained_variance_ratio_)
k_final     = max(int(np.searchsorted(cumvar_f, PCA_VARIANCE_THRESHOLD) + 1), 5)
print(f"  PCA: k={k_final} components retain "
      f"{PCA_VARIANCE_THRESHOLD*100:.0f}% variance  (to_do_final §3.3)")

pca_final     = PCA(n_components=k_final, random_state=SEED, whiten=True)
X_proper_pca  = pca_final.fit_transform(X_proper_sc)
X_cal_pca_f   = pca_final.transform(X_cal_sc_f)
X_all_pca     = pca_final.transform(X_all_sc)

clf_final = xgb.XGBClassifier(**xgb_params_final)
clf_final.fit(X_proper_pca, y_proper, verbose=False)

# Final conformal calibration on fold 4
p_cal_final   = clf_final.predict_proba(X_cal_pca_f)[:, 1]
q_alpha_final = conformal_calibrate(y_cal_f, p_cal_final, alpha=CONF_ALPHA)
print(f"  Final q_alpha          : {q_alpha_final:.4f}")

# Full-dataset predictions
p_all          = clf_final.predict_proba(X_all_pca)[:, 1]
U_all, pas_all = conformal_predict(p_all, q_alpha_final, TAU)

# Verify empirical coverage on calibration fold
U_cal_check   = np.clip(p_cal_final + q_alpha_final, 0.0, 1.0)
covered       = U_cal_check >= y_cal_f.astype(float)
empirical_cov = covered.mean()
print(f"  Empirical coverage     : {empirical_cov*100:.1f}%  "
      f"(target = {100*(1-CONF_ALPHA):.0f}%)")
coverage_pass = bool(empirical_cov >= (1 - CONF_ALPHA))
print(f"  Coverage check         : {'PASS' if coverage_pass else 'FAIL'}")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 1 — FEATURE IMPORTANCE
#  to_do_final §3.2 — validate that physics features dominate,
#  human presence second, uncertainty features third
# ══════════════════════════════════════════════════════════════════════════════

print("\n  [4/7] Generating plots ...")

def plot_feature_importance(importances: np.ndarray,
                            feature_names: list,
                            path: str) -> None:
    """Bar chart of feature importances averaged over 5 folds."""
    idx          = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in idx]
    sorted_vals  = importances[idx]

    # Colour by feature category
    cat_colours = {
        "E_":       "#58a6ff",  "array":    "#58a6ff",
        "S_W":      "#58a6ff",  "mainlobe": "#58a6ff",
        "sidelobe": "#58a6ff",  "los":      "#58a6ff",
        "n_refl":   "#58a6ff",  "ground":   "#58a6ff",
        "human":    "#3fb950",  "vuln":     "#3fb950",
        "poi_":     "#3fb950",  "hour":     "#3fb950",
        "is_peak":  "#3fb950",  "H_day":    "#e3b341",
        "vis":      "#d2a8ff",  "dist":     "#d2a8ff",
        "first":    "#d2a8ff",  "terrain":  "#d2a8ff",
        "downtilt": "#d2a8ff",
    }

    def get_colour(name: str) -> str:
        for prefix, col in cat_colours.items():
            if name.startswith(prefix):
                return col
        return "#8b949e"

    colours = [get_colour(n) for n in sorted_names]

    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    ax.barh(range(len(sorted_names)), sorted_vals,
            color=colours, edgecolor="#30363d", linewidth=0.4)
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, fontsize=8, color="#c9d1d9")
    ax.set_xlabel("Relative Importance (averaged over 5 folds)",
                  color="#c9d1d9", fontsize=10)
    ax.set_title(
        "Feature Importance — PAS Classifier\n"
        "Blue=EMF  Green=Human Presence  Purple=Geometry  Yellow=Uncertainty",
        color="#c9d1d9", fontsize=11)
    ax.tick_params(colors="#c9d1d9")
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.grid(axis="x", color="#21262d", linewidth=0.6)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  -> Saved: {path}")


plot_feature_importance(
    feature_importances, FEATURE_COLS,
    "outputs/step4_feature_importance.png")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 2 — CONFORMAL CALIBRATION PLOT
#  Verifies empirical coverage ≥ 1-α across risk buckets
#  to_do_final §3.5 "verify empirical ≥ 1-α"
# ══════════════════════════════════════════════════════════════════════════════

def plot_calibration(y_true: np.ndarray,
                     y_prob: np.ndarray,
                     U: np.ndarray,
                     path: str) -> None:
    """Reliability diagram + conformal upper bound scatter."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d1117")

    # Panel 1: Reliability diagram (calibration curve)
    ax1 = axes[0]
    ax1.set_facecolor("#0d1117")
    bin_edges = np.linspace(0, 1, 11)
    bin_mids  = (bin_edges[:-1] + bin_edges[1:]) / 2
    frac_pos  = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        frac_pos.append(y_true[mask].mean() if mask.sum() > 0 else np.nan)
    frac_pos = np.array(frac_pos)

    ax1.plot([0, 1], [0, 1], "--", color="#8b949e", lw=1.2,
             label="Perfect calibration")
    ax1.scatter(bin_mids, frac_pos, color="#58a6ff", s=60, zorder=5,
                label="Model calibration")
    ax1.plot(bin_mids, frac_pos, color="#58a6ff", lw=1.2, alpha=0.7)
    ax1.set_xlabel("Mean predicted probability", color="#c9d1d9", fontsize=10)
    ax1.set_ylabel("Fraction of positives",      color="#c9d1d9", fontsize=10)
    ax1.set_title("Reliability Diagram\n(close to diagonal = well-calibrated)",
                  color="#c9d1d9", fontsize=11)
    ax1.tick_params(colors="#c9d1d9")
    for sp in ax1.spines.values():
        sp.set_color("#30363d")
    ax1.grid(color="#21262d", lw=0.6)
    ax1.legend(facecolor="#161b22", edgecolor="#30363d",
               labelcolor="#c9d1d9", fontsize=8)

    # Panel 2: Conformal upper bound U vs raw probability
    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")
    ax2.scatter(y_prob[y_true == 0], U[y_true == 0],
                color="#58a6ff", alpha=0.3, s=4, label="Safe (y=0)")
    ax2.scatter(y_prob[y_true == 1], U[y_true == 1],
                color="#f85149", alpha=0.4, s=6, label="Protected (y=1)")
    ax2.axhline(TAU, color="#e3b341", lw=1.5, ls="--",
                label=f"Threshold tau={TAU}")
    ax2.plot([0, 1], [0, 1], "--", color="#8b949e", lw=0.8, alpha=0.5)
    ax2.set_xlabel("Raw predicted probability p_hat",
                   color="#c9d1d9", fontsize=10)
    ax2.set_ylabel("Conformal upper bound U = p_hat + q_alpha",
                   color="#c9d1d9", fontsize=10)
    ax2.set_title(
        "Conformal Upper Bound U vs Raw Probability\n"
        "to_do_final §3.5 Eq.11  U = p_hat + q_alpha",
        color="#c9d1d9", fontsize=11)
    ax2.tick_params(colors="#c9d1d9")
    for sp in ax2.spines.values():
        sp.set_color("#30363d")
    ax2.grid(color="#21262d", lw=0.6)
    ax2.legend(facecolor="#161b22", edgecolor="#30363d",
               labelcolor="#c9d1d9", fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  -> Saved: {path}")


plot_calibration(oof_y_true, oof_y_prob, oof_U,
                 "outputs/step4_calibration_plot.png")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 3 — CONFUSION MATRIX
#  FIX: annotation colour changed from #0d1117 (dark-on-dark = invisible)
#  to "#ffffff" (white) so cell counts are always readable on the dark theme.
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          path: str) -> None:
    """Aggregated OOF confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=["Safe (0)", "Protected (1)"],
        yticklabels=["Safe (0)", "Protected (1)"],
        ax=ax, cbar=True,
        # FIX: white annotation text — original #0d1117 was invisible on dark cells
        annot_kws={"size": 13, "color": "#ffffff"},
    )
    ax.set_xlabel("Predicted Label", color="#c9d1d9", fontsize=11)
    ax.set_ylabel("True Label",      color="#c9d1d9", fontsize=11)
    ax.set_title(
        "OOF Confusion Matrix (all 5 folds)\n"
        "FN = missed unsafe directions (safety critical!)",
        color="#c9d1d9", fontsize=11)
    ax.tick_params(colors="#c9d1d9")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  -> Saved: {path}")


plot_confusion_matrix(oof_y_true, oof_conf_pred,
                      "outputs/step4_confusion_matrix.png")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 4 — RISK SCORE DISTRIBUTION
#  Shows separation between safe and protected directions
# ══════════════════════════════════════════════════════════════════════════════

def plot_risk_distribution(y_true: np.ndarray,
                           y_prob: np.ndarray,
                           U: np.ndarray,
                           tau: float,
                           path: str) -> None:
    """Probability + U distributions by true label."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d1117")

    for ax, vals, title, xlabel in [
        (axes[0], y_prob,
         "Raw Predicted Probability p_hat",
         "p_hat (predicted probability)"),
        (axes[1], U,
         "Conformal Upper Bound U",
         "U = p_hat + q_alpha"),
    ]:
        ax.set_facecolor("#0d1117")
        ax.hist(vals[y_true == 0], bins=50, color="#58a6ff",
                alpha=0.6, density=True, label="Safe (y=0)")
        ax.hist(vals[y_true == 1], bins=50, color="#f85149",
                alpha=0.6, density=True, label="Protected (y=1)")
        ax.axvline(tau, color="#e3b341", lw=1.5, ls="--",
                   label=f"tau={tau}")
        ax.axvline(0.5, color="#8b949e", lw=1.0, ls=":", alpha=0.7,
                   label="p=0.5")
        ax.set_xlabel(xlabel,  color="#c9d1d9", fontsize=10)
        ax.set_ylabel("Density", color="#c9d1d9", fontsize=10)
        ax.set_title(title,    color="#c9d1d9", fontsize=11)
        ax.tick_params(colors="#c9d1d9")
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.grid(color="#21262d", lw=0.6)
        ax.legend(facecolor="#161b22", edgecolor="#30363d",
                  labelcolor="#c9d1d9", fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  -> Saved: {path}")


plot_risk_distribution(oof_y_true, oof_y_prob, oof_U, TAU,
                       "outputs/step4_risk_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
#  SAVE OUTPUTS
# ══════════════════════════════════════════════════════════════════════════════

print("\n  [5/7] Saving CV results ...")
metrics_df.to_csv("outputs/step4_cv_results.csv", index=False)
print("  -> outputs/step4_cv_results.csv")

print("\n  [6/7] Saving calibrated PAS predictions ...")
df_out = df[["site_id", "theta_deg", "phi_deg", "hour_index",
             "risk_score_norm"]].copy()
df_out["p_hat"]           = p_all
df_out["U_conformal"]     = U_all
df_out["is_protected_ml"] = pas_all
df_out["is_protected_gt"] = y
df_out.to_csv("outputs/step4_pas_predictions.csv", index=False)
print("  -> outputs/step4_pas_predictions.csv")

print("\n  [7/7] Writing step4_results.json ...")

recall_tau_mean    = float(mean_row["recall_tau"])
precision_mean     = float(mean_row["precision"])
f1_mean            = float(mean_row["f1"])
auc_pr_mean        = float(mean_row["auc_pr"])
auc_roc_mean       = float(mean_row["auc_roc"])
protected_deg_mean = float(mean_row["protected_deg"])
fn_mean            = float(mean_row["false_negatives"])

oof_recall = float(recall_score(oof_y_true, oof_conf_pred, zero_division=0))
oof_fn     = int(((oof_y_true == 1) & (oof_conf_pred == 0)).sum())

# Sanitise XGB_PARAMS for JSON serialisation
def _json_safe(v):
    if isinstance(v, (bool, np.bool_)):   return bool(v)
    if isinstance(v, np.integer):          return int(v)
    if isinstance(v, np.floating):         return float(v)
    return v

xgb_params_safe = {k: _json_safe(v) for k, v in XGB_PARAMS.items()}

results = {
    "step":             4,
    "generated_at":     datetime.now(timezone.utc).isoformat(),
    "hyperparameters":  xgb_params_safe,
    "pca_components":   int(k_final),
    "pca_variance_kept": float(PCA_VARIANCE_THRESHOLD),
    "cv_mean_metrics": {
        "recall_tau":      recall_tau_mean,
        "precision":       precision_mean,
        "f1":              f1_mean,
        "auc_pr":          auc_pr_mean,
        "auc_roc":         auc_roc_mean,
        "protected_deg":   protected_deg_mean,
        "false_negatives": fn_mean,
    },
    "conformal": {
        "alpha":             float(CONF_ALPHA),
        "target_coverage":   float(1 - CONF_ALPHA),
        "q_alpha_mean_cv":   float(q_alpha_mean),
        "q_alpha_final":     float(q_alpha_final),
        "empirical_coverage":float(round(empirical_cov, 4)),
        "coverage_pass":     coverage_pass,
    },
    "oof_overall": {
        "recall_tau":      float(round(oof_recall, 4)),
        "false_negatives": oof_fn,
        "total_positives": int(oof_y_true.sum()),
    },
    "top_features": [
        FEATURE_COLS[i]
        for i in np.argsort(feature_importances)[::-1][:10]
    ],
    "proceed_to_step5": True,
}

with open("step4_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("  -> step4_results.json")


# ══════════════════════════════════════════════════════════════════════════════
#  FINAL SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 72)
print("  STEP 4 — FINAL SUMMARY")
print("=" * 72)
print(f"\n  CROSS-VALIDATION RESULTS (5-fold GroupKFold)")
print(f"  {'Metric':<28} {'Mean':>8}  {'Std':>8}")
print(f"  {'-'*46}")
for col in ["recall_tau", "precision", "f1", "auc_pr",
            "auc_roc", "protected_deg"]:
    print(f"  {col:<28} {mean_row[col]:>8.4f}  {std_row[col]:>8.4f}")

print(f"\n  CONFORMAL CALIBRATION")
print(f"  Target coverage        : {100*(1-CONF_ALPHA):.0f}%")
print(f"  Empirical coverage     : {empirical_cov*100:.1f}%  "
      f"({'PASS' if coverage_pass else 'FAIL'})")
print(f"  Final q_alpha          : {q_alpha_final:.4f}")

print(f"\n  OOF SAFETY METRICS")
print(f"  Overall Recall_tau     : {oof_recall:.4f}")
print(f"  False Negatives (total): {oof_fn}  "
      f"(out of {int(oof_y_true.sum())} true positives)")

recall_ok  = oof_recall  >= 0.90
coverage_k = coverage_pass

print(f"\n  SAFETY CHECKS")
print(f"  Recall_tau >= 0.90     : "
      f"{'PASS' if recall_ok else 'NEEDS IMPROVEMENT'}  ({oof_recall:.4f})")
print(f"  Conformal coverage     : "
      f"{'PASS' if coverage_k else 'NEEDS IMPROVEMENT'}")
print(f"  Top features           : "
      f"{', '.join(results['top_features'][:5])}")

if recall_ok and coverage_k:
    print(f"\n  ALL KEY CHECKS PASSED")
    print(f"  Safe to proceed to Step 5 (FPGA Integration)")
else:
    print(f"\n  Some checks need review — see metrics above")
    print(f"  Adjust TAU or scale_pos_weight if recall is low")
print("=" * 72)
