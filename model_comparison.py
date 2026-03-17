"""
MODEL COMPARISON — PAS Classifier
===================================
Compares XGBoost against 5 other strong models on the Step 3 dataset.
Uses the same GroupKFold + conformal calibration pipeline as Step 4.

Models compared:
  1. XGBoost          (current model)
  2. Random Forest    (strong tree ensemble baseline)
  3. LightGBM         (faster gradient boosting, often competitive)
  4. Logistic Regression (linear baseline)
  5. MLP              (neural network — what Phase 2 plans to use)
  6. SVM (RBF kernel) (non-linear, good for smaller datasets)

Run:
    pip install xgboost lightgbm scikit-learn matplotlib seaborn
    python model_comparison.py

Requires:
    system_config.json   (Step 1)
    step3_dataset.json   (Step 3)
    outputs/pas_dataset.csv (Step 3)
"""

import json
import os
import warnings
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timezone

from sklearn.model_selection      import GroupKFold
from sklearn.preprocessing        import RobustScaler
from sklearn.decomposition        import PCA
from sklearn.metrics              import (
    recall_score, precision_score, f1_score,
    roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix
)
from sklearn.ensemble             import RandomForestClassifier
from sklearn.linear_model         import LogisticRegression
from sklearn.neural_network       import MLPClassifier
from sklearn.svm                  import SVC
import xgboost as xgb

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    print("  [INFO] LightGBM not installed — skipping. pip install lightgbm")

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD CONFIG & DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("  MODEL COMPARISON — PAS Classifier")
print("=" * 70)

for fname, label in [("system_config.json", "Step 1"),
                     ("step3_dataset.json",  "Step 3"),
                     ("outputs/pas_dataset.csv", "Step 3")]:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"'{fname}' not found. Run {label} first.")

with open("system_config.json") as f: CFG = json.load(f)
with open("step3_dataset.json")  as f: S3  = json.load(f)

SEED         = CFG["reproducibility"]["GLOBAL_SEED"]
TAU          = CFG["risk_functional"]["TAU"]
CONF_ALPHA   = CFG["dataset"]["CONFORMAL_ALPHA"]
FEATURE_COLS = S3["feature_columns"]
TARGET       = S3["target_column"]
FOLD_COL     = S3["fold_column"]

df     = pd.read_csv(S3["csv_path"])
X      = df[FEATURE_COLS].values.astype(np.float32)
y      = df[TARGET].values.astype(int)
groups = df["site_id"].values
folds  = df[FOLD_COL].values

NEG = int((y == 0).sum())
POS = int((y == 1).sum())
SPW = round(NEG / max(POS, 1), 4)

print(f"\n  Dataset  : {X.shape[0]:,} rows  |  {X.shape[1]} features")
print(f"  Positive : {y.mean()*100:.1f}%  ({POS:,} protected / {NEG:,} safe)")
print(f"  SPW      : {SPW}")
print(f"  TAU      : {TAU}  |  Conformal alpha : {CONF_ALPHA}")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFORMAL CALIBRATION HELPERS  (same as Step 4)
# ─────────────────────────────────────────────────────────────────────────────

def conformal_calibrate(y_cal, p_hat_cal, alpha=0.10):
    residuals = np.abs(y_cal.astype(float) - p_hat_cal)
    n     = len(residuals)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(residuals, level))

def conformal_predict(p_hat, q_alpha, tau):
    U          = np.clip(p_hat + q_alpha, 0.0, 1.0)
    is_protect = (U > tau).astype(int)
    return U, is_protect

RNG = np.random.default_rng(SEED)

# ─────────────────────────────────────────────────────────────────────────────
#  MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

models = {
    "XGBoost": xgb.XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.05,
        subsample=0.80, colsample_bytree=0.80,
        min_child_weight=5, gamma=0.10,
        reg_alpha=0.10, reg_lambda=1.50,
        scale_pos_weight=SPW,
        eval_metric="aucpr",
        random_state=SEED, n_jobs=-1, verbosity=0,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=500, max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEED, n_jobs=-1,
    ),
    "Logistic Regression": LogisticRegression(
        C=1.0, max_iter=1000,
        class_weight="balanced",
        solver="lbfgs", random_state=SEED, n_jobs=-1,
    ),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu", solver="adam",
        learning_rate_init=1e-3,
        max_iter=300, early_stopping=True,
        validation_fraction=0.1,
        random_state=SEED,
    ),
    "SVM (RBF)": SVC(
        C=1.0, kernel="rbf", gamma="scale",
        class_weight="balanced",
        probability=True, random_state=SEED,
    ),
}

if LGBM_AVAILABLE:
    models["LightGBM"] = lgb.LGBMClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.05,
        subsample=0.80, colsample_bytree=0.80,
        scale_pos_weight=SPW,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )

# ─────────────────────────────────────────────────────────────────────────────
#  CROSS-VALIDATION LOOP
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n  Running 5-fold GroupKFold for {len(models)} models ...\n")
print(f"  {'Model':<22} {'Recall_τ':>9} {'Precision':>10} {'F1':>8} "
      f"{'AUC-PR':>8} {'AUC-ROC':>9} {'Time(s)':>9}")
print("  " + "-" * 80)

all_results = {}
PCA_THRESHOLD = 0.95

for model_name, clf_proto in models.items():
    fold_metrics = []
    t0 = time.time()

    gkf = GroupKFold(n_splits=5)

    for fold_idx, (train_idx, test_idx) in enumerate(
            gkf.split(X, y, groups=groups)):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Conformal split — 20% of train as calibration
        n_cal         = max(int(0.20 * len(train_idx)), 100)
        cal_idx_local = RNG.choice(len(train_idx), size=n_cal, replace=False)
        prop_idx      = np.setdiff1d(np.arange(len(train_idx)), cal_idx_local)

        X_prop = X_train[prop_idx];   y_prop = y_train[prop_idx]
        X_cal  = X_train[cal_idx_local]; y_cal = y_train[cal_idx_local]

        # Preprocessing: RobustScaler + PCA
        scaler    = RobustScaler()
        X_prop_sc = scaler.fit_transform(X_prop)
        X_cal_sc  = scaler.transform(X_cal)
        X_test_sc = scaler.transform(X_test)

        pca_probe = PCA(random_state=SEED).fit(X_prop_sc)
        cumvar    = np.cumsum(pca_probe.explained_variance_ratio_)
        k         = max(int(np.searchsorted(cumvar, PCA_THRESHOLD) + 1), 5)

        pca        = PCA(n_components=k, random_state=SEED, whiten=True)
        X_prop_pca = pca.fit_transform(X_prop_sc)
        X_cal_pca  = pca.transform(X_cal_sc)
        X_test_pca = pca.transform(X_test_sc)

        # SVM: subsample for speed (it scales O(n²))
        if "SVM" in model_name:
            max_svm = 8000
            if len(X_prop_pca) > max_svm:
                idx = RNG.choice(len(X_prop_pca), max_svm, replace=False)
                X_prop_pca = X_prop_pca[idx]
                y_prop     = y_prop[idx]

        # Clone and fit
        import copy
        clf = copy.deepcopy(clf_proto)

        if model_name == "XGBoost":
            clf.fit(X_prop_pca, y_prop,
                    eval_set=[(X_cal_pca, y_cal)],
                    verbose=False)
        elif model_name == "LightGBM":
            clf.fit(X_prop_pca, y_prop,
                    eval_set=[(X_cal_pca, y_cal)])
        else:
            clf.fit(X_prop_pca, y_prop)

        # Predict probabilities
        p_cal  = clf.predict_proba(X_cal_pca)[:, 1]
        p_test = clf.predict_proba(X_test_pca)[:, 1]

        # Conformal calibration
        q_alpha         = conformal_calibrate(y_cal, p_cal, CONF_ALPHA)
        _, y_pred_conf  = conformal_predict(p_test, q_alpha, TAU)

        fold_metrics.append({
            "recall_tau":  recall_score(y_test, y_pred_conf, zero_division=0),
            "precision":   precision_score(y_test, y_pred_conf, zero_division=0),
            "f1":          f1_score(y_test, y_pred_conf, zero_division=0),
            "auc_pr":      average_precision_score(y_test, p_test),
            "auc_roc":     roc_auc_score(y_test, p_test),
            "brier":       brier_score_loss(y_test, p_test),
            "fn":          int(((y_test == 1) & (y_pred_conf == 0)).sum()),
        })

    elapsed = time.time() - t0
    means   = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    stds    = {k: np.std( [m[k] for m in fold_metrics]) for k in fold_metrics[0]}

    all_results[model_name] = {
        "means": means, "stds": stds,
        "fold_metrics": fold_metrics,
        "time_s": round(elapsed, 1)
    }

    print(f"  {model_name:<22} "
          f"{means['recall_tau']:>9.4f} "
          f"{means['precision']:>10.4f} "
          f"{means['f1']:>8.4f} "
          f"{means['auc_pr']:>8.4f} "
          f"{means['auc_roc']:>9.4f} "
          f"{elapsed:>9.1f}")

# ─────────────────────────────────────────────────────────────────────────────
#  SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  SUMMARY — Mean ± Std across 5 folds")
print("=" * 70)
print(f"\n  {'Model':<22} {'Recall_τ (↑)':>15} {'AUC-PR (↑)':>13} "
      f"{'AUC-ROC (↑)':>13} {'Brier (↓)':>11} {'FN (↓)':>8}")
print("  " + "-" * 85)

for name, res in all_results.items():
    m = res["means"]; s = res["stds"]
    fn_total = sum(f["fn"] for f in res["fold_metrics"])
    print(f"  {name:<22} "
          f"{m['recall_tau']:.4f}±{s['recall_tau']:.4f}  "
          f"{m['auc_pr']:.4f}±{s['auc_pr']:.4f}  "
          f"{m['auc_roc']:.4f}±{s['auc_roc']:.4f}  "
          f"{m['brier']:.4f}±{s['brier']:.4f}  "
          f"{fn_total:>6}")

# ─────────────────────────────────────────────────────────────────────────────
#  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

model_names = list(all_results.keys())
metrics_to_plot = ["recall_tau", "precision", "f1", "auc_pr", "auc_roc"]
metric_labels   = ["Recall_τ",   "Precision", "F1", "AUC-PR", "AUC-ROC"]

# ── Plot 1: Bar chart comparison ──────────────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(20, 6))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Model Comparison — PAS Classifier (5-fold GroupKFold)\n"
             "Same preprocessing: RobustScaler + PCA + Conformal Calibration",
             color="#c9d1d9", fontsize=12, y=1.01)

colours = ["#3fb950", "#58a6ff", "#d2a8ff", "#f0883e", "#e3b341", "#f85149"]

for i, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
    ax = axes[i]
    ax.set_facecolor("#0d1117")
    means_vals = [all_results[n]["means"][metric] for n in model_names]
    stds_vals  = [all_results[n]["stds"][metric]  for n in model_names]

    bars = ax.barh(model_names, means_vals,
                   xerr=stds_vals,
                   color=colours[:len(model_names)],
                   edgecolor="#30363d", linewidth=0.5,
                   error_kw={"ecolor": "#8b949e", "capsize": 3})

    if metric == "recall_tau":
        ax.axvline(0.90, color="#f85149", lw=1.5, ls="--",
                   label="Safety target 0.90")
        ax.legend(facecolor="#161b22", edgecolor="#30363d",
                  labelcolor="#c9d1d9", fontsize=7)

    ax.set_xlim(0, 1.05)
    ax.set_xlabel(label, color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#c9d1d9", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.grid(axis="x", color="#21262d", lw=0.6)

plt.tight_layout()
plt.savefig("outputs/model_comparison_bars.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("\n  → Saved: outputs/model_comparison_bars.png")

# ── Plot 2: Recall_τ distribution (box plot per model) ────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")

recall_data = [[f["recall_tau"] for f in all_results[n]["fold_metrics"]]
               for n in model_names]

bp = ax.boxplot(recall_data, labels=model_names,
                patch_artist=True, notch=False,
                medianprops={"color": "#f0883e", "lw": 2},
                whiskerprops={"color": "#8b949e"},
                capprops={"color": "#8b949e"},
                flierprops={"marker": "o", "color": "#f85149",
                            "markersize": 5, "alpha": 0.6})

for patch, col in zip(bp["boxes"], colours[:len(model_names)]):
    patch.set_facecolor(col)
    patch.set_alpha(0.6)
    patch.set_edgecolor("#30363d")

ax.axhline(0.90, color="#f85149", lw=1.5, ls="--",
           label="Safety target Recall_τ = 0.90")
ax.set_ylabel("Recall_τ per fold", color="#c9d1d9", fontsize=11)
ax.set_title("Recall_τ Distribution across 5 Folds — Model Comparison",
             color="#c9d1d9", fontsize=12)
ax.tick_params(colors="#c9d1d9")
ax.legend(facecolor="#161b22", edgecolor="#30363d",
          labelcolor="#c9d1d9", fontsize=9)
for sp in ax.spines.values():
    sp.set_color("#30363d")
ax.grid(axis="y", color="#21262d", lw=0.6)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/model_comparison_recall_boxplot.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("  → Saved: outputs/model_comparison_recall_boxplot.png")

# ── Plot 3: False Negatives per model (safety-critical view) ──────────────
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")

fn_totals = [sum(f["fn"] for f in all_results[n]["fold_metrics"])
             for n in model_names]
bars = ax.bar(model_names, fn_totals,
              color=colours[:len(model_names)],
              edgecolor="#30363d", linewidth=0.5)

for bar, val in zip(bars, fn_totals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 10,
            f"{val:,}", ha="center", va="bottom",
            color="#c9d1d9", fontsize=10, fontweight="bold")

ax.set_ylabel("Total False Negatives (all 5 folds)",
              color="#c9d1d9", fontsize=11)
ax.set_title("False Negatives per Model — Safety-Critical View\n"
             "Lower = safer (missed protected directions)",
             color="#c9d1d9", fontsize=12)
ax.tick_params(colors="#c9d1d9")
for sp in ax.spines.values():
    sp.set_color("#30363d")
ax.grid(axis="y", color="#21262d", lw=0.6)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/model_comparison_false_negatives.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("  → Saved: outputs/model_comparison_false_negatives.png")

# ── Plot 4: Radar / Spider chart ──────────────────────────────────────────
from matplotlib.patches import FancyArrowPatch
import matplotlib.patches as mpatches

metrics_radar  = ["recall_tau", "precision", "f1", "auc_pr", "auc_roc"]
labels_radar   = ["Recall_τ",   "Precision", "F1", "AUC-PR", "AUC-ROC"]
N = len(metrics_radar)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8),
                        subplot_kw=dict(polar=True))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")

for idx, (name, col) in enumerate(zip(model_names, colours)):
    vals = [all_results[name]["means"][m] for m in metrics_radar]
    vals += vals[:1]
    ax.plot(angles, vals, color=col, lw=2, label=name)
    ax.fill(angles, vals, color=col, alpha=0.08)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels_radar, color="#c9d1d9", fontsize=11)
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"],
                   color="#8b949e", fontsize=8)
ax.grid(color="#30363d", lw=0.8)
ax.spines["polar"].set_color("#30363d")
ax.set_title("Model Performance Radar Chart\n(mean across 5 folds)",
             color="#c9d1d9", fontsize=12, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
          facecolor="#161b22", edgecolor="#30363d",
          labelcolor="#c9d1d9", fontsize=9)

plt.tight_layout()
plt.savefig("outputs/model_comparison_radar.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("  → Saved: outputs/model_comparison_radar.png")

# ─────────────────────────────────────────────────────────────────────────────
#  SAVE JSON RESULTS
# ─────────────────────────────────────────────────────────────────────────────

out = {}
for name, res in all_results.items():
    out[name] = {
        "mean_recall_tau":  round(res["means"]["recall_tau"], 4),
        "std_recall_tau":   round(res["stds"]["recall_tau"],  4),
        "mean_auc_pr":      round(res["means"]["auc_pr"],     4),
        "mean_auc_roc":     round(res["means"]["auc_roc"],    4),
        "mean_f1":          round(res["means"]["f1"],         4),
        "mean_brier":       round(res["means"]["brier"],      4),
        "total_fn":         sum(f["fn"] for f in res["fold_metrics"]),
        "time_s":           res["time_s"],
        "recall_target_met": res["means"]["recall_tau"] >= 0.90,
    }

with open("outputs/model_comparison_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("  → Saved: outputs/model_comparison_results.json")

# ─────────────────────────────────────────────────────────────────────────────
#  VERDICT
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  VERDICT")
print("=" * 70)

best_recall = max(out.items(), key=lambda x: x[1]["mean_recall_tau"])
best_auc_pr = max(out.items(), key=lambda x: x[1]["mean_auc_pr"])
fewest_fn   = min(out.items(), key=lambda x: x[1]["total_fn"])

print(f"\n  Highest Recall_τ  : {best_recall[0]}  ({best_recall[1]['mean_recall_tau']:.4f})")
print(f"  Highest AUC-PR    : {best_auc_pr[0]}  ({best_auc_pr[1]['mean_auc_pr']:.4f})")
print(f"  Fewest False Neg  : {fewest_fn[0]}  ({fewest_fn[1]['total_fn']} total FN)")

print("\n  Models meeting safety target (Recall_τ ≥ 0.90):")
for name, res in out.items():
    status = "✅ PASS" if res["recall_target_met"] else "❌ FAIL"
    print(f"    {status}  {name:<22}  Recall_τ = {res['mean_recall_tau']:.4f}  "
          f"FN = {res['total_fn']}")

print("\n  See outputs/ folder for all plots and JSON results.")
print("=" * 70)