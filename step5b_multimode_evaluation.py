"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   STEP 5b — MULTI-MODE EVALUATION                                           ║
║   Add-on to step5_fixed.py — tests system under harder conditions           ║
║                                                                              ║
║   Four evaluation modes:                                                    ║
║     Mode 1: Peak hour     (current best-case)                               ║
║     Mode 2: Median hour   (typical operating condition)                     ║
║     Mode 3: Min risk hour (hardest — fewest ML predictions)                 ║
║     Mode 4: Held-out sites (3 sites never seen during training)             ║
║                                                                              ║
║   REQUIRES: step5_fixed.py to have run first                                ║
║             outputs/step4_pas_predictions.csv                               ║
║             outputs/pas_dataset.csv                                         ║
║             step4_results.json                                              ║
║             system_config.json                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timezone

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD CONFIG + DATA
# ─────────────────────────────────────────────────────────────────────────────
with open("system_config.json") as f: CFG = json.load(f)

LAMBDA              = CFG["antenna_array"]["LAMBDA"]
M                   = CFG["antenna_array"]["M"]
D                   = CFG["antenna_array"]["D"]
PT_W                = CFG["antenna_array"]["PT_W"]
R_M                 = CFG["geometry"]["R_M"]
ETA0                = CFG["physical_constants"]["ETA0"]
E_LIMIT_VPM         = CFG["emf_limits"]["E_LIMIT_VPM"]
GAMMA_DESIGN_TARGET = CFG["fpga_quantization"]["GAMMA_DESIGN_TARGET"]
TAU                 = CFG["risk_functional"]["TAU"]

NULL_DEPTH      = 1.0 / GAMMA_DESIGN_TARGET
MAX_CONSTRAINTS = M // 2 - 1   # 7 for M=16
DESIRED_EXCL    = 15.0

pred_df = pd.read_csv("outputs/step4_pas_predictions.csv")
base_df = pd.read_csv("outputs/pas_dataset.csv")

# Per-site metadata
site_meta = {}
for site_id, grp in base_df.groupby("site_id"):
    row = grp.iloc[0]
    site_meta[site_id] = {
        "desired_deg":     float(row["desired_deg"]) if "desired_deg" in grp.columns else 0.0,
        "interferer_degs": json.loads(row["interferer_degs_json"]) if "interferer_degs_json" in grp.columns else [],
        "fold":            int(row["fold"]) if "fold" in grp.columns else -1,
    }

all_sites  = pred_df["site_id"].unique().tolist()

# Held-out sites = fold 4 sites (never used in final model training)
held_out_sites = [s for s in all_sites
                  if site_meta.get(s, {}).get("fold", -1) == 4]
# Fallback: last 3 sites if fold not available
if len(held_out_sites) == 0:
    held_out_sites = all_sites[-3:]

print("=" * 72)
print("  STEP 5b — MULTI-MODE EVALUATION")
print(f"  Total sites   : {len(all_sites)}")
print(f"  Held-out sites: {held_out_sites}")
print("=" * 72)

# ══════════════════════════════════════════════════════════════════════════════
#  PHYSICS FUNCTIONS  (same as step5_fixed.py)
# ══════════════════════════════════════════════════════════════════════════════

def steering_vector(theta_deg):
    n   = np.arange(M)
    k   = 2.0 * np.pi / LAMBDA
    psi = k * D * np.sin(np.deg2rad(theta_deg))
    return np.exp(1j * n * psi) / np.sqrt(M)

def array_gain(w, theta_deg):
    return float(M * abs(w.conj() @ steering_vector(theta_deg)) ** 2)

def power_density(w, theta_deg):
    return PT_W * array_gain(w, theta_deg) / (4.0 * np.pi * R_M ** 2)

def efield(w, theta_deg):
    return float(np.sqrt(2.0 * ETA0 * power_density(w, theta_deg)))

def estimate_covariance(desired_deg, interferer_degs, snr=10.0, inr=20.0):
    a_d = steering_vector(desired_deg)
    R   = (1.0 / snr) * np.eye(M, dtype=complex)
    R  += np.outer(a_d, a_d.conj())
    for ang in interferer_degs:
        a_i = steering_vector(ang)
        R  += 10 ** (inr / 10.0) * np.outer(a_i, a_i.conj())
    return R

def lcmv_weights(R, desired_deg, protected_degs):
    if len(protected_degs) == 0:
        return steering_vector(desired_deg)
    cols = [steering_vector(desired_deg)]
    for ang in protected_degs:
        cols.append(steering_vector(ang))
    C       = np.column_stack(cols)
    f       = np.array([1.0] + [NULL_DEPTH] * len(protected_degs), dtype=complex)
    epsilon = 1e-6 * np.trace(R).real / M
    R_reg   = R + epsilon * np.eye(M, dtype=complex)
    try:
        RiC  = np.linalg.solve(R_reg, C)
        G    = C.conj().T @ RiC
        if np.linalg.cond(G) > 1e10:
            return lcmv_weights(R, desired_deg, protected_degs[:-1])
        w = RiC @ np.linalg.solve(G, f)
    except np.linalg.LinAlgError:
        w = steering_vector(desired_deg)
    return w / (np.linalg.norm(w) + 1e-15)

def clean_angles(angles, desired_deg):
    angles  = [a for a in angles if abs(a - desired_deg) > DESIRED_EXCL]
    deduped = []
    for a in sorted(angles):
        if not any(abs(a - b) < 3.0 for b in deduped):
            deduped.append(a)
    return deduped[:MAX_CONSTRAINTS]

def compute_recall(gt_angles, ml_angles, tol=5.0):
    if len(gt_angles) == 0:
        return 1.0
    recalled = sum(any(abs(g - m) <= tol for m in ml_angles) for g in gt_angles)
    return recalled / len(gt_angles)

def evaluate_site(site_pred, desired_deg, interferer_degs, hour_select="peak"):
    """
    Evaluate one site under a given hour selection strategy.

    hour_select:
        "peak"   — hour with most ML-protected angles  (easiest)
        "median" — median risk hour                    (typical)
        "min"    — hour with fewest ML-protected angles (hardest)
    """
    ml_counts = (site_pred[site_pred["is_protected_ml"] == 1]
                 .groupby("hour_index")["theta_deg"].count())
    gt_counts = (site_pred[site_pred["is_protected_gt"] == 1]
                 .groupby("hour_index")["theta_deg"].count())

    if len(ml_counts) == 0:
        return None

    # Select hour based on mode
    if hour_select == "peak":
        chosen_hour = int(ml_counts.idxmax())
    elif hour_select == "median":
        chosen_hour = int(ml_counts.index[len(ml_counts) // 2])
    elif hour_select == "min":
        chosen_hour = int(ml_counts.idxmin())
    else:
        chosen_hour = int(ml_counts.idxmax())

    hour_data = site_pred[site_pred["hour_index"] == chosen_hour]

    ml_raw = sorted(hour_data[hour_data["is_protected_ml"] == 1]
                    ["theta_deg"].round(0).unique().tolist())
    gt_raw = sorted(hour_data[hour_data["is_protected_gt"] == 1]
                    ["theta_deg"].round(0).unique().tolist())

    ml_angles = clean_angles(ml_raw, desired_deg)
    gt_angles = clean_angles(gt_raw, desired_deg)

    if len(ml_angles) == 0: ml_angles = [desired_deg + 25.0]
    if len(gt_angles) == 0: gt_angles = [desired_deg + 25.0]

    # LCMV
    R_ml = estimate_covariance(desired_deg, interferer_degs)
    w_ml = lcmv_weights(R_ml, desired_deg, ml_angles)
    R_gt = estimate_covariance(desired_deg, interferer_degs)
    w_gt = lcmv_weights(R_gt, desired_deg, gt_angles)

    G_ml = round(10 * np.log10(array_gain(w_ml, desired_deg) + 1e-12), 2)
    G_gt = round(10 * np.log10(array_gain(w_gt, desired_deg) + 1e-12), 2)

    E_ml = [efield(w_ml, a) for a in ml_angles]
    E_gt = [efield(w_gt, a) for a in gt_angles]

    return {
        "hour":          chosen_hour,
        "ml_angles":     ml_angles,
        "gt_angles":     gt_angles,
        "ml_compliant":  all(e <= E_LIMIT_VPM for e in E_ml),
        "gt_compliant":  all(e <= E_LIMIT_VPM for e in E_gt),
        "G_ml_dBi":      G_ml,
        "G_gt_dBi":      G_gt,
        "gain_delta":    round(G_ml - G_gt, 3),
        "max_E_ml":      round(max(E_ml), 4),
        "max_E_gt":      round(max(E_gt), 4),
        "recall_0deg":   compute_recall(gt_angles, ml_angles, tol=0.0),
        "recall_1deg":   compute_recall(gt_angles, ml_angles, tol=1.0),
        "recall_2deg":   compute_recall(gt_angles, ml_angles, tol=2.0),
        "recall_3deg":   compute_recall(gt_angles, ml_angles, tol=3.0),
        "recall_5deg":   compute_recall(gt_angles, ml_angles, tol=5.0),
        "recall_10deg":  compute_recall(gt_angles, ml_angles, tol=10.0),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  RUN ALL 4 EVALUATION MODES
# ══════════════════════════════════════════════════════════════════════════════

MODES = [
    ("peak",        "Peak Hour",         all_sites,       "All 15 sites, peak risk hour"),
    ("median",      "Median Hour",       all_sites,       "All 15 sites, median risk hour"),
    ("min",         "Min Risk Hour",     all_sites,       "All 15 sites, lowest risk hour (hardest)"),
    ("peak",        "Held-Out Sites",    held_out_sites,  f"Sites {held_out_sites} only (unseen in training)"),
]

all_mode_results = {}

for mode_key, mode_name, sites_to_use, description in MODES:
    print(f"\n  ── {mode_name} ──")
    print(f"  {description}")
    print(f"  {'Site':<12} {'Hour':>6} {'Recall@0':>9} {'Recall@2':>9} "
          f"{'Recall@5':>9} {'GT gain':>8} {'ML gain':>8} {'Comply':>8}")
    print("  " + "-" * 75)

    mode_rows = []
    for site_id in sites_to_use:
        site_pred = pred_df[pred_df["site_id"] == site_id]
        meta      = site_meta.get(site_id, {"desired_deg": 0.0, "interferer_degs": []})
        res       = evaluate_site(site_pred,
                                  meta["desired_deg"],
                                  meta["interferer_degs"],
                                  hour_select=mode_key)
        if res is None:
            continue
        res["site_id"] = site_id
        mode_rows.append(res)

        print(f"  {site_id:<12} {res['hour']:>6} "
              f"{res['recall_0deg']:>9.3f} {res['recall_2deg']:>9.3f} "
              f"{res['recall_5deg']:>9.3f} "
              f"{res['G_gt_dBi']:>8.2f} {res['G_ml_dBi']:>8.2f} "
              f"{'OK' if res['ml_compliant'] else 'FAIL':>8}")

    if mode_rows:
        mdf = pd.DataFrame(mode_rows)
        print(f"\n  MEAN  "
              f"{'':>6} "
              f"{mdf['recall_0deg'].mean():>9.3f} "
              f"{mdf['recall_2deg'].mean():>9.3f} "
              f"{mdf['recall_5deg'].mean():>9.3f} "
              f"{mdf['G_gt_dBi'].mean():>8.2f} "
              f"{mdf['G_ml_dBi'].mean():>8.2f} "
              f"{mdf['ml_compliant'].mean()*100:>7.1f}%")
        all_mode_results[mode_name] = mdf


# ══════════════════════════════════════════════════════════════════════════════
#  RECALL SENSITIVITY TABLE
# ══════════════════════════════════════════════════════════════════════════════

print("\n\n" + "=" * 72)
print("  RECALL SENSITIVITY TABLE")
print("  Rows = evaluation mode  |  Columns = angular tolerance")
print("=" * 72)
print(f"\n  {'Mode':<20} {'0 deg':>8} {'1 deg':>8} {'2 deg':>8} "
      f"{'3 deg':>8} {'5 deg':>8} {'10 deg':>8} {'Comply':>8} {'Gain d':>8}")
print("  " + "-" * 80)

summary_rows = []
for mode_key, mode_name, sites_to_use, _ in MODES:
    if mode_name not in all_mode_results:
        continue
    mdf = all_mode_results[mode_name]
    row = {
        "Mode":        mode_name,
        "Recall@0":    round(mdf["recall_0deg"].mean(),  3),
        "Recall@1":    round(mdf["recall_1deg"].mean(),  3),
        "Recall@2":    round(mdf["recall_2deg"].mean(),  3),
        "Recall@3":    round(mdf["recall_3deg"].mean(),  3),
        "Recall@5":    round(mdf["recall_5deg"].mean(),  3),
        "Recall@10":   round(mdf["recall_10deg"].mean(), 3),
        "Compliance":  round(mdf["ml_compliant"].mean() * 100, 1),
        "GainDelta":   round((mdf["G_ml_dBi"] - mdf["G_gt_dBi"]).mean(), 2),
        "N_sites":     len(mdf),
    }
    summary_rows.append(row)
    print(f"  {mode_name:<20} "
          f"{row['Recall@0']:>8.3f} {row['Recall@1']:>8.3f} "
          f"{row['Recall@2']:>8.3f} {row['Recall@3']:>8.3f} "
          f"{row['Recall@5']:>8.3f} {row['Recall@10']:>8.3f} "
          f"{row['Compliance']:>7.1f}% {row['GainDelta']:>+8.2f}")

print("=" * 72)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("outputs/step5b_recall_sensitivity.csv", index=False)
print("\n  -> outputs/step5b_recall_sensitivity.csv")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT — RECALL SENSITIVITY + MODE COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

print("\n  Generating evaluation mode comparison plot ...")

tolerances  = [0, 1, 2, 3, 5, 10]
tol_labels  = ["0°", "1°", "2°", "3°", "5°", "10°"]
mode_colors = ["#1a6fba", "#2a9e47", "#e07b00", "#9b2226"]
mode_styles = ["-o", "-s", "-^", "-D"]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor("#ffffff")
fig.suptitle(
    "Step 5b — Multi-Mode Evaluation: Recall Sensitivity & Compliance\n"
    "Peak Hour vs Median Hour vs Min Risk Hour vs Held-Out Sites",
    color="#222222", fontsize=13, fontweight="bold")

def style(ax):
    ax.set_facecolor("#ffffff")
    ax.tick_params(colors="#222222", labelsize=9)
    for sp in ax.spines.values(): sp.set_color("#cccccc")
    ax.grid(color="#eeeeee", lw=0.7, zorder=0)

# ── Panel 1: Recall vs Tolerance curves ───────────────────────────────────────
ax = axes[0]
style(ax)
for i, (_, mode_name, _, _) in enumerate(MODES):
    if mode_name not in all_mode_results:
        continue
    mdf    = all_mode_results[mode_name]
    cols   = ["recall_0deg","recall_1deg","recall_2deg",
              "recall_3deg","recall_5deg","recall_10deg"]
    values = [mdf[c].mean() for c in cols]
    ax.plot(tolerances, values,
            mode_styles[i], color=mode_colors[i],
            lw=2.0, ms=7, label=mode_name, zorder=3)

ax.axhline(0.90, color="#d62728", lw=1.2, ls="--",
           alpha=0.8, label="Target 0.90")
ax.set_xlabel("Angular Tolerance [degrees]", color="#222222", fontsize=10)
ax.set_ylabel("Mean Recall",                  color="#222222", fontsize=10)
ax.set_title("Recall vs Angular Tolerance\n(steeper drop = harder evaluation)",
             color="#222222", fontsize=10)
ax.set_xticks(tolerances)
ax.set_xticklabels(tol_labels)
ax.set_ylim(0, 1.1)
ax.legend(facecolor="#ffffff", edgecolor="#cccccc",
          labelcolor="#222222", fontsize=8)

# ── Panel 2: EMF Compliance rate per mode ─────────────────────────────────────
ax = axes[1]
style(ax)
mode_names_plot = []
comply_rates    = []
for i, (_, mode_name, _, _) in enumerate(MODES):
    if mode_name not in all_mode_results:
        continue
    mdf = all_mode_results[mode_name]
    mode_names_plot.append(mode_name.replace(" ", "\n"))
    comply_rates.append(mdf["ml_compliant"].mean() * 100)

bars = ax.bar(range(len(mode_names_plot)), comply_rates,
              color=mode_colors[:len(mode_names_plot)],
              edgecolor="#cccccc", linewidth=0.5, alpha=0.85)
ax.axhline(100, color="#e07b00", lw=1.2, ls="--", alpha=0.7,
           label="100% target")
for bar, val in zip(bars, comply_rates):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", color="#222222",
            fontsize=10, fontweight="bold")
ax.set_xticks(range(len(mode_names_plot)))
ax.set_xticklabels(mode_names_plot, fontsize=8, color="#222222")
ax.set_ylim(0, 115)
ax.set_ylabel("ML-PAS EMF Compliance (%)", color="#222222", fontsize=10)
ax.set_title("EMF Compliance Rate\nAcross Evaluation Modes",
             color="#222222", fontsize=10)
ax.legend(facecolor="#ffffff", edgecolor="#cccccc",
          labelcolor="#222222", fontsize=8)

# ── Panel 3: Gain delta per mode ──────────────────────────────────────────────
ax = axes[2]
style(ax)
gain_deltas = []
for i, (_, mode_name, _, _) in enumerate(MODES):
    if mode_name not in all_mode_results:
        continue
    mdf = all_mode_results[mode_name]
    gain_deltas.append((mdf["G_ml_dBi"] - mdf["G_gt_dBi"]).mean())

bar_colors = ["#2a9e47" if d >= 0 else "#d62728" for d in gain_deltas]
bars = ax.bar(range(len(mode_names_plot)), gain_deltas,
              color=bar_colors, edgecolor="#cccccc",
              linewidth=0.5, alpha=0.85)
ax.axhline(0, color="#888888", lw=1.0, ls="--")
for bar, val in zip(bars, gain_deltas):
    offset = 0.05 if val >= 0 else -0.15
    ax.text(bar.get_x() + bar.get_width()/2,
            val + offset,
            f"{val:+.2f}", ha="center", color="#222222",
            fontsize=10, fontweight="bold")
ax.set_xticks(range(len(mode_names_plot)))
ax.set_xticklabels(mode_names_plot, fontsize=8, color="#222222")
ax.set_ylabel("Mean Gain Delta (ML - GT) [dBi]", color="#222222", fontsize=10)
ax.set_title("Mainlobe Gain Delta\n(positive = ML better than GT)",
             color="#222222", fontsize=10)

plt.tight_layout()
plt.savefig("outputs/step5b_mode_comparison.png",
            dpi=150, bbox_inches="tight", facecolor="#ffffff")
plt.close()
print("  -> Saved: outputs/step5b_mode_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
#  FINAL SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 72)
print("  STEP 5b — FINAL MULTI-MODE SUMMARY")
print("=" * 72)
print(f"\n  {'Mode':<20} {'Sites':>6} {'R@0deg':>8} {'R@2deg':>8} "
      f"{'R@5deg':>8} {'Comply':>8} {'GainD':>8}")
print("  " + "-" * 72)
for row in summary_rows:
    print(f"  {row['Mode']:<20} {row['N_sites']:>6} "
          f"{row['Recall@0']:>8.3f} {row['Recall@2']:>8.3f} "
          f"{row['Recall@5']:>8.3f} "
          f"{row['Compliance']:>7.1f}% {row['GainDelta']:>+8.2f}")
print("=" * 72)
print("\n  -> All outputs saved to outputs/")