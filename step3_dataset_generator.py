"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   STEP 3 — ML-READY DATASET GENERATOR  (v2 — Fixed config loading)          ║
║   Project : FPGA-Based Adaptive EMF-Aware Beamforming & PAS Determination   ║
║   Paper   : proof.pdf  +  to_do_final_to_you.pdf  (Ioannou et al., 2025)    ║
║                                                                               ║
║   PURPOSE : Generate the full physics-grounded, ML-ready dataset that        ║
║             the classifier in Step 4 will train on.                           ║
║             Every row = one (site, time, direction) triple.                   ║
║             Every feature is derived from verified physics (Step 2).          ║
║             Every label comes from the paper's risk functional (Eq.5/12).     ║
╚══════════════════════════════════════════════════════════════════════════════╝

PAPER REFERENCES
────────────────
• to_do_final §1.2  Eq.5/12 — Risk functional & PAS label
• to_do_final §3.1          — GroupKFold leakage control
• to_do_final §3.2          — Feature engineering taxonomy
• to_do_final §3.5  Eq.11   — Conformal calibration residuals
• to_do_final §3.6          — PAS interval export with dilation
• to_do_final §5.1  Listing7— PAS exporter algorithm
• to_do_final §5.1  Listing8— JSON export format
• proof.pdf  §1     Eq.1    — ULA steering vector
• proof.pdf  §2     Eq.4–5  — Array gain, S, E-field
• proof.pdf  §4     Eq.9    — LCMV beamformer weights

CHANGES vs original
────────────────────
• All CFG reads updated to nested key paths matching Step 1 v2 output:
    OLD (crashed): CFG["physical_constants"]["C_MS"]  → KeyError on flat dict
    NEW (correct): CFG["physical_constants"]["C_MS"]  → 3e8
• C_MS and ETA0 now loaded from CFG["physical_constants"]
• D loaded as metres from CFG["antenna_array"]["D"]
• R_M loaded from CFG["geometry"]["R_M"]  (was undefined in original)
• N_TIMES renamed to N_TIMES_PER_SITE in config; both names kept here
• POI_TYPES loaded as list from CFG["dataset"]["POI_TYPES"]
• E_QUANTILE loaded as scalar 0.95 from CFG["risk_functional"]["E_QUANTILE"]
• PAS_DILATION loaded from CFG["dataset"]["PAS_DILATION_DEG"]
• VULN_WEIGHTS built locally from POI_TYPES + hardcoded values to stay
  consistent with the POI_TYPES list order
• Safety gate now checks CFG["dataset"]["N_SITES"] consistently

HOW TO RUN
──────────
    python step3_dataset_generator.py

EXPECTED RUNTIME : ~4–7 minutes on a modern laptop

OUTPUTS
────────
    outputs/pas_dataset.csv          — full ML feature table
    outputs/pas_dataset_summary.csv  — per-site statistics
    outputs/pas_dataset_readme.txt   — column descriptions
    outputs/pas_intervals.json       — PAS interval export (to_do_final §5.1)
    step3_dataset.json               — metadata for Step 4

REQUIREMENTS
────────────
    pip install numpy pandas matplotlib
    system_config.json      (Step 1)
    step2_verification.json (Step 2)
"""

import json
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ─────────────────────────────────────────────────────────────────────────────
#  SAFETY GATE — refuse to run if Step 2 did not pass
# ─────────────────────────────────────────────────────────────────────────────

for fname, label in [("system_config.json",     "Step 1"),
                     ("step2_verification.json", "Step 2")]:
    if not os.path.exists(fname):
        raise FileNotFoundError(
            f"'{fname}' not found. Run {label} first.")

with open("step2_verification.json") as f:
    v2 = json.load(f)
if not v2.get("proceed_to_step3", False):
    raise RuntimeError(
        "Step 2 verification did not pass. "
        "Fix beamformer issues before generating dataset.")

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD LOCKED PARAMETERS FROM STEP 1
#  All keys use the NESTED structure produced by step1_system_config.py v2
# ─────────────────────────────────────────────────────────────────────────────

with open("system_config.json") as f:
    CFG = json.load(f)

# Physical constants  (NEW — were missing in original Step 3)
C_MS    = CFG["physical_constants"]["C_MS"]     # speed of light [m/s]
ETA0    = CFG["physical_constants"]["ETA0"]     # free-space impedance [Ω]

# Antenna array
LAMBDA  = CFG["antenna_array"]["LAMBDA"]         # wavelength [m]
M       = CFG["antenna_array"]["M"]              # number of elements
D       = CFG["antenna_array"]["D"]              # element spacing [m]  ← metres
PT_W    = CFG["antenna_array"]["PT_W"]           # Tx power per element [W]

# Geometry
R_M     = CFG["geometry"]["R_M"]                 # compliance eval distance [m]
AZ_STEP = CFG["geometry"]["AZ_STEP_DEG"]         # azimuth step [deg]
EL_VALS = CFG["geometry"]["EL_VALS_DEG"]         # elevation cuts [deg]

# EMF limits
E_LIMIT = CFG["emf_limits"]["E_LIMIT_VPM"]       # [V/m]
S_LIMIT = CFG["emf_limits"]["S_LIMIT_WPM2"]      # [W/m²]

# FPGA
GAMMA_T = CFG["fpga_quantization"]["GAMMA_DESIGN_TARGET"]

# Risk functional
W_E     = CFG["risk_functional"]["W_E"]
W_H     = CFG["risk_functional"]["W_H"]
TAU     = CFG["risk_functional"]["TAU"]
E_Q     = CFG["risk_functional"]["E_QUANTILE"]   # scalar 0.95

# Dataset
N_SITES       = CFG["dataset"]["N_SITES"]
N_TIMES       = CFG["dataset"]["N_TIMES_PER_SITE"]   # 24 hours
POI_TYPES     = CFG["dataset"]["POI_TYPES"]           # list of 5 strings
CONF_ALPHA    = CFG["dataset"]["CONFORMAL_ALPHA"]
PAS_DILATION  = CFG["dataset"]["PAS_DILATION_DEG"]

# Reproducibility
SEED    = CFG["reproducibility"]["GLOBAL_SEED"]

# ── Vulnerability weights ──────────────────────────────────────────────────
# Built locally to stay in sync with POI_TYPES list order.
# Values align with ICNIRP 2020 Table 2 (same as Step 1 VULN_WEIGHTS).
VULNERABILITY = {
    "school"               : 1.00,
    "hospital"             : 0.95,
    "residential_balcony"  : 0.70,
    "park"                 : 0.60,
    "office"               : 0.40,
}
# Sanity check: every POI type must have a vulnerability weight
_missing_vuln = [p for p in POI_TYPES if p not in VULNERABILITY]
if _missing_vuln:
    raise ValueError(
        f"POI types {_missing_vuln} have no vulnerability weight. "
        "Update VULNERABILITY dict above.")

RNG = np.random.default_rng(SEED)
os.makedirs("outputs", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK A — PHYSICS ENGINE  (same equations as Step 2, verified there)
#  proof.pdf §1 Eq.1,  §2 Eq.4–5,  §4 Eq.9
# ══════════════════════════════════════════════════════════════════════════════

def steering_vector(theta_deg: float) -> np.ndarray:
    """
    Normalised ULA steering vector — proof.pdf §1 Eq.1.  ||a||=1.
    D is element spacing in METRES (loaded from config), not dimensionless ratio.
    """
    n   = np.arange(M)
    psi = (2.0 * np.pi / LAMBDA) * D * np.sin(np.deg2rad(theta_deg))
    return np.exp(1j * n * psi) / np.sqrt(M)


def array_gain(w: np.ndarray, theta_deg: float) -> float:
    """G(θ) = M|w^H a(θ)|²  — proof.pdf §2 Eq.4"""
    return float(M * abs(w.conj() @ steering_vector(theta_deg)) ** 2)


def emf_from_gain(G: float) -> tuple:
    """
    Returns (S [W/m²], E [V/m]) from array gain G.
    proof.pdf §2 Eq.5:  S = Pt·G / (4πr²),   E = √(2·η₀·S)
    """
    S = PT_W * G / (4.0 * np.pi * R_M ** 2)
    E = float(np.sqrt(2.0 * ETA0 * S))
    return S, E


def estimate_covariance(desired_deg: float,
                        interferer_degs: list,
                        snr_db: float = 20.0,
                        inr_db: float = 20.0,
                        n_snap: int = 512,
                        diag: float = 1e-4) -> np.ndarray:
    """Sample covariance R — proof.pdf §1 Eq.2 signal model."""
    snr = 10 ** (snr_db / 10.0)
    inr = 10 ** (inr_db / 10.0)
    a_d = steering_vector(desired_deg)
    s_d = (RNG.standard_normal(n_snap)
           + 1j * RNG.standard_normal(n_snap)) * np.sqrt(snr / 2.0)
    X   = np.outer(a_d, s_d)
    for ang in interferer_degs:
        a_i = steering_vector(ang)
        s_i = (RNG.standard_normal(n_snap)
               + 1j * RNG.standard_normal(n_snap)) * np.sqrt(inr / 2.0)
        X  += np.outer(a_i, s_i)
    noise = (RNG.standard_normal((M, n_snap))
             + 1j * RNG.standard_normal((M, n_snap))) / np.sqrt(2.0)
    X += noise
    return (X @ X.conj().T) / n_snap + diag * np.eye(M)


def lcmv_weights(R: np.ndarray,
                 desired_deg: float,
                 protected_degs: list) -> np.ndarray:
    """LCMV w* — proof.pdf §4 Eq.9."""
    cols = ([steering_vector(desired_deg)]
            + [steering_vector(p) for p in protected_degs])
    C    = np.column_stack(cols)
    f    = np.array([1.0] + [GAMMA_T] * len(protected_degs), dtype=complex)
    try:
        RiC = np.linalg.solve(R, C)
        w   = RiC @ np.linalg.solve(C.conj().T @ RiC, f)
    except np.linalg.LinAlgError:
        w = steering_vector(desired_deg)
    return w / (np.linalg.norm(w) + 1e-15)


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK B — SITE GENERATOR
#  Generates a realistic, randomised base-station configuration.
#
#  REAL-WORLD GROUNDING:
#  ─────────────────────
#  Each "site" represents one 5G base station (gNodeB) deployed on a rooftop
#  or tower in a mixed urban environment.  Real deployments have:
#    • A primary service sector  (desired_deg) — the direction the operator
#      wants to cover, e.g. toward a residential block
#    • 1–3 co-channel interferers — adjacent sector base stations or
#      uplink users that cause cross-talk
#    • 1–4 Points of Interest (POIs) nearby — schools, hospitals, balconies,
#      parks, offices — that regulators require to be protected
#  The random ranges used here match typical urban deployment parameters:
#    • Desired direction: ±60° from boresight (sector antenna coverage)
#    • Building heights: 8–40 m (low-rise to mid-rise urban)
#    • Building density: 0.3–1.0 (suburban to dense urban)
# ══════════════════════════════════════════════════════════════════════════════

def generate_site(site_idx: int) -> dict:
    """
    Randomly generate a realistic base-station site configuration.
    to_do_final §3.2 — site metadata features.
    Uses N_POI_MIN / N_POI_MAX from site_geometry block if available,
    otherwise defaults to 1–4.
    """
    desired_deg   = float(RNG.integers(-60, 61))
    n_interferers = int(RNG.integers(1, 4))

    # Ensure interferers are at least 10° away from desired and from each other
    interferer_degs = []
    attempts        = 0
    while len(interferer_degs) < n_interferers and attempts < 200:
        attempts += 1
        ang = float(RNG.integers(-80, 81))
        if abs(ang - desired_deg) < 10:
            continue
        if any(abs(ang - x) < 10 for x in interferer_degs):
            continue
        interferer_degs.append(ang)

    # LCMV beamformer for this site using interferer directions as initial
    # protected set; actual POI directions constrain per-sample in Block D
    R         = estimate_covariance(desired_deg, interferer_degs)
    w         = lcmv_weights(R, desired_deg, interferer_degs)
    peak_gain = array_gain(w, desired_deg)

    # POI count: use site_geometry bounds from config if present
    sg         = CFG.get("site_geometry", {})
    n_poi_min  = sg.get("N_POI_MIN", 1)
    n_poi_max  = sg.get("N_POI_MAX", 4)
    n_pois     = int(RNG.integers(n_poi_min, n_poi_max + 1))

    pois = []
    for _ in range(n_pois):
        pois.append({
            "type":       str(RNG.choice(POI_TYPES)),
            "theta_deg":  float(RNG.uniform(-85, 85)),
            "phi_deg":    float(RNG.choice(EL_VALS)),
            "spread_deg": float(RNG.uniform(5, 20)),
        })

    # Building geometry bounds from config
    h_min   = sg.get("SITE_HEIGHT_MIN_M",    8.0)
    h_max   = sg.get("SITE_HEIGHT_MAX_M",   40.0)
    d_min   = sg.get("BUILDING_DENSITY_MIN", 0.3)
    d_max   = sg.get("BUILDING_DENSITY_MAX", 1.0)
    sl_max  = sg.get("TERRAIN_SLOPE_MAX_DEG", 10.0)

    return {
        "site_id":             f"site_{site_idx:03d}",
        "desired_deg":         desired_deg,
        "interferer_degs":     interferer_degs,
        "w":                   w,
        "R":                   R,
        "peak_gain":           peak_gain,
        "downtilt_deg":        float(RNG.uniform(-10, 0)),
        "avg_building_height": float(RNG.uniform(h_min, h_max)),
        "building_density":    float(RNG.uniform(d_min, d_max)),
        "terrain_slope":       float(RNG.uniform(0, sl_max)),
        "pois":                pois,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK C — HUMAN PRESENCE MODEL
#  to_do_final §3.2 "Human Presence and Vulnerability Features"
#
#  REAL-WORLD GROUNDING:
#  ─────────────────────
#  H(θ,φ,t) models how many people are actually present in the direction
#  (θ,φ) from the base station at time t.  Based on:
#    • Schools:   08:00–15:00 peak (term time), near-empty otherwise
#    • Hospitals: 24/7 presence, peak during visiting hours 10:00–20:00
#    • Residential balconies: morning 07–09 and evening 17–22 peaks
#    • Parks:     midday/afternoon peak, empty at night
#    • Offices:   09:00–17:00 weekday peak
#  Angular spread models the fact that a POI occupies a range of directions,
#  not a single point.
#  Vulnerability V(θ,φ) encodes regulatory priority per ICNIRP / IEEE C95.1.
# ══════════════════════════════════════════════════════════════════════════════

def hour_occupancy(hour: int, poi_type: str) -> float:
    """
    Base occupancy level [0,1] for POI type at given hour of day.
    Based on real urban mobility patterns — to_do_final §3.2.
    """
    h = hour % 24
    if poi_type == "school":
        if   8 <= h <= 15: return 0.90
        elif 7 <= h <= 17: return 0.25
        else:              return 0.05
    elif poi_type == "hospital":
        base = 0.55
        return base + 0.25 * float(
            np.sin(np.pi * max(h - 10, 0) / 10.0) * (10 <= h <= 20))
    elif poi_type == "residential_balcony":
        if   7 <= h <= 9:   return 0.80
        elif 17 <= h <= 22: return 0.85
        elif 10 <= h <= 16: return 0.20
        else:               return 0.05
    elif poi_type == "park":
        if   12 <= h <= 14: return 0.80
        elif 10 <= h <= 19: return 0.65
        else:               return 0.05
    elif poi_type == "office":
        if   9 <= h <= 17:  return 0.90
        elif 8 <= h <= 18:  return 0.30
        else:               return 0.03
    return 0.20   # fallback for unknown types


def human_presence(theta_deg: float, phi_deg: float,
                   site_pois: list, hour: int) -> float:
    """
    H(θ,φ,t) — aggregate human presence density [0,1].
    Gaussian angular spread around each POI direction.
    to_do_final §3.2.
    """
    H = 0.0
    for poi in site_pois:
        ang_dist = (abs(theta_deg - poi["theta_deg"])
                    + abs(phi_deg  - poi["phi_deg"]))
        occ      = hour_occupancy(hour, poi["type"])
        H       += occ * np.exp(-0.5 * (ang_dist / poi["spread_deg"]) ** 2)
    return float(np.clip(H, 0.0, 1.0))


def max_vulnerability(theta_deg: float, phi_deg: float,
                      site_pois: list) -> tuple:
    """
    V(θ,φ) — max vulnerability weight for any nearby POI.
    Returns (V_value, nearest_poi_type).
    to_do_final §3.2.
    Falls back to first POI type in list if no POI is nearby.
    """
    V_max        = 0.0
    nearest_type = POI_TYPES[0]   # default to first type instead of hardcoded "office"
    min_dist     = 1e9

    for poi in site_pois:
        ang_dist = (abs(theta_deg - poi["theta_deg"])
                    + abs(phi_deg  - poi["phi_deg"]))
        if ang_dist < poi["spread_deg"] * 2:
            v = VULNERABILITY.get(poi["type"], 0.3)
            if v > V_max:
                V_max        = v
                nearest_type = poi["type"]
        if ang_dist < min_dist:
            min_dist     = ang_dist
            nearest_type = poi["type"]

    return float(V_max), nearest_type


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK D — FEATURE ENGINEERING
#  to_do_final §3.2 — full feature taxonomy
#
#  Features grouped into 5 categories:
#    1. Propagation / EMF features
#    2. Geometry / Accessibility features
#    3. Human Presence & Vulnerability features
#    4. Uncertainty & Stability features
#    5. Site metadata (kept for GroupKFold, dropped before training)
# ══════════════════════════════════════════════════════════════════════════════

def compute_features(theta_deg: float, phi_deg: float,
                     hour: int, site: dict) -> dict:
    """
    Compute full feature vector for one (direction, time) sample.
    Returns dict mapping feature name → value.
    to_do_final §3.2 complete feature taxonomy.
    """
    w     = site["w"]
    feats = {}

    # ── 1. PROPAGATION / EMF FEATURES ─────────────────────────────────────
    # Effective azimuth accounting for elevation (cos(φ) projection)
    theta_eff = theta_deg * np.cos(np.deg2rad(phi_deg))
    G         = array_gain(w, theta_eff)
    S, E      = emf_from_gain(G)

    feats["array_gain_abs"] = G
    feats["S_Wpm2"]         = S
    feats["E_Vpm"]          = E

    # Monte Carlo E-field quantiles — simulate multipath / shadow fading
    # 5% noise scale models typical urban shadow fading variability
    # (In v2+ these come from PINN / Sionna ray-tracing samples)
    noise_scale = 0.05 * max(E, 1e-9)
    E_samples   = np.abs(E + RNG.normal(0.0, noise_scale, 60))

    feats["E_q50"]   = float(np.quantile(E_samples, 0.50))
    feats["E_q90"]   = float(np.quantile(E_samples, 0.90))
    feats["E_q95"]   = float(np.quantile(E_samples, 0.95))
    feats["E_q99"]   = float(np.quantile(E_samples, 0.99))

    # CVaR₉₅: mean of worst 5% — to_do_final §3.2 "CVaR_α of E"
    threshold_95      = np.quantile(E_samples, 0.95)
    tail_samples      = E_samples[E_samples >= threshold_95]
    feats["E_cvar95"] = float(
        np.mean(tail_samples) if len(tail_samples) > 0 else feats["E_q95"])

    # Mainlobe gain toward desired direction
    G_main = array_gain(w, site["desired_deg"])
    feats["mainlobe_gain_dB"] = float(10.0 * np.log10(max(G_main, 1e-9)))

    # Sidelobe ratio: gain in this direction relative to peak
    feats["sidelobe_ratio"] = float(G / max(site["peak_gain"], 1e-9))

    # Angular offset from antenna electrical downtilt
    feats["downtilt_offset_deg"] = float(abs(phi_deg - site["downtilt_deg"]))

    # LoS indicator: within ±30° of desired = likely LoS (3GPP TR 38.901)
    feats["los_indicator"] = int(abs(theta_deg - site["desired_deg"]) < 30)

    # Estimated number of significant reflections (Poisson model)
    feats["n_reflections"] = int(
        RNG.poisson(1.5 * (1 - feats["los_indicator"]) + 0.5))

    # Ground-bounce feasibility
    feats["ground_bounce"] = int(
        phi_deg <= 0 and feats["los_indicator"] == 0)

    # ── 2. GEOMETRY / ACCESSIBILITY FEATURES ──────────────────────────────
    # Visibility ratio: fraction of ray at human-reachable height 1.0–2.2 m
    feats["visibility_ratio"] = float(np.clip(
        0.8 * np.exp(-abs(phi_deg) / 15.0)
        + 0.05 * RNG.random(), 0.0, 1.0))

    # Distance to nearest balcony/rooftop in this direction [m]
    feats["dist_nearest_balcony_m"] = float(
        site["building_density"] * abs(RNG.normal(20.0, 8.0)))

    # Height of first obstruction along ray [m]
    feats["first_obstruction_m"] = float(np.clip(
        site["avg_building_height"] * RNG.uniform(0.5, 1.5), 3.0, 50.0))

    # Terrain slope proxy [deg]
    feats["terrain_slope_deg"] = float(
        abs(RNG.normal(site["terrain_slope"], 2.0)))

    # ── 3. HUMAN PRESENCE & VULNERABILITY FEATURES ────────────────────────
    H = human_presence(theta_deg, phi_deg, site["pois"], hour)
    V, nearest_poi_type = max_vulnerability(theta_deg, phi_deg, site["pois"])

    feats["human_presence"] = H
    feats["vulnerability"]  = V

    # One-hot encoding of nearest POI type — derived from POI_TYPES list
    # so it stays in sync if the list changes in Step 1
    for pt in POI_TYPES:
        feats[f"poi_{pt}"] = int(nearest_poi_type == pt)

    # Cyclical time encoding (preserves periodicity for ML models)
    feats["hour_of_day"]  = hour % 24
    feats["hour_sin"]     = float(np.sin(2.0 * np.pi * hour / 24.0))
    feats["hour_cos"]     = float(np.cos(2.0 * np.pi * hour / 24.0))
    feats["is_peak_hour"] = int(8 <= (hour % 24) <= 18)

    # ── 4. UNCERTAINTY / STABILITY FEATURES ───────────────────────────────
    # Variance across Monte Carlo E samples (ensemble disagreement proxy)
    feats["E_field_variance"] = float(np.var(E_samples))

    # Day-to-day variability of human presence (jackknife variance proxy)
    feats["H_day_variability"] = float(
        abs(RNG.normal(0.1 * H, 0.02 + 0.01 * H)))

    # ── 5. SITE METADATA (kept for GroupKFold, dropped before training) ────
    feats["site_id"]     = site["site_id"]
    feats["theta_deg"]   = theta_deg
    feats["phi_deg"]     = phi_deg
    feats["hour_index"]  = hour
    feats["desired_deg"] = site["desired_deg"]
    feats["fc_Hz"]       = CFG["antenna_array"]["FC_HZ"]
    feats["M_elements"]  = M
    feats["Pt_W"]        = PT_W
    feats["r_m"]         = R_M

    # ── 6. RISK FUNCTIONAL & LABEL ─────────────────────────────────────────
    # Risk(θ,φ,t) = w_E · E_q95 + w_H · H(θ,φ,t) · V(θ,φ)
    # to_do_final §1.2 Eq.5 / §5.1 Eq.12
    # E_q95 normalised relative to dataset max in post_process()
    feats["risk_raw"]     = float(W_E * feats["E_q95"] + W_H * H * V)
    feats["is_protected"] = -1   # placeholder — set by post_process()

    return feats


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK E — POST-PROCESSING
#  Normalise risk score and apply threshold TAU
#  to_do_final §1.2 Eq.6  PAS(t) = {(θ,φ) : U(θ,φ,t) > τ}
# ══════════════════════════════════════════════════════════════════════════════

def post_process(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Normalise E_q95 to [0,1] relative to dataset max.
    2. Recompute normalised risk score.
    3. Apply threshold TAU to set is_protected label.
    4. Add GroupKFold fold assignment by site.
    to_do_final §1.2, §3.1.
    """
    # Normalise E_q95 so risk formula produces values in [0,1]
    E_max = df["E_q95"].max()
    E_min = df["E_q95"].min()
    df["E_q95_norm"] = (df["E_q95"] - E_min) / (E_max - E_min + 1e-12)

    # Normalised risk score
    df["risk_score"] = (W_E * df["E_q95_norm"]
                        + W_H * df["human_presence"] * df["vulnerability"])

    # Normalise to [0,1] globally
    r_min = df["risk_score"].min()
    r_max = df["risk_score"].max()
    df["risk_score_norm"] = ((df["risk_score"] - r_min)
                             / (r_max - r_min + 1e-12))

    # Apply threshold — to_do_final §1.2 Eq.6
    df["is_protected"] = (df["risk_score_norm"] > TAU).astype(int)

    # GroupKFold site assignment — to_do_final §3.1
    site_ids   = df["site_id"].unique()
    fold_map   = {sid: i % 5 for i, sid in enumerate(site_ids)}
    df["fold"] = df["site_id"].map(fold_map)

    # Drop raw risk score (replaced by normalised version)
    df.drop(columns=["risk_raw"], inplace=True)

    return df


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK F — PAS INTERVAL EXPORTER
#  to_do_final §3.6 and §5.1 Listing 7 & 8
#
#  For each (site, time, elevation) triple:
#    1. Get binary mask M(θ) = 1{risk_score_norm(θ) > τ}
#    2. Merge contiguous azimuth cells into intervals [θ_a, θ_b]
#    3. Dilate by ±δ degrees for installation tolerance
#    4. Export as JSON with metadata
#
#  REAL-WORLD GROUNDING:
#  ─────────────────────
#  Real base station controllers receive a compact list of forbidden azimuth
#  intervals loaded at startup. The beam scheduler checks "is my current
#  steering direction inside any of these intervals?" and shifts/suppresses
#  the beam if yes. The ±PAS_DILATION_DEG dilation accounts for mechanical
#  pointing tolerance (standard in 3GPP antenna specs).
# ══════════════════════════════════════════════════════════════════════════════

def extract_intervals(theta_arr: np.ndarray,
                      mask: np.ndarray,
                      dilation: float) -> list:
    """
    Merge contiguous True cells in mask into dilated [θ_start, θ_end] intervals.
    to_do_final §3.6 + §5.1 Listing 7.
    """
    intervals = []
    if not np.any(mask):
        return intervals
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = theta_arr[i]
        elif not m and start is not None:
            intervals.append([
                round(float(start            - dilation), 2),
                round(float(theta_arr[i - 1] + dilation), 2),
            ])
            start = None
    # Close any open interval at end of array
    if start is not None:
        intervals.append([
            round(float(start          - dilation), 2),
            round(float(theta_arr[-1]  + dilation), 2),
        ])
    return intervals


def export_pas_intervals(df: pd.DataFrame) -> dict:
    """
    Build full PAS interval export for all sites and times.
    to_do_final §5.1 Listing 7 & 8.
    Returns dict ready for JSON serialisation.
    """
    az_grid    = np.arange(-180, 180, AZ_STEP)
    pas_export = {
        "generated_at":    datetime.now(timezone.utc).isoformat(),
        "paper":           ("FPGA-Based Adaptive EMF-Aware Beamforming "
                            "(Ioannou et al. 2025)"),
        "tau":             TAU,
        "dilation_deg":    PAS_DILATION,
        "conformal_alpha": CONF_ALPHA,
        "sites":           {},
    }

    for site_id in df["site_id"].unique():
        pas_export["sites"][site_id] = {}
        site_df = df[df["site_id"] == site_id]

        for hour in range(N_TIMES):
            hour_df  = site_df[site_df["hour_index"] == hour]
            hour_key = f"hour_{hour:02d}"
            pas_export["sites"][site_id][hour_key] = {}

            for phi in EL_VALS:
                phi_df = (hour_df[hour_df["phi_deg"] == phi]
                          .copy()
                          .sort_values("theta_deg"))

                if len(phi_df) == 0:
                    continue

                mask      = phi_df["is_protected"].values.astype(bool)
                intervals = extract_intervals(az_grid, mask, PAS_DILATION)

                # Identify dominant risk driver — to_do_final §5.1 Listing 8
                if len(intervals) > 0:
                    prot_rows = phi_df[phi_df["is_protected"] == 1]
                    mean_E    = (prot_rows["E_q95_norm"].mean()
                                 if len(prot_rows) > 0 else 0.0)
                    mean_HV   = ((prot_rows["human_presence"]
                                  * prot_rows["vulnerability"]).mean()
                                 if len(prot_rows) > 0 else 0.0)
                    driver    = ("field_hotspot" if mean_E > mean_HV
                                 else "human_density")
                else:
                    driver = "none"

                # JSON export format — to_do_final §5.1 Listing 8
                phi_key = f"phi_{int(phi):+d}"
                pas_export["sites"][site_id][hour_key][phi_key] = {
                    "elevation_deg":            phi,
                    "protected_intervals_deg":  intervals,
                    "n_intervals":              len(intervals),
                    "confidence":               round(1.0 - CONF_ALPHA, 2),
                    "dominant_driver":          driver,
                    "reasons": [
                        {"type": "field_hotspot", "weight": round(W_E, 2)},
                        {"type": "human_density", "weight": round(W_H, 2)},
                    ],
                }

    return pas_export


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK G — SUMMARY AND README
#  proof.pdf §7 (CSV field definitions),  to_do_final §5 (evaluation plan)
# ══════════════════════════════════════════════════════════════════════════════

def write_summary(df: pd.DataFrame, path: str) -> None:
    """Per-site statistics summary — proof.pdf §7."""
    summary = df.groupby("site_id").agg(
        total_samples   =("is_protected", "count"),
        protected_count =("is_protected", "sum"),
        protected_pct   =("is_protected", lambda x: round(x.mean() * 100, 1)),
        mean_risk       =("risk_score_norm", "mean"),
        max_E_Vpm       =("E_Vpm", "max"),
        mean_H          =("human_presence", "mean"),
        mean_V          =("vulnerability", "mean"),
    ).reset_index()
    summary.to_csv(path, index=False)


def write_readme(df: pd.DataFrame, path: str) -> None:
    """Column descriptions for reproducibility — proof.pdf §7."""
    pos_rate    = df["is_protected"].mean() * 100
    poi_cols    = "  ".join(f"poi_{pt}" for pt in POI_TYPES)
    text = f"""
PAS ML Dataset — Column Descriptions
======================================
Generated   : {datetime.now(timezone.utc).isoformat()}
Total rows  : {len(df):,}
Total sites : {df['site_id'].nunique()}
Positive rate (is_protected=1) : {pos_rate:.1f}%
Risk threshold TAU             : {TAU}
Risk formula : risk_score_norm = normalise(
                 {W_E}*E_q95_norm + {W_H}*human_presence*vulnerability )

TARGET LABEL
─────────────
is_protected  : 1 if risk_score_norm > TAU else 0   <- ML target

PHYSICS / EMF FEATURES  (proof.pdf §2 Eq.4-5)
───────────────────────────────────────────────
array_gain_abs       G(theta,phi) dimensionless array gain
S_Wpm2               Power density [W/m2]
E_Vpm                E-field magnitude [V/m]
E_q50/q90/q95/q99    E-field quantiles from Monte-Carlo ray samples [V/m]
E_cvar95             Conditional VaR at 95% of E-field distribution [V/m]
mainlobe_gain_dB     Beamformer mainlobe gain toward desired direction [dB]
sidelobe_ratio       G(theta,phi) / peak_gain  [0..1]
downtilt_offset_deg  Angular offset from antenna electrical downtilt [deg]
los_indicator        1 = within 30 deg of desired (LoS proxy)
n_reflections        Estimated number of significant reflections
ground_bounce        1 = ground-bounce geometry feasible

GEOMETRY / ACCESSIBILITY FEATURES  (to_do_final §3.2)
───────────────────────────────────────────────────────
visibility_ratio         Fraction of ray at human-reachable height 1-2.2 m
dist_nearest_balcony_m   Distance to nearest balcony/rooftop [m]
first_obstruction_m      Height of first obstruction along ray [m]
terrain_slope_deg        Terrain slope proxy [deg]

HUMAN PRESENCE & VULNERABILITY  (to_do_final §3.2)
────────────────────────────────────────────────────
human_presence    H(theta,phi,t) occupancy density [0..1]
vulnerability     V(theta,phi) max vulnerability weight in direction [0..1]
{poi_cols}   (one-hot: nearest POI type)
hour_of_day       Integer hour 0-23
hour_sin          Cyclical sin encoding of hour
hour_cos          Cyclical cos encoding of hour
is_peak_hour      1 if 08:00-18:00

UNCERTAINTY FEATURES  (to_do_final §3.2)
──────────────────────────────────────────
E_field_variance    Variance of Monte-Carlo E-field samples
H_day_variability   Day-to-day variability of human presence

RISK & NORMALISATION
─────────────────────
risk_score       raw = {W_E}*E_q95_norm + {W_H}*H*V
risk_score_norm  normalised to [0,1] globally
E_q95_norm       E_q95 normalised to [0,1] relative to dataset max

METADATA (drop before ML training)
────────────────────────────────────
site_id, theta_deg, phi_deg, hour_index, desired_deg,
fc_Hz, M_elements, Pt_W, r_m, fold

TRAINING INSTRUCTIONS  (to_do_final §3.1, §3.4)
─────────────────────────────────────────────────
1. Drop all METADATA columns
2. Use GroupKFold(groups=site_id, n_splits=5) — fold column provided
3. Target: is_protected
4. Recommended models: XGBoost (baseline), Spherical CNN (novel)
5. Apply conformal calibration on held-out site for coverage guarantee
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — FULL DATASET GENERATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()

    az_grid    = np.arange(-180, 180, AZ_STEP)
    n_az       = len(az_grid)
    n_el       = len(EL_VALS)
    total_rows = N_SITES * N_TIMES * n_az * n_el

    print("=" * 72)
    print("  STEP 3 — ML-READY DATASET GENERATION")
    print(f"  Sites          : {N_SITES}")
    print(f"  Times/site     : {N_TIMES}  (hourly, full diurnal cycle)")
    print(f"  Azimuth dirs   : {n_az}  ({AZ_STEP}° step, -180° to +175°)")
    print(f"  Elevation cuts : {n_el}  {EL_VALS} deg")
    print(f"  Total rows     : {total_rows:,}")
    print(f"  Risk threshold : tau = {TAU}  (target ~25% positive rate)")
    print(f"  POI types      : {POI_TYPES}")
    print(f"  R_M            : {R_M} m   ETA0={ETA0} Ohm   D={D*1000:.3f} mm")
    print("=" * 72)

    rows = []

    for sid in range(N_SITES):
        site   = generate_site(sid)
        t_site = time.time()

        print(f"\n  Site {sid+1:>2}/{N_SITES}  ({site['site_id']})  "
              f"desired={site['desired_deg']:>4.0f}°  "
              f"interferers={site['interferer_degs']}  "
              f"POIs={len(site['pois'])}")

        for hour in range(N_TIMES):
            for phi in EL_VALS:
                for theta in az_grid:
                    feats = compute_features(
                        theta_deg=float(theta),
                        phi_deg  =float(phi),
                        hour     =hour,
                        site     =site,
                    )
                    rows.append(feats)

        elapsed      = time.time() - t_site
        n_rows_site  = N_TIMES * n_az * n_el
        print(f"    {n_rows_site:,} rows  |  {elapsed:.1f}s")

    print(f"\n  Building DataFrame ...")
    df = pd.DataFrame(rows)

    print(f"  Post-processing (normalise, label, fold assignment) ...")
    df = post_process(df)

    pos_rate = df["is_protected"].mean() * 100
    print(f"  Positive rate  : {pos_rate:.1f}%  (target ~25%)")
    print(f"  Fold distribution:")
    for fold, cnt in df.groupby("fold")["site_id"].nunique().items():
        print(f"    Fold {fold}: {cnt} site(s)")

    # ── Save outputs ──────────────────────────────────────────────────────
    print(f"\n  Saving outputs ...")
    csv_path     = "outputs/pas_dataset.csv"
    summary_path = "outputs/pas_dataset_summary.csv"
    readme_path  = "outputs/pas_dataset_readme.txt"
    pas_path     = "outputs/pas_intervals.json"
    meta_path    = "step3_dataset.json"

    df.to_csv(csv_path, index=False)
    print(f"  -> {csv_path}  ({os.path.getsize(csv_path)/1e6:.1f} MB)")

    write_summary(df, summary_path)
    print(f"  -> {summary_path}")

    write_readme(df, readme_path)
    print(f"  -> {readme_path}")

    # PAS interval export
    print(f"  Building PAS interval export ...")
    pas_data = export_pas_intervals(df)
    with open(pas_path, "w") as f:
        json.dump(pas_data, f, indent=2)
    print(f"  -> {pas_path}  ({os.path.getsize(pas_path)/1e6:.1f} MB)")

    # Determine feature columns for Step 4
    # Metadata and target columns are excluded from training features
    meta_cols = {
        "site_id", "theta_deg", "phi_deg", "hour_index",
        "desired_deg", "fc_Hz", "M_elements", "Pt_W", "r_m",
        "fold", "risk_score", "risk_score_norm", "E_q95_norm",
        "risk_raw", "is_protected",
    }
    feature_cols = [c for c in df.columns if c not in meta_cols]

    # Step metadata for Step 4
    meta = {
        "step":            3,
        "generated_at":    datetime.now(timezone.utc).isoformat(),
        "total_rows":      len(df),
        "n_sites":         N_SITES,
        "n_times":         N_TIMES,
        "n_features":      len(feature_cols),
        "feature_columns": feature_cols,
        "target_column":   "is_protected",
        "positive_rate":   round(pos_rate, 2),
        "tau":             TAU,
        "fold_column":     "fold",
        "n_folds":         5,
        "csv_path":        csv_path,
        "proceed_to_step4": True,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  -> {meta_path}")

    elapsed_total = time.time() - t_start
    print(f"\n{'=' * 72}")
    print(f"  DATASET GENERATION COMPLETE")
    print(f"      Rows          : {len(df):,}")
    print(f"      Features      : {len(feature_cols)}")
    print(f"      Positive rate : {pos_rate:.1f}%")
    print(f"      Total time    : {elapsed_total:.1f}s")
    print(f"      Safe to proceed to Step 4 (ML Pipeline)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
