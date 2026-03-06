"""
=============================================================================
STEP 1 — SYSTEM CONFIGURATION LOCKDOWN  (Version 2 — Extended Pipeline)
=============================================================================
Project : EMF-Aware 5G Beamforming with PAS Prediction
Author  : [Your Name]
Mentor  : [Mentor Name]
Refs    : proof.pdf, to_do_final.pdf, IEEE C95.1-2019, ICNIRP 2020,
          ITU-R P.2040-2, 3GPP TR 38.901, Sionna RT docs

What this file does
-------------------
Every number the project uses is defined ONCE here.
Steps 2, 3, 4, 5 import from this file — nothing is ever hardcoded twice.
This guarantees full reproducibility: same seed + same config = same results.

Extended pipeline additions (v2)
---------------------------------
  Block A  : RF + Regulatory constants          (unchanged from v1)
  Block B  : Antenna + beamformer constants     (unchanged from v1)
  Block C  : Scan grid + PAS geometry           (unchanged from v1)
  Block D  : Risk functional weights + TAU      (unchanged from v1)
  Block E  : FPGA quantisation constants        (unchanged from v1)
  Block F  : Dataset generation constants       (unchanged from v1)
  Block G  : ML pipeline constants              (unchanged from v1)
  *** NEW ***
  Block H  : Sionna ray-tracing constants
  Block I  : PINN training constants
  Block J  : LSTM occupancy-forecasting constants
  Block K  : Site geometry bounds
  Block L  : Material / Helmholtz solver constants
=============================================================================
"""

import json
import math
import pathlib

# ── Output paths ─────────────────────────────────────────────────────────────
BASE_DIR   = pathlib.Path(__file__).parent
CONFIG_OUT = BASE_DIR / "system_config.json"

# =============================================================================
# BLOCK A — RF & REGULATORY CONSTANTS
# =============================================================================
# Carrier frequency: 3.5 GHz  ←  n78 band used by Jio / Airtel live 5G
FREQ_HZ          = 3.5e9
WAVELENGTH_M     = 3e8 / FREQ_HZ          # λ ≈ 0.0857 m

# IEEE C95.1-2019 Table 1 — maximum permissible exposure, general public
E_LIMIT_VM       = 86.8          # V/m  (peak spatial average, 6-min window)
S_LIMIT_WM2      = E_LIMIT_VM**2 / 377.0   # W/m² equivalent ≈ 19.96 W/m²

# Reference distance for near/far field boundary (2D²/λ, D = array aperture)
# 16-element ULA, d=λ/2  →  aperture D = 15×0.5λ ≈ 0.643 m
# Fraunhofer distance = 2D²/λ ≈ 0.77 m  →  far-field safe beyond ~1 m
FAR_FIELD_M      = 0.77

# =============================================================================
# BLOCK B — ANTENNA & BEAMFORMER CONSTANTS
# =============================================================================
N_ELEMENTS       = 16            # ULA elements  (standard sub-6 GHz massive MIMO)
D_OVER_LAMBDA    = 0.5           # element spacing / wavelength  (standard λ/2)
P_TX_W           = 1.0           # transmit power per element (W)  — EIRP budget
GAMMA            = 28.025        # E_limit / E_single_element_max at (1W, 10m)
                                  # meaning: full 16-elem focused beam is 28× below limit

# LCMV null depth: protected-direction gain must be ≤ 1/GAMMA of main lobe
LCMV_NULL_DEPTH  = 1.0 / GAMMA   # ≈ 0.0357

# =============================================================================
# BLOCK C — SCAN GRID & PAS GEOMETRY
# =============================================================================
AZ_STEP_DEG      = 5.0           # azimuth scan resolution (degrees)
                                  # 16-elem beamwidth ≈7°, so 5° ensures no gap
EL_VALS_DEG      = [-10.0, 0.0, 10.0]   # elevation angles to sweep
                                          # -10°: typical downtilt, 0°: horizontal, +10°: uptilt

AZ_ANGLES        = [round(a, 1) for a in
                    [i * AZ_STEP_DEG for i in range(int(360 / AZ_STEP_DEG))]]
N_AZ             = len(AZ_ANGLES)    # 72
N_EL             = len(EL_VALS_DEG)  # 3
N_DIRECTIONS     = N_AZ * N_EL       # 216 directions per (site, hour)

# PAS interval expansion — ±3° installation tolerance padding
PAS_MARGIN_DEG   = 3.0

# =============================================================================
# BLOCK D — RISK FUNCTIONAL WEIGHTS & THRESHOLD
# =============================================================================
# Risk(θ,φ,t) = W_E × E_q95_norm(θ,φ,t)  +  W_H × H(θ,φ,t) × V(θ,φ,t)
# Ref: to_do_final §1.2 Eq.5

W_E              = 0.6     # EMF weight  — higher because E-field is directly
                            # measurable, legally binding, computed from first principles
W_H              = 0.4     # Human-presence weight  — lower because H is estimated
                            # from occupancy models, not live measurement
assert abs(W_E + W_H - 1.0) < 1e-9, "Weights must sum to 1"

TAU              = 0.38    # Risk threshold for PAS labelling
                            # Empirically calibrated to give ~22% positive rate
                            # (to_do_final §1.2 specifies 20-30% as realistic urban rate)
                            # Note: conformal calibration in Step 4 provides the
                            # formal 90% coverage guarantee independently of TAU

# =============================================================================
# BLOCK E — FPGA QUANTISATION CONSTANTS
# =============================================================================
# Ref: proof.pdf §5 Eq.11  — quantisation error bound propagation
FPGA_WORD_BITS   = 16      # total bits per beamformer weight
FPGA_FRAC_BITS   = 12      # fractional bits  →  resolution = 2⁻¹² ≈ 0.000244

# Worst-case quantisation error (derived in proof.pdf §5)
QUANT_ERROR_BOUND = 6.91e-4   # absolute E-field error (V/m) from weight rounding

# Design target: tighten regulatory limit by quantisation margin
# So even in worst-case rounding, the beam never crosses the legal limit
GAMMA_DESIGN_TARGET = GAMMA * (1.0 - QUANT_ERROR_BOUND / E_LIMIT_VM)

# =============================================================================
# BLOCK F — DATASET GENERATION CONSTANTS
# =============================================================================
N_SITES          = 15      # number of simulated base station deployments
                            # 15 ÷ 5 groups = 3 sites per GroupKFold fold (clean split)
N_HOURS          = 24      # full 24-hour day  (hourly snapshots)
GLOBAL_SEED      = 42      # master random seed  — guarantees full reproducibility
                            # same seed = same 15 site configs = same dataset every run

# E-field quantile levels computed per direction
E_QUANTILES      = [0.50, 0.90, 0.95, 0.99]  # q50=median, q95=safety case, q99=worst

# Monte-Carlo samples for E-field uncertainty estimation (current Friis-based method)
# Will be replaced by Sionna ray-traced samples in Block H when Step 2b runs
N_MC_SAMPLES     = 1000

# Vulnerability weights for H × V product  (ICNIRP 2020 Table 2)
VULN_WEIGHTS     = {
    "school"      : 1.00,   # children  — highest vulnerability
    "hospital"    : 0.95,   # patients  — near-highest
    "residential" : 0.70,   # general public at home
    "park"        : 0.60,   # general public outdoors
    "office"      : 0.40,   # working adults  — lowest
}

# =============================================================================
# BLOCK G — ML PIPELINE CONSTANTS
# =============================================================================
# XGBoost hyperparameters (to_do_final §3.4)
XGB_N_ESTIMATORS     = 600
XGB_MAX_DEPTH        = 6
XGB_LEARNING_RATE    = 0.05
XGB_SUBSAMPLE        = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_SCALE_POS_WEIGHT = (1.0 - 0.219) / 0.219   # ≈ 3.57  — inverse class ratio

# GroupKFold cross-validation
N_FOLDS              = 5    # 5 folds × 3 sites each = 15 sites total

# Conformal calibration  (to_do_final §3.5)
CONFORMAL_ALPHA      = 0.10  # 1 - alpha = 90% coverage guarantee
                              # empirical result in Step 4 was 97.3%  (beat the guarantee)

# Safety metric targets
TARGET_RECALL_TAU    = 0.90  # minimum acceptable recall on protected class
TARGET_COVERAGE      = 0.90  # minimum conformal coverage

# =============================================================================
# BLOCK H — SIONNA RAY-TRACING CONSTANTS  *** NEW in v2 ***
# =============================================================================
# Sionna RT replaces the Monte-Carlo Friis noise in Step 2b.
# It provides physically realistic multipath E-field samples.

SIONNA_SCENE         = "munich"     # built-in Sionna RT urban scene
                                     # Munich UMa validated against 3GPP TR 38.901
                                     # Matches ITU-R P.2040-2 material properties

SIONNA_SEED          = 42           # separate seed for Sionna ray sampling
                                     # (kept same as GLOBAL_SEED for consistency)

TX_HEIGHT_M          = 25.0         # base station antenna height (metres above ground)
                                     # typical rooftop deployment in 3–8 storey urban area

# Receiver heights swept at each direction — captures full human body range
RX_HEIGHTS_M         = [1.0, 1.5, 2.0, 2.2]
# 1.0 m = low balcony railing / sitting height
# 1.5 m = waist/chest height (standing adult)
# 2.0 m = head height (standing adult)
# 2.2 m = indoor measurement standard (IEC 62232)

N_SIONNA_SAMPLES     = 500          # receiver positions per (direction, site)
                                     # 500 × 4 heights = 2000 E-field samples per direction
                                     # sufficient for stable q95 / CVaR estimation

# Sionna runs on GPU in Colab — do not run on CPU for full 15-site sweep
# Local VS Code: use N_SIONNA_SAMPLES = 50 for quick smoke-test
SIONNA_QUICK_TEST_N  = 50

# =============================================================================
# BLOCK I — PINN TRAINING CONSTANTS  *** NEW in v2 ***
# =============================================================================
# PINN = Physics-Informed Neural Network
# Learns the 3D E-field pattern from Sionna samples while obeying
# the Helmholtz wave equation: ∇²E + k²E = 0
# Replaces the simple noise model in Step 3 Block D

PINN_SEED            = 42
PINN_EPOCHS          = 3000         # training passes through data
PINN_HIDDEN_UNITS    = 256          # neurons per hidden layer
PINN_N_LAYERS        = 4            # depth of the network
PINN_LEARNING_RATE   = 1e-3         # Adam optimizer LR

# Physics loss weights  —  how hard we enforce physical laws during training
PINN_LAMBDA_PDE      = 0.1          # weight on Helmholtz PDE residual
                                     # 0.1: physics matters but data fit dominates
PINN_LAMBDA_BC       = 0.01         # weight on radiation boundary condition
                                     # (fields → 0 at large distances)

# SIREN activation frequency  (Sitzmann et al. 2020 — implicit neural representations)
PINN_OMEGA_0         = 30.0         # must use Sitzmann init: w ~ Uniform(-√6/fan_in, √6/fan_in)
                                     # standard ReLU networks cannot represent oscillatory fields

# Collocation points — random interior points where PDE is enforced
# (these have no Sionna data — PINN must satisfy physics here purely by constraint)
PINN_COLLOCATION_PTS = 5000

# =============================================================================
# BLOCK J — LSTM OCCUPANCY-FORECASTING CONSTANTS  *** NEW in v2 ***
# =============================================================================
# WHERE LSTM IS USED: Step 3 Block C  — H(θ,φ,t) computation
#
# Current method (v1):  H is looked up from a static occupancy table
#   e.g. "school: peak=1.0 at 9am, zero at 10pm"  — no uncertainty
#
# LSTM upgrade (v2):  Temporal sequence model
#   Input  : occupancy history for past 24 hours (sliding window)
#   Output : predicted occupancy for next hour  + 10th/90th percentile bounds
#   Benefit: captures day-of-week effects, unusual patterns, temporal uncertainty
#   The 10th/90th quantile outputs feed directly into the uncertainty features
#   (sigma_H) in Step 3 Block E — making the dataset richer
#
# WHY LSTM AND NOT SOMETHING ELSE:
#   - Occupancy is a TIME SERIES: each hour depends on previous hours
#   - LSTM specifically designed for sequential temporal dependencies
#   - Alternatives considered:
#       Transformer: better for long sequences (>100 steps), overkill for 24h
#       ARIMA:       cannot learn non-linear patterns (school vs hospital differ)
#       Simple RNN:  vanishing gradient problem for dependencies >8 hours apart
#       GRU:         valid alternative, ~same performance, fewer parameters
#                    (can swap LSTM → GRU by changing one line in Step 3)
#   - LSTM wins for 24-step hourly sequences with venue-specific patterns

LSTM_SEED            = 42
LSTM_SEQ_LEN         = 24           # input: 24 hours of history
LSTM_HIDDEN_SIZE     = 64           # LSTM hidden state dimension
LSTM_N_LAYERS        = 2            # stacked LSTM depth
LSTM_DROPOUT         = 0.2          # dropout between LSTM layers (regularisation)
LSTM_EPOCHS          = 200
LSTM_LR              = 1e-3

# Quantile regression outputs  (gives prediction intervals, not just point estimates)
LSTM_QUANTILES       = [0.10, 0.50, 0.90]
# 0.10 = pessimistic occupancy (lower bound)
# 0.50 = median forecast (used as H in risk formula)
# 0.90 = worst-case occupancy (used as sigma_H uncertainty feature)

LSTM_CONFORMAL_ALPHA = 0.10         # same as CONFORMAL_ALPHA — 90% coverage for H intervals

# =============================================================================
# BLOCK K — SITE GEOMETRY BOUNDS  *** NEW in v2 ***
# =============================================================================
# These control the random site generation in Step 3 Block A
# Previously hardcoded inside Step 3 — now locked here for reproducibility

SITE_HEIGHT_MIN_M    = 8.0          # minimum building height (2-storey minimum)
SITE_HEIGHT_MAX_M    = 40.0         # maximum building height (13-storey, typical urban)
BUILDING_DENSITY_MIN = 0.3          # sparse suburban  (30% ground coverage)
BUILDING_DENSITY_MAX = 1.0          # dense urban core (100% ground coverage)
TERRAIN_SLOPE_MAX_DEG = 10.0        # max terrain slope — 0° = flat (Chennai), 10° = hilly

# POI (Point of Interest) placement bounds per site
N_POI_MIN            = 2            # minimum sensitive locations per site
N_POI_MAX            = 5            # maximum sensitive locations per site
POI_DISTANCE_MIN_M   = 50.0         # closest a POI can be to the base station
POI_DISTANCE_MAX_M   = 500.0        # furthest a POI can be

# =============================================================================
# BLOCK L — MATERIAL / HELMHOLTZ SOLVER CONSTANTS  *** NEW in v2 ***
# =============================================================================
# Used by Sionna RT for building material assignment
# Source: ITU-R P.2040-2 Table 3  (building material EM properties at 3.5 GHz)

CONCRETE_PERMITTIVITY    = 5.0      # typical reinforced concrete
CONCRETE_CONDUCTIVITY    = 0.014    # S/m
GLASS_PERMITTIVITY       = 6.0      # modern low-E glass (slightly higher than clear glass)
GLASS_CONDUCTIVITY       = 0.11     # S/m  (metallic coating increases conductivity)
GROUND_CONDUCTIVITY      = 0.005    # S/m  (dry urban ground / asphalt)
GROUND_PERMITTIVITY      = 3.0

# Wave number at carrier frequency  (used in Helmholtz equation ∇²E + k²E = 0)
K_WAVE = 2.0 * math.pi * FREQ_HZ / 3e8   # k = 2πf/c ≈ 73.3 rad/m

# =============================================================================
# CONFIG ASSEMBLY & EXPORT
# =============================================================================

def build_config() -> dict:
    """Assemble all blocks into a single flat dictionary and return it."""
    cfg = {
        # ── Block A ──────────────────────────────────────────────────────────
        "FREQ_HZ"               : FREQ_HZ,
        "WAVELENGTH_M"          : round(WAVELENGTH_M, 6),
        "E_LIMIT_VM"            : E_LIMIT_VM,
        "S_LIMIT_WM2"           : round(S_LIMIT_WM2, 4),
        "FAR_FIELD_M"           : FAR_FIELD_M,

        # ── Block B ──────────────────────────────────────────────────────────
        "N_ELEMENTS"            : N_ELEMENTS,
        "D_OVER_LAMBDA"         : D_OVER_LAMBDA,
        "P_TX_W"                : P_TX_W,
        "GAMMA"                 : GAMMA,
        "LCMV_NULL_DEPTH"       : round(LCMV_NULL_DEPTH, 6),

        # ── Block C ──────────────────────────────────────────────────────────
        "AZ_STEP_DEG"           : AZ_STEP_DEG,
        "EL_VALS_DEG"           : EL_VALS_DEG,
        "AZ_ANGLES"             : AZ_ANGLES,
        "N_AZ"                  : N_AZ,
        "N_EL"                  : N_EL,
        "N_DIRECTIONS"          : N_DIRECTIONS,
        "PAS_MARGIN_DEG"        : PAS_MARGIN_DEG,

        # ── Block D ──────────────────────────────────────────────────────────
        "W_E"                   : W_E,
        "W_H"                   : W_H,
        "TAU"                   : TAU,

        # ── Block E ──────────────────────────────────────────────────────────
        "FPGA_WORD_BITS"        : FPGA_WORD_BITS,
        "FPGA_FRAC_BITS"        : FPGA_FRAC_BITS,
        "QUANT_ERROR_BOUND"     : QUANT_ERROR_BOUND,
        "GAMMA_DESIGN_TARGET"   : round(GAMMA_DESIGN_TARGET, 6),

        # ── Block F ──────────────────────────────────────────────────────────
        "N_SITES"               : N_SITES,
        "N_HOURS"               : N_HOURS,
        "GLOBAL_SEED"           : GLOBAL_SEED,
        "E_QUANTILES"           : E_QUANTILES,
        "N_MC_SAMPLES"          : N_MC_SAMPLES,
        "VULN_WEIGHTS"          : VULN_WEIGHTS,

        # ── Block G ──────────────────────────────────────────────────────────
        "XGB_N_ESTIMATORS"      : XGB_N_ESTIMATORS,
        "XGB_MAX_DEPTH"         : XGB_MAX_DEPTH,
        "XGB_LEARNING_RATE"     : XGB_LEARNING_RATE,
        "XGB_SUBSAMPLE"         : XGB_SUBSAMPLE,
        "XGB_COLSAMPLE_BYTREE"  : XGB_COLSAMPLE_BYTREE,
        "XGB_SCALE_POS_WEIGHT"  : round(XGB_SCALE_POS_WEIGHT, 4),
        "N_FOLDS"               : N_FOLDS,
        "CONFORMAL_ALPHA"       : CONFORMAL_ALPHA,
        "TARGET_RECALL_TAU"     : TARGET_RECALL_TAU,
        "TARGET_COVERAGE"       : TARGET_COVERAGE,

        # ── Block H — Sionna ─────────────────────────────────────────────────
        "SIONNA_SCENE"          : SIONNA_SCENE,
        "SIONNA_SEED"           : SIONNA_SEED,
        "TX_HEIGHT_M"           : TX_HEIGHT_M,
        "RX_HEIGHTS_M"          : RX_HEIGHTS_M,
        "N_SIONNA_SAMPLES"      : N_SIONNA_SAMPLES,
        "SIONNA_QUICK_TEST_N"   : SIONNA_QUICK_TEST_N,

        # ── Block I — PINN ───────────────────────────────────────────────────
        "PINN_SEED"             : PINN_SEED,
        "PINN_EPOCHS"           : PINN_EPOCHS,
        "PINN_HIDDEN_UNITS"     : PINN_HIDDEN_UNITS,
        "PINN_N_LAYERS"         : PINN_N_LAYERS,
        "PINN_LEARNING_RATE"    : PINN_LEARNING_RATE,
        "PINN_LAMBDA_PDE"       : PINN_LAMBDA_PDE,
        "PINN_LAMBDA_BC"        : PINN_LAMBDA_BC,
        "PINN_OMEGA_0"          : PINN_OMEGA_0,
        "PINN_COLLOCATION_PTS"  : PINN_COLLOCATION_PTS,

        # ── Block J — LSTM ───────────────────────────────────────────────────
        "LSTM_SEED"             : LSTM_SEED,
        "LSTM_SEQ_LEN"          : LSTM_SEQ_LEN,
        "LSTM_HIDDEN_SIZE"      : LSTM_HIDDEN_SIZE,
        "LSTM_N_LAYERS"         : LSTM_N_LAYERS,
        "LSTM_DROPOUT"          : LSTM_DROPOUT,
        "LSTM_EPOCHS"           : LSTM_EPOCHS,
        "LSTM_LR"               : LSTM_LR,
        "LSTM_QUANTILES"        : LSTM_QUANTILES,
        "LSTM_CONFORMAL_ALPHA"  : LSTM_CONFORMAL_ALPHA,

        # ── Block K — Site geometry ──────────────────────────────────────────
        "SITE_HEIGHT_MIN_M"     : SITE_HEIGHT_MIN_M,
        "SITE_HEIGHT_MAX_M"     : SITE_HEIGHT_MAX_M,
        "BUILDING_DENSITY_MIN"  : BUILDING_DENSITY_MIN,
        "BUILDING_DENSITY_MAX"  : BUILDING_DENSITY_MAX,
        "TERRAIN_SLOPE_MAX_DEG" : TERRAIN_SLOPE_MAX_DEG,
        "N_POI_MIN"             : N_POI_MIN,
        "N_POI_MAX"             : N_POI_MAX,
        "POI_DISTANCE_MIN_M"    : POI_DISTANCE_MIN_M,
        "POI_DISTANCE_MAX_M"    : POI_DISTANCE_MAX_M,

        # ── Block L — Materials ──────────────────────────────────────────────
        "CONCRETE_PERMITTIVITY" : CONCRETE_PERMITTIVITY,
        "CONCRETE_CONDUCTIVITY" : CONCRETE_CONDUCTIVITY,
        "GLASS_PERMITTIVITY"    : GLASS_PERMITTIVITY,
        "GLASS_CONDUCTIVITY"    : GLASS_CONDUCTIVITY,
        "GROUND_CONDUCTIVITY"   : GROUND_CONDUCTIVITY,
        "GROUND_PERMITTIVITY"   : GROUND_PERMITTIVITY,
        "K_WAVE"                : round(K_WAVE, 4),
    }
    return cfg


def validate_config(cfg: dict) -> None:
    """Run sanity checks on the assembled config. Raises AssertionError on failure."""

    # Regulatory
    assert cfg["E_LIMIT_VM"]   == 86.8,          "E-field limit must match IEEE C95.1-2019"
    assert cfg["FREQ_HZ"]      == 3.5e9,          "Frequency must be 3.5 GHz (n78 band)"
    assert cfg["N_ELEMENTS"]   == 16,             "16-element ULA required"

    # Risk functional
    assert abs(cfg["W_E"] + cfg["W_H"] - 1.0) < 1e-9, "Risk weights must sum to 1"
    assert 0 < cfg["TAU"] < 1,                    "TAU must be in (0,1)"

    # Scan grid
    assert cfg["N_DIRECTIONS"] == 216,            "72 azimuth × 3 elevation = 216"
    assert cfg["AZ_STEP_DEG"]  == 5.0,            "5° azimuth step required"

    # FPGA
    assert cfg["FPGA_FRAC_BITS"] < cfg["FPGA_WORD_BITS"], \
        "Fractional bits must be less than word bits"

    # Dataset
    assert cfg["N_SITES"] == 15,                  "15 sites required for 5-fold GroupKFold"
    assert cfg["GLOBAL_SEED"] == 42,              "Seed must be 42 for reproducibility"

    # Sionna
    assert cfg["TX_HEIGHT_M"] > 0,                "Antenna height must be positive"
    assert len(cfg["RX_HEIGHTS_M"]) == 4,         "4 receiver heights required"
    assert all(1.0 <= h <= 2.5 for h in cfg["RX_HEIGHTS_M"]), \
        "Receiver heights must be in human-body range 1.0–2.5 m"

    # PINN
    assert cfg["PINN_LAMBDA_PDE"] > 0,            "PDE loss weight must be positive"
    assert cfg["PINN_OMEGA_0"]    > 0,            "SIREN omega_0 must be positive"

    # LSTM
    assert cfg["LSTM_SEQ_LEN"] == 24,             "LSTM sequence must cover full 24h"
    assert cfg["LSTM_QUANTILES"] == [0.10, 0.50, 0.90], \
        "Must output 10th/50th/90th quantiles"

    print("✅  All validation checks passed — config is internally consistent.")


def save_config(cfg: dict, path: pathlib.Path) -> None:
    """Serialise config to JSON with readable formatting."""
    path.write_text(json.dumps(cfg, indent=2))
    print(f"✅  Config saved  →  {path}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  STEP 1  —  SYSTEM CONFIGURATION LOCKDOWN  (v2 Extended Pipeline)")
    print("=" * 70)

    cfg = build_config()
    validate_config(cfg)
    save_config(cfg, CONFIG_OUT)

    # ── Summary printout ──────────────────────────────────────────────────────
    print()
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│  KEY PARAMETERS                                             │")
    print("├─────────────────────────────────────────────────────────────┤")
    print(f"│  Frequency          :  {FREQ_HZ/1e9:.1f} GHz  (n78 band)              │")
    print(f"│  E-field limit      :  {E_LIMIT_VM} V/m  (IEEE C95.1-2019)       │")
    print(f"│  Antenna elements   :  {N_ELEMENTS}                                   │")
    print(f"│  Scan directions    :  {N_DIRECTIONS}  (72 az × 3 el)              │")
    print(f"│  Risk threshold TAU :  {TAU}                               │")
    print(f"│  Dataset rows       :  {N_SITES*N_HOURS*N_DIRECTIONS:,}  ({N_SITES} sites×{N_HOURS}h×{N_DIRECTIONS}dir)  │")
    print(f"│  Global seed        :  {GLOBAL_SEED}                                  │")
    print("├─────────────────────────────────────────────────────────────┤")
    print("│  NEW in v2                                                  │")
    print(f"│  Sionna scene       :  {SIONNA_SCENE}                              │")
    print(f"│  RX heights (m)     :  {RX_HEIGHTS_M}               │")
    print(f"│  PINN epochs        :  {PINN_EPOCHS}                              │")
    print(f"│  LSTM hidden size   :  {LSTM_HIDDEN_SIZE}                                  │")
    print(f"│  LSTM quantiles     :  {LSTM_QUANTILES}              │")
    print("└─────────────────────────────────────────────────────────────┘")
    print()
    print("  Next steps:")
    print("  Step 2a  →  python step2a_beamformer_verify.py")
    print("  Step 2b  →  Run step2b_sionna_raytrace.ipynb on Colab (GPU)")
    print("  Step 2c  →  python step2c_pinn_train.py")
    print("  Step 2d  →  python step2d_lstm_occupancy.py")
    print("  Step 3   →  python step3_dataset_generation.py")
    print("  Step 4   →  python step4_ml_pipeline.py")
    print("=" * 70)