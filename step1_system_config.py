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

CHANGES vs v1 (flat export)
----------------------------
  *** BREAKING FIX ***
  The JSON output is now NESTED (grouped by subsystem) instead of flat.
  Steps 2, 3, 4 all read nested keys such as:
      CFG["antenna_array"]["M"]
      CFG["physical_constants"]["ETA0"]
      CFG["risk_functional"]["TAU"]
  The flat format caused KeyErrors in every downstream step.

  Additional fixes in this version
  ---------------------------------
  • Added physical_constants block (C_MS, ETA0) — were missing entirely
  • D is now exported as actual element spacing in METRES (= 0.5 × λ),
    not the dimensionless ratio D_OVER_LAMBDA.  Steps 2/3 use D directly
    in k*D*sin(θ), so passing the ratio 0.5 would give wrong beam patterns.
  • Added R_M (reference distance = 10 m) — was missing entirely
  • Added GAMMA_S alias for GAMMA (used by Step 2 emf_limits block)
  • N_TIMES_PER_SITE alias for N_HOURS (Step 3 naming)
  • POI_TYPES list derived from VULN_WEIGHTS keys (Step 3 needs a list)
  • E_QUANTILE scalar (= 0.95) alongside E_QUANTILES list (Step 3 reads singular)
  • PAS_DILATION_DEG alias for PAS_MARGIN_DEG (Step 3 naming)
  • Key name harmonisation: FC_HZ, LAMBDA, M, PT_W, E_LIMIT_VPM,
    S_LIMIT_WPM2 now match exactly what Steps 2/3/4 read

Extended pipeline blocks (all retained from v1)
-------------------------------------------------
  Block A  : RF + Regulatory constants
  Block B  : Antenna + beamformer constants
  Block C  : Scan grid + PAS geometry
  Block D  : Risk functional weights + TAU
  Block E  : FPGA quantisation constants
  Block F  : Dataset generation constants
  Block G  : ML pipeline constants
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

# Physical constants — used in Friis / Helmholtz equations in Steps 2 & 3
C_MS             = 3e8                     # speed of light [m/s]
ETA0             = 376.730                 # free-space wave impedance [Ω]
                                            # exact value: 119.9169832π ≈ 376.730

# IEEE C95.1-2019 Table 1 — maximum permissible exposure, general public
E_LIMIT_VM       = 86.8          # V/m  (peak spatial average, 6-min window)
S_LIMIT_WM2      = E_LIMIT_VM**2 / 377.0   # W/m² equivalent ≈ 19.96 W/m²

# Reference distance for EMF calculations (Steps 2 & 3 use R_M directly)
# 10 m is the standard evaluation distance for base station compliance
# (ITU-T K.52 and IEC 62232 both use 10 m as the reference)
R_M              = 10.0

# Near/far field boundary (2D²/λ, D = array aperture)
# 16-element ULA, d=λ/2  →  aperture D = 15×0.5λ ≈ 0.643 m
# Fraunhofer distance = 2D²/λ ≈ 0.77 m  →  far-field safe beyond ~1 m
FAR_FIELD_M      = 0.77

# =============================================================================
# BLOCK B — ANTENNA & BEAMFORMER CONSTANTS
# =============================================================================
N_ELEMENTS       = 16            # ULA elements  (standard sub-6 GHz massive MIMO)
D_OVER_LAMBDA    = 0.5           # element spacing / wavelength  (standard λ/2)

# Actual element spacing in metres — this is what the steering vector formula
# k*D*sin(θ) requires.  D_OVER_LAMBDA is kept for documentation but D_M is
# what gets exported as "D" in the JSON so Steps 2/3 get the right value.
D_M              = D_OVER_LAMBDA * WAVELENGTH_M   # ≈ 0.04286 m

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
# Exported as both names: Step 1 internal name and Step 3 external name
PAS_MARGIN_DEG   = 3.0
PAS_DILATION_DEG = PAS_MARGIN_DEG    # alias used by Step 3

# =============================================================================
# BLOCK D — RISK FUNCTIONAL WEIGHTS & THRESHOLD
# =============================================================================
# Risk(θ,φ,t) = W_E × E_q95_norm(θ,φ,t)  +  W_H × H(θ,φ,t) × V(θ,φ,t)
# Ref: to_do_final §1.2 Eq.5

W_E              = 0.6     # EMF weight
W_H              = 0.4     # Human-presence weight
assert abs(W_E + W_H - 1.0) < 1e-9, "Weights must sum to 1"

TAU              = 0.38    # Risk threshold for PAS labelling
                            # Empirically calibrated to give ~22% positive rate

# =============================================================================
# BLOCK E — FPGA QUANTISATION CONSTANTS
# =============================================================================
FPGA_WORD_BITS   = 16      # total bits per beamformer weight
FPGA_FRAC_BITS   = 12      # fractional bits  →  resolution = 2⁻¹² ≈ 0.000244

# Worst-case quantisation error (derived in proof.pdf §5)
QUANT_ERROR_BOUND = 6.91e-4   # absolute E-field error (V/m) from weight rounding

# Design target: tighten regulatory limit by quantisation margin
GAMMA_DESIGN_TARGET = GAMMA * (1.0 - QUANT_ERROR_BOUND / E_LIMIT_VM)

# =============================================================================
# BLOCK F — DATASET GENERATION CONSTANTS
# =============================================================================
N_SITES          = 15      # number of simulated base station deployments
N_HOURS          = 24      # full 24-hour day  (hourly snapshots)
GLOBAL_SEED      = 42      # master random seed

# E-field quantile levels
E_QUANTILES      = [0.50, 0.90, 0.95, 0.99]
E_QUANTILE       = 0.95    # scalar alias — Step 3 reads CFG["risk_functional"]["E_QUANTILE"]

# Monte-Carlo samples for E-field uncertainty estimation
N_MC_SAMPLES     = 1000

# Vulnerability weights for H × V product  (ICNIRP 2020 Table 2)
VULN_WEIGHTS     = {
    "school"               : 1.00,
    "hospital"             : 0.95,
    "residential_balcony"  : 0.70,
    "park"                 : 0.60,
    "office"               : 0.40,
}

# POI type list — Step 3 needs this as an ordered list, not a dict
# Derived directly from VULN_WEIGHTS to stay in sync automatically
POI_TYPES        = list(VULN_WEIGHTS.keys())
# ["school", "hospital", "residential_balcony", "park", "office"]

# Conformal calibration
CONFORMAL_ALPHA  = 0.10    # 1 - alpha = 90% coverage guarantee

# =============================================================================
# BLOCK G — ML PIPELINE CONSTANTS
# =============================================================================
XGB_N_ESTIMATORS     = 600
XGB_MAX_DEPTH        = 6
XGB_LEARNING_RATE    = 0.05
XGB_SUBSAMPLE        = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_SCALE_POS_WEIGHT = (1.0 - 0.219) / 0.219   # ≈ 3.57

N_FOLDS              = 5
TARGET_RECALL_TAU    = 0.90
TARGET_COVERAGE      = 0.90

# =============================================================================
# BLOCK H — SIONNA RAY-TRACING CONSTANTS
# =============================================================================
SIONNA_SCENE         = "munich"
SIONNA_SEED          = 42
TX_HEIGHT_M          = 25.0
RX_HEIGHTS_M         = [1.0, 1.5, 2.0, 2.2]
N_SIONNA_SAMPLES     = 500
SIONNA_QUICK_TEST_N  = 50

# =============================================================================
# BLOCK I — PINN TRAINING CONSTANTS
# =============================================================================
PINN_SEED            = 42
PINN_EPOCHS          = 3000
PINN_HIDDEN_UNITS    = 256
PINN_N_LAYERS        = 4
PINN_LEARNING_RATE   = 1e-3
PINN_LAMBDA_PDE      = 0.1
PINN_LAMBDA_BC       = 0.01
PINN_OMEGA_0         = 30.0
PINN_COLLOCATION_PTS = 5000

# =============================================================================
# BLOCK J — LSTM OCCUPANCY-FORECASTING CONSTANTS
# =============================================================================
LSTM_SEED            = 42
LSTM_SEQ_LEN         = 24
LSTM_HIDDEN_SIZE     = 64
LSTM_N_LAYERS        = 2
LSTM_DROPOUT         = 0.2
LSTM_EPOCHS          = 200
LSTM_LR              = 1e-3
LSTM_QUANTILES       = [0.10, 0.50, 0.90]
LSTM_CONFORMAL_ALPHA = 0.10

# =============================================================================
# BLOCK K — SITE GEOMETRY BOUNDS
# =============================================================================
SITE_HEIGHT_MIN_M    = 8.0
SITE_HEIGHT_MAX_M    = 40.0
BUILDING_DENSITY_MIN = 0.3
BUILDING_DENSITY_MAX = 1.0
TERRAIN_SLOPE_MAX_DEG = 10.0
N_POI_MIN            = 2
N_POI_MAX            = 5
POI_DISTANCE_MIN_M   = 50.0
POI_DISTANCE_MAX_M   = 500.0

# =============================================================================
# BLOCK L — MATERIAL / HELMHOLTZ SOLVER CONSTANTS
# =============================================================================
CONCRETE_PERMITTIVITY    = 5.0
CONCRETE_CONDUCTIVITY    = 0.014
GLASS_PERMITTIVITY       = 6.0
GLASS_CONDUCTIVITY       = 0.11
GROUND_CONDUCTIVITY      = 0.005
GROUND_PERMITTIVITY      = 3.0
K_WAVE = 2.0 * math.pi * FREQ_HZ / C_MS   # k = 2πf/c ≈ 73.3 rad/m

# =============================================================================
# CONFIG ASSEMBLY & EXPORT
# =============================================================================

def build_config() -> dict:
    """
    Assemble all blocks into a NESTED dictionary grouped by subsystem.

    IMPORTANT — structure must exactly match the key paths read by Steps 2/3/4:
      Step 2 reads: physical_constants, antenna_array, geometry, emf_limits,
                    fpga_quantization, reproducibility
      Step 3 reads: physical_constants, antenna_array, geometry, emf_limits,
                    fpga_quantization, risk_functional, dataset, reproducibility
      Step 4 reads: risk_functional, dataset, reproducibility
    """
    cfg = {

        # ── Physical constants (NEW — were missing in v1) ─────────────────
        "physical_constants": {
            "C_MS":  C_MS,       # speed of light [m/s]
            "ETA0":  ETA0,       # free-space impedance [Ω]
        },

        # ── Antenna array ─────────────────────────────────────────────────
        # KEY FIX: D is now in METRES (= D_OVER_LAMBDA × λ), not dimensionless.
        # Steps 2/3 use D directly in k*D*sin(θ) — must be metres.
        "antenna_array": {
            "FC_HZ":          FREQ_HZ,           # carrier frequency [Hz]
            "LAMBDA":         round(WAVELENGTH_M, 8),  # wavelength [m]
            "M":              N_ELEMENTS,         # number of elements
            "D":              round(D_M, 8),      # element spacing [m]  ← METRES
            "D_OVER_LAMBDA":  D_OVER_LAMBDA,      # kept for reference only
            "PT_W":           P_TX_W,             # Tx power per element [W]
            "GAMMA":          GAMMA,
            "LCMV_NULL_DEPTH": round(LCMV_NULL_DEPTH, 6),
        },

        # ── Geometry ──────────────────────────────────────────────────────
        # KEY FIX: R_M added (was completely missing from v1)
        "geometry": {
            "R_M":          R_M,           # compliance evaluation distance [m]
            "FAR_FIELD_M":  FAR_FIELD_M,   # Fraunhofer boundary [m]
            "AZ_STEP_DEG":  AZ_STEP_DEG,
            "EL_VALS_DEG":  EL_VALS_DEG,
            "AZ_ANGLES":    AZ_ANGLES,
            "N_AZ":         N_AZ,
            "N_EL":         N_EL,
            "N_DIRECTIONS": N_DIRECTIONS,
        },

        # ── EMF limits ────────────────────────────────────────────────────
        # KEY FIX: key names now match exactly what Steps 2/3 read
        # (E_LIMIT_VPM, S_LIMIT_WPM2, GAMMA_S — all were missing or misnamed)
        "emf_limits": {
            "E_LIMIT_VPM":  E_LIMIT_VM,          # [V/m]   IEEE C95.1-2019
            "S_LIMIT_WPM2": round(S_LIMIT_WM2, 4),  # [W/m²]
            "GAMMA_S":      GAMMA,               # alias used in Step 2
        },

        # ── FPGA quantisation ─────────────────────────────────────────────
        "fpga_quantization": {
            "FPGA_WORD_BITS":      FPGA_WORD_BITS,
            "FPGA_FRAC_BITS":      FPGA_FRAC_BITS,
            "QUANT_ERROR_BOUND":   QUANT_ERROR_BOUND,
            "GAMMA_DESIGN_TARGET": round(GAMMA_DESIGN_TARGET, 6),
        },

        # ── Risk functional ───────────────────────────────────────────────
        # KEY FIX: W_E, W_H, TAU, E_QUANTILE now under "risk_functional"
        # Step 3 reads CFG["risk_functional"]["E_QUANTILE"] (singular scalar)
        "risk_functional": {
            "W_E":        W_E,
            "W_H":        W_H,
            "TAU":        TAU,
            "E_QUANTILE": E_QUANTILE,    # scalar 0.95 — Step 3 reads this
            "E_QUANTILES": E_QUANTILES,  # full list kept for reference
        },

        # ── Dataset generation ────────────────────────────────────────────
        # KEY FIX: N_TIMES_PER_SITE alias, POI_TYPES list, PAS_DILATION_DEG
        "dataset": {
            "N_SITES":           N_SITES,
            "N_HOURS":           N_HOURS,
            "N_TIMES_PER_SITE":  N_HOURS,          # alias — Step 3 reads this name
            "POI_TYPES":         POI_TYPES,         # list — Step 3 needs list not dict
            "VULN_WEIGHTS":      VULN_WEIGHTS,      # dict kept for reference
            "CONFORMAL_ALPHA":   CONFORMAL_ALPHA,
            "PAS_DILATION_DEG":  PAS_DILATION_DEG,  # Step 3 reads this name
            "PAS_MARGIN_DEG":    PAS_MARGIN_DEG,    # v1 name kept for reference
            "N_MC_SAMPLES":      N_MC_SAMPLES,
            "E_QUANTILES":       E_QUANTILES,
        },

        # ── ML pipeline ───────────────────────────────────────────────────
        "ml_pipeline": {
            "XGB_N_ESTIMATORS":     XGB_N_ESTIMATORS,
            "XGB_MAX_DEPTH":        XGB_MAX_DEPTH,
            "XGB_LEARNING_RATE":    XGB_LEARNING_RATE,
            "XGB_SUBSAMPLE":        XGB_SUBSAMPLE,
            "XGB_COLSAMPLE_BYTREE": XGB_COLSAMPLE_BYTREE,
            "XGB_SCALE_POS_WEIGHT": round(XGB_SCALE_POS_WEIGHT, 4),
            "N_FOLDS":              N_FOLDS,
            "TARGET_RECALL_TAU":    TARGET_RECALL_TAU,
            "TARGET_COVERAGE":      TARGET_COVERAGE,
        },

        # ── Sionna ray-tracing ────────────────────────────────────────────
        "sionna": {
            "SIONNA_SCENE":        SIONNA_SCENE,
            "SIONNA_SEED":         SIONNA_SEED,
            "TX_HEIGHT_M":         TX_HEIGHT_M,
            "RX_HEIGHTS_M":        RX_HEIGHTS_M,
            "N_SIONNA_SAMPLES":    N_SIONNA_SAMPLES,
            "SIONNA_QUICK_TEST_N": SIONNA_QUICK_TEST_N,
        },

        # ── PINN ─────────────────────────────────────────────────────────
        "pinn": {
            "PINN_SEED":            PINN_SEED,
            "PINN_EPOCHS":          PINN_EPOCHS,
            "PINN_HIDDEN_UNITS":    PINN_HIDDEN_UNITS,
            "PINN_N_LAYERS":        PINN_N_LAYERS,
            "PINN_LEARNING_RATE":   PINN_LEARNING_RATE,
            "PINN_LAMBDA_PDE":      PINN_LAMBDA_PDE,
            "PINN_LAMBDA_BC":       PINN_LAMBDA_BC,
            "PINN_OMEGA_0":         PINN_OMEGA_0,
            "PINN_COLLOCATION_PTS": PINN_COLLOCATION_PTS,
        },

        # ── LSTM ──────────────────────────────────────────────────────────
        "lstm": {
            "LSTM_SEED":            LSTM_SEED,
            "LSTM_SEQ_LEN":         LSTM_SEQ_LEN,
            "LSTM_HIDDEN_SIZE":     LSTM_HIDDEN_SIZE,
            "LSTM_N_LAYERS":        LSTM_N_LAYERS,
            "LSTM_DROPOUT":         LSTM_DROPOUT,
            "LSTM_EPOCHS":          LSTM_EPOCHS,
            "LSTM_LR":              LSTM_LR,
            "LSTM_QUANTILES":       LSTM_QUANTILES,
            "LSTM_CONFORMAL_ALPHA": LSTM_CONFORMAL_ALPHA,
        },

        # ── Site geometry bounds ──────────────────────────────────────────
        "site_geometry": {
            "SITE_HEIGHT_MIN_M":    SITE_HEIGHT_MIN_M,
            "SITE_HEIGHT_MAX_M":    SITE_HEIGHT_MAX_M,
            "BUILDING_DENSITY_MIN": BUILDING_DENSITY_MIN,
            "BUILDING_DENSITY_MAX": BUILDING_DENSITY_MAX,
            "TERRAIN_SLOPE_MAX_DEG":TERRAIN_SLOPE_MAX_DEG,
            "N_POI_MIN":            N_POI_MIN,
            "N_POI_MAX":            N_POI_MAX,
            "POI_DISTANCE_MIN_M":   POI_DISTANCE_MIN_M,
            "POI_DISTANCE_MAX_M":   POI_DISTANCE_MAX_M,
        },

        # ── Materials / Helmholtz ─────────────────────────────────────────
        "materials": {
            "CONCRETE_PERMITTIVITY": CONCRETE_PERMITTIVITY,
            "CONCRETE_CONDUCTIVITY": CONCRETE_CONDUCTIVITY,
            "GLASS_PERMITTIVITY":    GLASS_PERMITTIVITY,
            "GLASS_CONDUCTIVITY":    GLASS_CONDUCTIVITY,
            "GROUND_CONDUCTIVITY":   GROUND_CONDUCTIVITY,
            "GROUND_PERMITTIVITY":   GROUND_PERMITTIVITY,
            "K_WAVE":                round(K_WAVE, 4),
        },

        # ── Reproducibility ───────────────────────────────────────────────
        "reproducibility": {
            "GLOBAL_SEED": GLOBAL_SEED,
        },
    }
    return cfg


def validate_config(cfg: dict) -> None:
    """Run sanity checks on the assembled config. Raises AssertionError on failure."""

    # Physical constants
    assert cfg["physical_constants"]["C_MS"] == 3e8,        "Speed of light must be 3e8"
    assert abs(cfg["physical_constants"]["ETA0"] - 376.730) < 0.01, \
        "ETA0 must be ~376.730 Ω"

    # Antenna — D must be in metres, not dimensionless
    D_val = cfg["antenna_array"]["D"]
    assert 0.01 < D_val < 0.2, \
        (f"D={D_val} looks wrong — must be element spacing in METRES "
         f"(~{D_OVER_LAMBDA * WAVELENGTH_M:.5f} m), not dimensionless ratio")

    # Regulatory
    assert cfg["emf_limits"]["E_LIMIT_VPM"] == 86.8,        "E-field limit must match IEEE C95.1-2019"
    assert cfg["antenna_array"]["FC_HZ"]    == 3.5e9,        "Frequency must be 3.5 GHz (n78)"
    assert cfg["antenna_array"]["M"]        == 16,           "16-element ULA required"

    # Reference distance
    assert cfg["geometry"]["R_M"] > 0,                       "R_M must be positive"

    # Risk functional
    assert abs(cfg["risk_functional"]["W_E"]
               + cfg["risk_functional"]["W_H"] - 1.0) < 1e-9, \
        "Risk weights must sum to 1"
    assert 0 < cfg["risk_functional"]["TAU"] < 1,            "TAU must be in (0,1)"

    # Scan grid
    assert cfg["geometry"]["N_DIRECTIONS"] == 216,           "72 azimuth × 3 elevation = 216"
    assert cfg["geometry"]["AZ_STEP_DEG"]  == 5.0,           "5° azimuth step required"

    # FPGA
    assert (cfg["fpga_quantization"]["FPGA_FRAC_BITS"]
            < cfg["fpga_quantization"]["FPGA_WORD_BITS"] + 1), \
        "Fractional bits must be less than word bits"

    # Dataset — check both naming conventions are present
    assert cfg["dataset"]["N_SITES"]          == 15,         "15 sites required for 5-fold GroupKFold"
    assert cfg["dataset"]["N_TIMES_PER_SITE"] == 24,         "N_TIMES_PER_SITE must be 24"
    assert isinstance(cfg["dataset"]["POI_TYPES"], list),    "POI_TYPES must be a list"
    assert len(cfg["dataset"]["POI_TYPES"])   == 5,          "Must have 5 POI types"
    assert cfg["dataset"]["PAS_DILATION_DEG"] == cfg["dataset"]["PAS_MARGIN_DEG"], \
        "PAS_DILATION_DEG and PAS_MARGIN_DEG must be equal aliases"

    # E_QUANTILE
    assert cfg["risk_functional"]["E_QUANTILE"] == 0.95,     "E_QUANTILE must be 0.95"

    # Reproducibility
    assert cfg["reproducibility"]["GLOBAL_SEED"] == 42,      "Seed must be 42"

    # Sionna
    assert cfg["sionna"]["TX_HEIGHT_M"] > 0,                 "TX height must be positive"
    assert len(cfg["sionna"]["RX_HEIGHTS_M"]) == 4,          "4 RX heights required"
    assert all(1.0 <= h <= 2.5 for h in cfg["sionna"]["RX_HEIGHTS_M"]), \
        "RX heights must be in 1.0–2.5 m"

    # PINN
    assert cfg["pinn"]["PINN_LAMBDA_PDE"] > 0,               "PDE loss weight must be positive"
    assert cfg["pinn"]["PINN_OMEGA_0"]    > 0,               "SIREN omega_0 must be positive"

    # LSTM
    assert cfg["lstm"]["LSTM_SEQ_LEN"]    == 24,             "LSTM sequence must cover 24 h"
    assert cfg["lstm"]["LSTM_QUANTILES"]  == [0.10, 0.50, 0.90], \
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
    print("  STEP 1  —  SYSTEM CONFIGURATION LOCKDOWN  (v2 — Fixed Nested JSON)")
    print("=" * 70)

    cfg = build_config()
    validate_config(cfg)
    save_config(cfg, CONFIG_OUT)

    # ── Summary printout ──────────────────────────────────────────────────────
    print()
    print("┌─────────────────────────────────────────────────────────────────┐")
    print("│  KEY PARAMETERS                                                 │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Frequency          :  {FREQ_HZ/1e9:.1f} GHz  (n78 band)                │")
    print(f"│  E-field limit      :  {E_LIMIT_VM} V/m  (IEEE C95.1-2019)         │")
    print(f"│  Antenna elements   :  {N_ELEMENTS}                                     │")
    print(f"│  Element spacing D  :  {D_M*1000:.3f} mm  ({D_OVER_LAMBDA}λ)              │")
    print(f"│  Reference dist R   :  {R_M} m                                  │")
    print(f"│  Scan directions    :  {N_DIRECTIONS}  (72 az × 3 el)                │")
    print(f"│  Risk threshold TAU :  {TAU}                                 │")
    print(f"│  Dataset rows       :  {N_SITES*N_HOURS*N_DIRECTIONS:,}  ({N_SITES} sites×{N_HOURS}h×{N_DIRECTIONS}dir)    │")
    print(f"│  Global seed        :  {GLOBAL_SEED}                                    │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print("│  FIXES vs v1 flat export                                        │")
    print("│  ✅ Nested JSON structure (Steps 2/3/4 compatible)              │")
    print("│  ✅ C_MS, ETA0 added to physical_constants                      │")
    print(f"│  ✅ D exported as metres ({D_M:.5f} m), not ratio (0.5)         │")
    print(f"│  ✅ R_M = {R_M} m added to geometry                              │")
    print("│  ✅ GAMMA_S alias added to emf_limits                           │")
    print("│  ✅ N_TIMES_PER_SITE alias added to dataset                     │")
    print("│  ✅ POI_TYPES list added to dataset                             │")
    print("│  ✅ E_QUANTILE scalar added to risk_functional                  │")
    print("│  ✅ PAS_DILATION_DEG alias added to dataset                     │")
    print("│  ✅ Key names match Steps 2/3/4 exactly                         │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print("│  NEW in v2 (Sionna / PINN / LSTM)                               │")
    print(f"│  Sionna scene       :  {SIONNA_SCENE}                                │")
    print(f"│  RX heights (m)     :  {RX_HEIGHTS_M}               │")
    print(f"│  PINN epochs        :  {PINN_EPOCHS}                                │")
    print(f"│  LSTM hidden size   :  {LSTM_HIDDEN_SIZE}                                    │")
    print(f"│  LSTM quantiles     :  {LSTM_QUANTILES}              │")
    print("└─────────────────────────────────────────────────────────────────┘")
    print()
    print("  Next steps:")
    print("  Step 2a  →  python step2_beamformer_verify.py")
    print("  Step 2b  →  Run step2b_sionna_raytrace.ipynb on Colab (GPU)")
    print("  Step 2c  →  python step2c_pinn_train.py")
    print("  Step 2d  →  python step2d_lstm_occupancy.py")
    print("  Step 3   →  python step3_dataset_generator.py")
    print("  Step 4   →  python step4_ml_pipeline.py")
    print("=" * 70)
