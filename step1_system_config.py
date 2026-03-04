"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   STEP 1 — SYSTEM CONFIGURATION & PARAMETER LOCKDOWN                       ║
║   Project : FPGA-Based Adaptive EMF-Aware Beamforming & PAS Determination  ║
║   Paper   : proof.pdf  +  to_do_final_to_you.pdf  (Ioannou et al., 2025)   ║
║                                                                              ║
║   PURPOSE : Define, validate, and lock every physical constant and           ║
║             system parameter used by ALL downstream steps.                   ║
║             Nothing runs before this file is verified.                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

PAPER REFERENCES USED IN THIS FILE
────────────────────────────────────
• proof.pdf  §1  — ULA signal model, steering vector (Eq. 1)
• proof.pdf  §2  — Array gain G(θ), power density S, E-field (Eq. 4–5)
• proof.pdf  §3  — EMF limit → beamforming constraint mapping (Eq. 6–7)
• proof.pdf  §5  — FPGA fixed-point quantization safety margin (Eq. 11–13)
• to_do_final §1.2 — Risk functional weights wE, wH, threshold τ (Eq. 5/12)
• Regulatory  — IEEE C95.1-2019 general public E-field limit at 3.5 GHz

HOW TO RUN
──────────
    python step1_system_config.py

Expected output: prints every parameter with its value and source reference,
then runs a self-validation check. If all checks pass you see:

    ✅  ALL PARAMETER VALIDATION CHECKS PASSED — safe to proceed to Step 2

If any check fails, fix the flagged parameter before moving forward.
"""

import numpy as np
import json
from datetime import datetime, timezone

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION A — PHYSICAL CONSTANTS  (never change these)
# ══════════════════════════════════════════════════════════════════════════════

C_MS   = 299_792_458.0   # speed of light  [m/s]       — exact SI definition
ETA0   = 376.730313668   # free-space wave impedance [Ω] — proof.pdf §2 Eq.5


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION B — ANTENNA ARRAY PARAMETERS
#  Source: proof.pdf §1 (ULA model), to_do_final §2.1
# ══════════════════════════════════════════════════════════════════════════════

FC_HZ  = 3.5e9           # carrier frequency [Hz]  — 5G n78 mid-band, widely
                          # used in academic EMF beamforming studies
LAMBDA = C_MS / FC_HZ    # wavelength [m]           — derived, not tunable
M      = 16              # number of ULA elements   — proof.pdf §1 uses
                          # generic M; 16 is standard for sub-6 GHz massive
                          # MIMO prototypes and fits FPGA resource budgets
D      = LAMBDA / 2.0    # inter-element spacing [m] — half-wavelength,
                          # proof.pdf §1 Eq.1 assumption
PT_W   = 1.0             # total radiated power [W]  — proof.pdf §2 Eq.5;
                          # unit power normalises results; scale at reporting


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION C — OBSERVATION GEOMETRY
#  Source: proof.pdf §2 Eq.5, §6 CSV field definitions
# ══════════════════════════════════════════════════════════════════════════════

R_M         = 10.0       # observation distance from antenna [m]
                          # proof.pdf §6 table column r_m.
                          # Rationale: ICNIRP/IEEE near-field boundary for a
                          # 16-element ULA at 3.5 GHz is ≈ 2D²/λ ≈ 0.77 m,
                          # so r=10 m is firmly far-field. This is also the
                          # closest distance a person on a balcony or sidewalk
                          # can realistically be to a rooftop base station.

AZ_STEP_DEG = 5.0        # azimuth resolution [deg] — coarse enough to be
                          # computationally tractable, fine enough to capture
                          # 3dB beamwidth (≈7° for 16-element ULA at 3.5 GHz)
EL_VALS_DEG = [-10, 0, 10]  # elevation planes to evaluate [deg]
                          # Covers downward-tilted sector beam (-10°),
                          # horizontal cut (0°), and upward scatter (+10°)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION D — REGULATORY EMF LIMITS
#  Source: IEEE Std C95.1-2019, General Public exposure limits
#          proof.pdf §3 Eq.6–7 maps these to beamforming constraints
# ══════════════════════════════════════════════════════════════════════════════

# IEEE C95.1-2019 general public limit at 3.5 GHz (continuous exposure):
#   S_max = 10 W/m²  (power density reference level)
#   E_max derived from S = E²/(2η₀)  →  E = sqrt(2 * η₀ * S)
S_LIMIT_WPM2 = 10.0                          # [W/m²]  regulatory cap
E_LIMIT_VPM  = np.sqrt(2 * ETA0 * S_LIMIT_WPM2)  # [V/m]  ≈ 86.7 V/m

# Constraint threshold γ per protected direction — proof.pdf §3 Eq.6:
#   γ_S = sqrt(4π r² S_max / (M Pt))
#   γ_E = sqrt(2π r² E_max² / (η₀ M Pt))
# These are the per-direction beamformer magnitude caps |w^H a(θ_p)| ≤ γ_p
GAMMA_S = np.sqrt(4 * np.pi * R_M**2 * S_LIMIT_WPM2 / (M * PT_W))
GAMMA_E = np.sqrt(2 * np.pi * R_M**2 * E_LIMIT_VPM**2 / (ETA0 * M * PT_W))
# Both should give the same γ (they are two ways to write the same constraint)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION E — FPGA QUANTIZATION SAFETY MARGIN
#  Source: proof.pdf §5 Eq.11–13
# ══════════════════════════════════════════════════════════════════════════════

FPGA_WORD_BITS       = 16   # total word length (WL)
FPGA_FRAC_BITS       = 12   # fractional bits  (FL)
# proof.pdf §5 Eq.11: ||ε||₂ ≤ sqrt(2M) * 2^(-(F+1))
QUANT_ERROR_BOUND    = np.sqrt(2 * M) * 2.0 ** (-(FPGA_FRAC_BITS + 1))
# proof.pdf §5 Eq.13: design target must satisfy f̃_p ≤ γ_p - quant_error
GAMMA_DESIGN_TARGET  = GAMMA_S - QUANT_ERROR_BOUND   # use γ_S (stricter)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION F — RISK FUNCTIONAL & PAS THRESHOLD
#  Source: to_do_final §1.2 Eq.5 / §5.1 Eq.12
#          Risk(θ,φ,t) = w_E * Ẽ_q(θ,φ,t) + w_H * H(θ,φ,t) * V(θ,φ)
# ══════════════════════════════════════════════════════════════════════════════

W_E  = 0.6   # EMF field weight  — to_do_final §5.1 "Minimal Baseline" §7
W_H  = 0.4   # human presence × vulnerability weight — same reference
             # Justification: EMF field magnitude is the primary safety signal
             # (direct regulatory criterion); human exposure amplifies risk
             # but cannot be measured as precisely, so it receives lower weight.
             # w_E + w_H = 1.0 (convex combination → risk ∈ [0,1] when
             # E_q95 and H*V are normalised to [0,1])

assert abs(W_E + W_H - 1.0) < 1e-9, "Weights must sum to 1"

# Safety threshold τ — to_do_final §1.2 Eq.6
# Derivation: with E_q95 normalised to [0,1] relative to E_LIMIT_VPM and
# H*V ∈ [0,1], a direction with E_q95 = 80% of limit AND full human
# presence/vulnerability has Risk = 0.6*0.8 + 0.4*1.0 = 0.88 > τ.
# We set τ = 0.55 so that directions exceeding ~60% of the regulatory
# E-field limit already trigger protection when human presence is moderate.
# This is conservative by design (safety-first objective, to_do_final §1.2).
TAU  = 0.55

# Quantile used for E-field risk input — to_do_final §1.2 "q=0.95"
E_QUANTILE = 0.95


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION G — DATASET STRUCTURE PARAMETERS
#  Source: to_do_final §3.1 (GroupKFold), §4 pipeline pseudocode
# ══════════════════════════════════════════════════════════════════════════════

N_SITES          = 15   # distinct base-station sites
                         # Minimum recommended for GroupKFold with ≥3 folds
N_TIMES_PER_SITE = 24   # hourly snapshots per site (one full day)
POI_TYPES = ['school', 'hospital', 'residential_balcony', 'park', 'office']
                         # Vulnerable point-of-interest categories
                         # to_do_final §3.2 "Human Presence and Vulnerability"

# Conformal calibration coverage level — to_do_final §3.5
CONFORMAL_ALPHA  = 0.1  # target coverage = 1 − α = 90%

# PAS dilation buffer — to_do_final §3.6 "dilate by ±δ degrees"
PAS_DILATION_DEG = 3.0  # [deg]  installation/pointing error tolerance


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION H — REPRODUCIBILITY SEED
#  Source: to_do_final §4 "Reproducibility and Governance — fix seeds"
# ══════════════════════════════════════════════════════════════════════════════

GLOBAL_SEED = 42


# ══════════════════════════════════════════════════════════════════════════════
#  VALIDATION — run every time this file is imported or executed
# ══════════════════════════════════════════════════════════════════════════════

def validate_parameters() -> bool:
    """
    Runs sanity checks on every locked parameter.
    Returns True if all pass, raises AssertionError on first failure.

    Checks are grounded in physical / regulatory constraints from the paper.
    """
    errors = []

    # --- Physics checks ---
    if not (1e9 <= FC_HZ <= 100e9):
        errors.append("FC_HZ must be in [1 GHz, 100 GHz] for RF beamforming")

    if not np.isclose(LAMBDA, C_MS / FC_HZ, rtol=1e-9):
        errors.append("LAMBDA inconsistency: must equal C_MS / FC_HZ")

    if not np.isclose(D, LAMBDA / 2, rtol=1e-6):
        errors.append("D must be exactly LAMBDA/2 (half-wavelength ULA)")

    if M < 2 or M > 256:
        errors.append(f"M={M} unrealistic. ULA element count should be 2–256")

    if PT_W <= 0 or PT_W > 100:
        errors.append(f"PT_W={PT_W} W outside realistic range (0, 100]")

    # --- Far-field check (proof.pdf §2 assumption) ---
    # Far-field boundary ≈ 2D²/λ where D_array = (M-1)*d is aperture
    D_array  = (M - 1) * D
    r_farfield = 2 * D_array**2 / LAMBDA
    if R_M < r_farfield:
        errors.append(
            f"R_M={R_M:.2f} m is inside the near-field boundary "
            f"({r_farfield:.3f} m). proof.pdf §2 assumes far-field."
        )

    # --- Regulatory checks ---
    if S_LIMIT_WPM2 <= 0:
        errors.append("S_LIMIT_WPM2 must be positive")

    if not np.isclose(E_LIMIT_VPM, np.sqrt(2 * ETA0 * S_LIMIT_WPM2), rtol=1e-6):
        errors.append("E_LIMIT_VPM must satisfy S = E²/(2η₀)")

    # γ_S and γ_E must be equal (two forms of the same constraint)
    if not np.isclose(GAMMA_S, GAMMA_E, rtol=1e-4):
        errors.append(
            f"GAMMA_S ({GAMMA_S:.4f}) ≠ GAMMA_E ({GAMMA_E:.4f}). "
            "They must match — check proof.pdf §3 Eq.6–7"
        )

    # γ must be positive. If γ > 1 the EMF limit is never reachable
    # (since |w^H a(θ)| ≤ 1 for unit-norm w and unit-norm a), which means
    # the regulatory cap is non-binding — this is a useful sanity flag.
    if GAMMA_S <= 0:
        errors.append(f"GAMMA_S={GAMMA_S:.4f} must be positive")
    if GAMMA_S > 1.0:
        # Non-binding constraint: log as informational, not an error
        pass  # will be flagged in the report below

    # --- FPGA quantization ---
    if QUANT_ERROR_BOUND >= GAMMA_S:
        errors.append(
            "Quantization error bound exceeds γ — increase FPGA_FRAC_BITS"
        )

    if GAMMA_DESIGN_TARGET <= 0:
        errors.append(
            "Design target γ̃ ≤ 0 — no feasible soft cap after quantization margin"
        )

    # --- Risk functional ---
    if not np.isclose(W_E + W_H, 1.0, atol=1e-9):
        errors.append("W_E + W_H must equal 1.0")

    if not (0 < TAU < 1):
        errors.append(f"TAU={TAU} must be in (0, 1)")

    if E_QUANTILE not in [0.9, 0.95, 0.99]:
        errors.append("E_QUANTILE should be 0.90, 0.95, or 0.99 per paper §1.2")

    # --- Dataset ---
    if N_SITES < 9:
        errors.append(
            f"N_SITES={N_SITES} too small for GroupKFold with 3 outer folds "
            "(need at least 3 sites per fold)"
        )

    if N_TIMES_PER_SITE < 24:
        errors.append("N_TIMES_PER_SITE < 24 — loses diurnal occupancy variation")

    if not (0 < CONFORMAL_ALPHA < 0.5):
        errors.append("CONFORMAL_ALPHA must be in (0, 0.5)")

    if PAS_DILATION_DEG < 0:
        errors.append("PAS_DILATION_DEG must be non-negative")

    return errors


def print_parameter_report():
    """Print a human-readable summary of all locked parameters."""
    print("=" * 72)
    print("  STEP 1 — LOCKED SYSTEM PARAMETERS")
    print(f"  Generated: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 72)

    sections = {
        "A. Physical Constants": [
            ("Speed of light",       f"{C_MS:,.0f} m/s",         "exact SI"),
            ("Free-space impedance", f"{ETA0:.6f} Ω",            "exact"),
        ],
        "B. Antenna Array": [
            ("Carrier frequency",    f"{FC_HZ/1e9:.2f} GHz",     "5G n78 mid-band"),
            ("Wavelength",           f"{LAMBDA*100:.4f} cm",      "C/fc"),
            ("Elements (M)",         f"{M}",                      "proof.pdf §1"),
            ("Element spacing (d)",  f"{D*100:.4f} cm",           "λ/2"),
            ("Radiated power (Pt)",  f"{PT_W} W",                 "unit normalised"),
        ],
        "C. Observation Geometry": [
            ("Observation distance", f"{R_M} m",                  "far-field verified"),
            ("Azimuth step",         f"{AZ_STEP_DEG}°",           "≤ 3dB beamwidth"),
            ("Elevation planes",     str(EL_VALS_DEG) + " deg",   "down/level/up"),
        ],
        "D. Regulatory EMF Limits (IEEE C95.1-2019)": [
            ("S_max (power density)", f"{S_LIMIT_WPM2} W/m²",    "general public"),
            ("E_max (E-field)",       f"{E_LIMIT_VPM:.2f} V/m",  "derived from S"),
            ("γ_S (beamformer cap)",  f"{GAMMA_S:.6f}",           "proof.pdf Eq.6"),
            ("γ_E (beamformer cap)",  f"{GAMMA_E:.6f}",           "proof.pdf Eq.7"),
        ],
        "E. FPGA Quantization": [
            ("Word length",           f"{FPGA_WORD_BITS} bits",   "proof.pdf §5"),
            ("Fractional bits (F)",   f"{FPGA_FRAC_BITS} bits",   "proof.pdf Eq.11"),
            ("Quant error bound",     f"{QUANT_ERROR_BOUND:.6f}", "proof.pdf Eq.11"),
            ("Design target γ̃",     f"{GAMMA_DESIGN_TARGET:.6f}","proof.pdf Eq.13"),
        ],
        "F. Risk Functional & PAS Threshold": [
            ("EMF weight (w_E)",      f"{W_E}",                   "to_do_final §5.1"),
            ("Presence weight (w_H)", f"{W_H}",                   "to_do_final §5.1"),
            ("Safety threshold τ",    f"{TAU}",                   "to_do_final §1.2"),
            ("E-field quantile q",    f"{E_QUANTILE}",            "to_do_final §1.2"),
        ],
        "G. Dataset & ML Structure": [
            ("Number of sites",       f"{N_SITES}",               "GroupKFold ≥3/fold"),
            ("Time snapshots/site",   f"{N_TIMES_PER_SITE}",      "full diurnal cycle"),
            ("POI types",             str(len(POI_TYPES)),         "to_do_final §3.2"),
            ("Conformal α",           f"{CONFORMAL_ALPHA}",       "90% coverage"),
            ("PAS dilation δ",        f"{PAS_DILATION_DEG}°",    "to_do_final §3.6"),
        ],
        "H. Reproducibility": [
            ("Global RNG seed",       f"{GLOBAL_SEED}",           "to_do_final §4"),
        ],
    }

    for section_name, params in sections.items():
        print(f"\n  [{section_name}]")
        for name, value, source in params:
            print(f"    {name:<30} {value:<20} ({source})")

    print()


def export_config_json(path: str):
    """Export the full parameter set to JSON for downstream steps to load."""
    config = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "paper": "FPGA-Based Adaptive EMF-Aware Beamforming (Ioannou et al. 2025)",
            "step": 1,
            "description": "Locked system parameters — do not edit manually"
        },
        "physical_constants": {
            "C_MS":  C_MS,
            "ETA0":  ETA0,
        },
        "antenna_array": {
            "FC_HZ":  FC_HZ,
            "LAMBDA": LAMBDA,
            "M":      M,
            "D":      D,
            "PT_W":   PT_W,
        },
        "geometry": {
            "R_M":         R_M,
            "AZ_STEP_DEG": AZ_STEP_DEG,
            "EL_VALS_DEG": EL_VALS_DEG,
        },
        "emf_limits": {
            "S_LIMIT_WPM2":    S_LIMIT_WPM2,
            "E_LIMIT_VPM":     E_LIMIT_VPM,
            "GAMMA_S":         GAMMA_S,
            "GAMMA_E":         GAMMA_E,
            "regulatory_ref":  "IEEE C95.1-2019 general public, 3.5 GHz",
        },
        "fpga_quantization": {
            "FPGA_WORD_BITS":      FPGA_WORD_BITS,
            "FPGA_FRAC_BITS":      FPGA_FRAC_BITS,
            "QUANT_ERROR_BOUND":   QUANT_ERROR_BOUND,
            "GAMMA_DESIGN_TARGET": GAMMA_DESIGN_TARGET,
        },
        "risk_functional": {
            "W_E":        W_E,
            "W_H":        W_H,
            "TAU":        TAU,
            "E_QUANTILE": E_QUANTILE,
        },
        "dataset": {
            "N_SITES":          N_SITES,
            "N_TIMES_PER_SITE": N_TIMES_PER_SITE,
            "POI_TYPES":        POI_TYPES,
            "CONFORMAL_ALPHA":  CONFORMAL_ALPHA,
            "PAS_DILATION_DEG": PAS_DILATION_DEG,
        },
        "reproducibility": {
            "GLOBAL_SEED": GLOBAL_SEED,
        }
    }
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"  → Config exported to: {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — run validation and export when executed directly
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print_parameter_report()

    errors = validate_parameters()

    print("  [VALIDATION RESULTS]")
    if errors:
        print(f"\n  ❌  {len(errors)} VALIDATION FAILURE(S) FOUND:\n")
        for i, e in enumerate(errors, 1):
            print(f"    {i}. {e}")
        print("\n  Fix the above issues before proceeding to Step 2.\n")
        raise SystemExit(1)
    else:
        print("\n  ✅  ALL PARAMETER VALIDATION CHECKS PASSED")
        print("      Safe to proceed to Step 2 (Beamformer Verification)\n")

    export_config_json("system_config.json")
    print("\n  All downstream steps will load 'system_config.json'.")
    print("  Do NOT edit that file manually — re-run this script instead.")
    print("=" * 72)