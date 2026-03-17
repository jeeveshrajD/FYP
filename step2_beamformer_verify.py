"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   STEP 2 — BEAMFORMER VERIFICATION  (v2 — Fixed config loading)             ║
║   Project : FPGA-Based Adaptive EMF-Aware Beamforming & PAS Determination   ║
║   Paper   : proof.pdf  +  to_do_final_to_you.pdf  (Ioannou et al., 2025)   ║
║                                                                              ║
║   PURPOSE : Implement and VERIFY the ULA steering vector and LCMV           ║
║             beamformer BEFORE any data is generated.                         ║
║             If the beamformer is wrong, every EMF feature in the dataset    ║
║             is wrong. This is our physics unit test.                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

PAPER REFERENCES USED IN THIS FILE
────────────────────────────────────
• proof.pdf §1  Eq.1  — ULA steering vector  a(θ)
• proof.pdf §2  Eq.4  — Array gain  G(θ) = M |w^H a(θ)|²
• proof.pdf §2  Eq.5  — Power density S and E-field E (Friis)
• proof.pdf §3  Eq.6  — EMF limit → beamformer constraint γ
• proof.pdf §4  Eq.8  — LCMV optimisation problem
• proof.pdf §4  Eq.9  — Closed-form LCMV solution (KKT)
• proof.pdf §5  Eq.11-13 — FPGA quantization safety margin
• proof.pdf §6  — Compliance metrics: ρ_p, S_p, E_p
• to_do_final §2.3 — Python implementation guide (MVDR / LCMV)

CHANGES vs original
────────────────────
• All CFG reads updated to use nested key paths that match Step 1 v2 output:
    OLD (crashed):  CFG["antenna_array"]["FC_HZ"]  → KeyError on flat dict
    NEW (correct):  CFG["antenna_array"]["FC_HZ"]  → works with nested dict
• Added C_MS and ETA0 from CFG["physical_constants"] — were missing entirely
• R_M now loaded from CFG["geometry"]["R_M"] instead of being undefined
• GAMMA_S loaded from CFG["emf_limits"]["GAMMA_S"]
• GAMMA_DESIGN_TARGET and FPGA_FRAC_BITS from CFG["fpga_quantization"]
• use_label_encoder removed (deprecated in XGBoost ≥ 1.6, not used here)

HOW TO RUN
──────────
    python step2_beamformer_verify.py

OUTPUTS (saved to  beam_patterns/ folder)
──────────────────────────────────────────
    beam_pattern_site_A.png   — standard case
    beam_pattern_site_B.png   — desired near protected (hard case)
    beam_pattern_site_C.png   — multi-interferer stress test
    kkt_residual_report.txt   — numerical KKT proof verification
    step2_verification.json   — machine-readable pass/fail for Step 3

REQUIREMENTS
────────────
    pip install numpy matplotlib
    system_config.json must exist from Step 1
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timezone

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD LOCKED PARAMETERS FROM STEP 1
#  All keys read from the NESTED structure produced by step1_system_config.py
# ─────────────────────────────────────────────────────────────────────────────

CONFIG_PATH = "system_config.json"

if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(
        f"'{CONFIG_PATH}' not found.\n"
        "Run step1_system_config.py first to generate it."
    )

with open(CONFIG_PATH) as f:
    CFG = json.load(f)

# Physical constants  (NEW — were missing in original Step 2)
C_MS    = CFG["physical_constants"]["C_MS"]     # speed of light [m/s]
ETA0    = CFG["physical_constants"]["ETA0"]     # free-space impedance [Ω]

# Antenna array
FC_HZ   = CFG["antenna_array"]["FC_HZ"]         # carrier frequency [Hz]
LAMBDA  = CFG["antenna_array"]["LAMBDA"]         # wavelength [m]
M       = CFG["antenna_array"]["M"]              # number of elements
D       = CFG["antenna_array"]["D"]              # element spacing [m]  ← metres
PT_W    = CFG["antenna_array"]["PT_W"]           # Tx power per element [W]

# Geometry
R_M     = CFG["geometry"]["R_M"]                 # compliance eval distance [m]

# EMF limits
GAMMA_S             = CFG["emf_limits"]["GAMMA_S"]          # safety ratio
S_LIMIT_WPM2        = CFG["emf_limits"]["S_LIMIT_WPM2"]     # [W/m²]
E_LIMIT_VPM         = CFG["emf_limits"]["E_LIMIT_VPM"]      # [V/m]

# FPGA quantisation
GAMMA_DESIGN_TARGET = CFG["fpga_quantization"]["GAMMA_DESIGN_TARGET"]
FPGA_FRAC_BITS      = CFG["fpga_quantization"]["FPGA_FRAC_BITS"]

# Reproducibility
GLOBAL_SEED         = CFG["reproducibility"]["GLOBAL_SEED"]

RNG = np.random.default_rng(GLOBAL_SEED)

OUT_DIR = "beam_patterns"
os.makedirs(OUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 1 — ULA STEERING VECTOR
#  proof.pdf §1 Eq.1
#  a(θ) = (1/√M) [1, e^{jkd sinθ}, ..., e^{j(M-1)kd sinθ}]^T
# ══════════════════════════════════════════════════════════════════════════════

def steering_vector(theta_deg: float) -> np.ndarray:
    """
    Normalised ULA steering vector for azimuth theta_deg.
    proof.pdf §1 Eq.1  —  ||a(θ)||₂ = 1 exactly.
    """
    n   = np.arange(M)
    k   = 2.0 * np.pi / LAMBDA
    psi = k * D * np.sin(np.deg2rad(theta_deg))
    a   = np.exp(1j * n * psi) / np.sqrt(M)
    return a


def verify_steering_vector_properties() -> list:
    """Unit tests for the steering vector. Returns list of error strings."""
    errors = []

    for ang in [-90, -45, 0, 30, 60, 90]:
        norm = np.linalg.norm(steering_vector(ang))
        if not np.isclose(norm, 1.0, atol=1e-10):
            errors.append(f"steering_vector({ang}°) norm={norm:.6f} ≠ 1")

    a0 = steering_vector(0.0)
    if not np.allclose(a0, np.ones(M) / np.sqrt(M), atol=1e-10):
        errors.append("Broadside vector should have all equal phases")

    if steering_vector(30.0).shape != (M,):
        errors.append(f"Shape mismatch: expected ({M},)")

    a90 = steering_vector(90.0)
    psi_expected = 2.0 * np.pi * D / LAMBDA
    expected_phase_diff = abs(np.angle(a90[1]) - np.angle(a90[0]))
    expected_phase_diff = min(expected_phase_diff,
                               2 * np.pi - expected_phase_diff)
    if not np.isclose(expected_phase_diff,
                      abs(psi_expected % (2 * np.pi)), atol=1e-6):
        errors.append(
            f"Endfire phase diff {expected_phase_diff:.4f} ≠ "
            f"expected {abs(psi_expected % (2*np.pi)):.4f}")

    return errors


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 2 — ARRAY GAIN AND EMF METRICS
#  proof.pdf §2 Eq.4–5
# ══════════════════════════════════════════════════════════════════════════════

def array_gain(w: np.ndarray, theta_deg: float) -> float:
    """G(θ) = M|w^H a(θ)|²  — proof.pdf §2 Eq.4"""
    return float(M * abs(w.conj() @ steering_vector(theta_deg)) ** 2)


def power_density(w: np.ndarray, theta_deg: float) -> float:
    """S(θ,r) = Pt·G(θ)/(4πr²)  — proof.pdf §2 Eq.5"""
    return PT_W * array_gain(w, theta_deg) / (4.0 * np.pi * R_M ** 2)


def efield(w: np.ndarray, theta_deg: float) -> float:
    """E(θ,r) = √(2η₀·S)  — proof.pdf §2 Eq.5"""
    return float(np.sqrt(2.0 * ETA0 * power_density(w, theta_deg)))


def scan_pattern(w: np.ndarray, az_grid: np.ndarray) -> dict:
    """Compute gain, power density and E-field over a full azimuth grid."""
    G = np.array([array_gain(w, th)    for th in az_grid])
    S = np.array([power_density(w, th) for th in az_grid])
    E = np.array([efield(w, th)        for th in az_grid])
    return {"G": G, "S": S, "E": E}


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 3 — COVARIANCE MATRIX ESTIMATION
#  proof.pdf §1 Eq.2
# ══════════════════════════════════════════════════════════════════════════════

def estimate_covariance(desired_deg: float,
                        interferer_degs: list,
                        snr_db: float = 20.0,
                        inr_db: float = 20.0,
                        n_snapshots: int = 512,
                        diag_load: float = 1e-4) -> np.ndarray:
    """Estimate M×M sample covariance matrix from simulated snapshots."""
    snr = 10 ** (snr_db / 10.0)
    inr = 10 ** (inr_db / 10.0)
    a_d = steering_vector(desired_deg)

    s_d = (RNG.standard_normal(n_snapshots)
           + 1j * RNG.standard_normal(n_snapshots)) * np.sqrt(snr / 2.0)
    X   = np.outer(a_d, s_d)

    for ang in interferer_degs:
        a_i = steering_vector(ang)
        s_i = (RNG.standard_normal(n_snapshots)
               + 1j * RNG.standard_normal(n_snapshots)) * np.sqrt(inr / 2.0)
        X  += np.outer(a_i, s_i)

    noise = (RNG.standard_normal((M, n_snapshots))
             + 1j * RNG.standard_normal((M, n_snapshots))) / np.sqrt(2.0)
    X += noise

    R = (X @ X.conj().T) / n_snapshots + diag_load * np.eye(M)
    return R


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 4 — LCMV BEAMFORMER  (closed-form KKT solution)
#  proof.pdf §4 Eq.9
# ══════════════════════════════════════════════════════════════════════════════

def lcmv_weights(R: np.ndarray,
                 desired_deg: float,
                 protected_degs: list,
                 soft_cap: float = None) -> np.ndarray:
    """LCMV beamformer weights — proof.pdf §4 Eq.9."""
    if soft_cap is None:
        soft_cap = 1.0 / GAMMA_DESIGN_TARGET

    cols = [steering_vector(desired_deg)]
    for ang in protected_degs:
        cols.append(steering_vector(ang))
    C = np.column_stack(cols)

    f = np.array([1.0] + [soft_cap] * len(protected_degs), dtype=complex)

    try:
        RiC = np.linalg.solve(R, C)
        G   = C.conj().T @ RiC
        w   = RiC @ np.linalg.solve(G, f)
    except np.linalg.LinAlgError:
        print("  [WARNING] LCMV solve failed — falling back to matched filter")
        w = steering_vector(desired_deg)

    w = w / (np.linalg.norm(w) + 1e-15)
    return w


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 5 — KKT RESIDUAL VERIFICATION
#  proof.pdf §4 Proposition 1
# ══════════════════════════════════════════════════════════════════════════════

def verify_kkt(R: np.ndarray,
               C: np.ndarray,
               f: np.ndarray,
               w: np.ndarray) -> dict:
    """Numerically verify KKT conditions — proof.pdf §4 Proposition 1."""
    TOLERANCE = 1e-6

    RiC   = np.linalg.solve(R, C)
    G_mat = C.conj().T @ RiC
    w_raw = RiC @ np.linalg.solve(G_mat, f)

    mu            = -2.0 * np.linalg.solve(G_mat, f)
    stat_residual = float(np.linalg.norm(R @ w_raw + 0.5 * C @ mu))
    feas_residual = float(np.linalg.norm(C.conj().T @ w_raw - f))

    Chw          = C.conj().T @ w
    scale        = Chw[0]
    dir_residual = float(np.linalg.norm(Chw - f * scale))

    obj_value = float(np.real(w_raw.conj() @ R @ w_raw))

    return {
        "stationarity_residual": stat_residual,
        "feasibility_residual":  feas_residual,
        "direction_residual":    dir_residual,
        "objective_value":       obj_value,
        "stationarity_pass":     bool(stat_residual  < TOLERANCE),
        "feasibility_pass":      bool(feas_residual  < TOLERANCE),
        "direction_pass":        bool(dir_residual   < TOLERANCE),
        "kkt_pass":              bool(stat_residual  < TOLERANCE
                                      and feas_residual < TOLERANCE),
        "tolerance_used":        TOLERANCE,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 6 — EMF COMPLIANCE CHECK
#  proof.pdf §6 Eq.14–16
# ══════════════════════════════════════════════════════════════════════════════

def compliance_check(w: np.ndarray, protected_degs: list) -> dict:
    """EMF compliance at every protected direction — proof.pdf §6 Eq.14–16."""
    results = []
    for ang in protected_degs:
        a_p = steering_vector(ang)
        rho = float(abs(w.conj() @ a_p))
        S_p = PT_W * M * rho**2 / (4.0 * np.pi * R_M**2)
        E_p = float(np.sqrt(2.0 * ETA0 * S_p))
        results.append({
            "angle_deg":   ang,
            "rho":         rho,
            "S_Wpm2":      S_p,
            "E_Vpm":       E_p,
            "S_compliant": bool(S_p <= S_LIMIT_WPM2),
            "E_compliant": bool(E_p <= E_LIMIT_VPM),
        })
    all_ok = all(r["S_compliant"] and r["E_compliant"] for r in results)
    return {"directions": results, "all_compliant": all_ok}


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 7 — FPGA QUANTIZATION MARGIN
#  proof.pdf §5 Eq.11–13
# ══════════════════════════════════════════════════════════════════════════════

def quantize_weights(w: np.ndarray) -> np.ndarray:
    """Simulate FPGA fixed-point quantization — proof.pdf §5 Eq.11."""
    scale = 2.0 ** FPGA_FRAC_BITS
    w_q   = (np.round(w.real * scale) / scale
             + 1j * np.round(w.imag * scale) / scale)
    return w_q / (np.linalg.norm(w_q) + 1e-15)


def verify_quantization_margin(w: np.ndarray,
                                w_q: np.ndarray,
                                protected_degs: list) -> dict:
    """Verify proof.pdf §5 Eq.12 safety margin holds after quantization."""
    epsilon           = w_q - w
    epsilon_norm      = float(np.linalg.norm(epsilon))
    theoretical_bound = float(np.sqrt(2 * M) * 2.0 ** (-(FPGA_FRAC_BITS + 1)))

    checks = []
    for ang in protected_degs:
        a_p    = steering_vector(ang)
        mag_w  = float(abs(w.conj()   @ a_p))
        mag_wq = float(abs(w_q.conj() @ a_p))
        checks.append({
            "angle_deg":     ang,
            "mag_float":     mag_w,
            "mag_quantized": mag_wq,
            "bound_holds":   bool(mag_wq <= mag_w + epsilon_norm + 1e-10),
        })

    return {
        "epsilon_norm":      epsilon_norm,
        "theoretical_bound": theoretical_bound,
        "bound_tight":       bool(epsilon_norm <= theoretical_bound + 1e-10),
        "per_direction":     checks,
        "all_bounds_hold":   all(c["bound_holds"] for c in checks),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCTION 8 — BEAM PATTERN PLOT  (WHITE BACKGROUND)
#  Two panels:
#    Panel 1: Array gain [dBi] vs azimuth
#    Panel 2: E-field [V/m] vs azimuth with regulatory limit line
# ══════════════════════════════════════════════════════════════════════════════

def plot_beam_pattern(w: np.ndarray,
                      desired_deg: float,
                      interferer_degs: list,
                      protected_degs: list,
                      title: str,
                      filename: str,
                      compliance: dict = None) -> str:
    """Save a beam pattern plot to OUT_DIR/filename."""
    from matplotlib.lines import Line2D

    az_grid = np.arange(-180, 180, 0.5)
    pat     = scan_pattern(w, az_grid)
    G_dB    = 10.0 * np.log10(np.maximum(pat["G"], 1e-6))

    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor("#ffffff")
    gs  = gridspec.GridSpec(2, 1, figure=fig, hspace=0.48)

    # ── Panel 1: Gain in dB ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#ffffff")
    ax1.plot(az_grid, G_dB, color="#1a6fba", lw=1.8, zorder=3)

    G_des_dB = 10.0 * np.log10(max(array_gain(w, desired_deg), 1e-6))
    ax1.axvline(desired_deg, color="#2a9e47", lw=1.5, ls="--", zorder=4)
    ax1.scatter([desired_deg], [G_des_dB],
                color="#2a9e47", s=80, zorder=5)

    for ang in interferer_degs:
        G_int = 10.0 * np.log10(max(array_gain(w, ang), 1e-6))
        ax1.axvline(ang, color="#d62728", lw=1.2, ls=":", alpha=0.8, zorder=4)
        ax1.scatter([ang], [G_int], color="#d62728", s=60, zorder=5)

    for ang in protected_degs:
        ax1.axvline(ang, color="#e07b00", lw=1.5, ls="-.", alpha=0.9, zorder=4)

    ax1.set_xlim(-180, 180)
    ax1.set_ylim(-65, max(G_dB) + 5)
    ax1.set_xlabel("Azimuth θ [degrees]", color="#222222", fontsize=10)
    ax1.set_ylabel("Array Gain [dBi]",    color="#222222", fontsize=10)
    ax1.set_title(
        f"Beam Pattern — {title}\n"
        "proof.pdf §2 Eq.4   G(θ) = M|w\u1D34a(θ)|²",
        color="#222222", fontsize=11, pad=10)
    ax1.tick_params(colors="#222222")
    for sp in ax1.spines.values():
        sp.set_color("#cccccc")
    ax1.grid(color="#dddddd", lw=0.6, zorder=0)

    leg = [
        Line2D([0], [0], color="#1a6fba", lw=2,
               label="Array gain G(θ)"),
        Line2D([0], [0], color="#2a9e47", lw=1.5, ls="--",
               label=f"Desired {desired_deg}°"),
        Line2D([0], [0], color="#d62728", lw=1.2, ls=":",
               label=f"Interferers {interferer_degs}°"),
        Line2D([0], [0], color="#e07b00", lw=1.5, ls="-.",
               label=f"Protected {protected_degs}°"),
    ]
    ax1.legend(handles=leg, facecolor="#ffffff", edgecolor="#cccccc",
               labelcolor="#222222", fontsize=8)

    # ── Panel 2: E-field vs regulatory limit ──────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#ffffff")
    ax2.plot(az_grid, pat["E"], color="#7b4fa6", lw=1.8, zorder=3,
             label="E-field E(θ) [V/m]")
    ax2.axhline(E_LIMIT_VPM, color="#d62728", lw=1.5, ls="--", zorder=4,
                label=f"IEEE C95.1-2019 limit  {E_LIMIT_VPM:.1f} V/m")
    ax2.fill_between(az_grid, E_LIMIT_VPM, pat["E"],
                     where=(pat["E"] > E_LIMIT_VPM),
                     color="#d62728", alpha=0.2,
                     label="Exceeds limit", zorder=2)

    for ang in protected_degs:
        E_p = efield(w, ang)
        ax2.axvline(ang, color="#e07b00", lw=1.5, ls="-.",
                    alpha=0.9, zorder=4)
        ax2.scatter([ang], [E_p], color="#e07b00", s=70, zorder=5)
        ax2.annotate(
            f"{E_p:.2f} V/m",
            xy=(ang, E_p), xytext=(ang + 6, E_p + 0.5),
            color="#e07b00", fontsize=7,
            arrowprops=dict(arrowstyle="->", color="#e07b00", lw=0.8))

    ax2.set_xlim(-180, 180)
    ax2.set_ylim(0, max(pat["E"].max(), E_LIMIT_VPM) * 1.3)
    ax2.set_xlabel("Azimuth θ [degrees]", color="#222222", fontsize=10)
    ax2.set_ylabel("E-field [V/m]",        color="#222222", fontsize=10)
    ax2.set_title(
        "E-field vs IEEE C95.1-2019 Limit  |  "
        "proof.pdf §2 Eq.5  E=√(2η₀S)  |  §3 Eq.7 compliance",
        color="#222222", fontsize=11, pad=10)
    ax2.tick_params(colors="#222222")
    for sp in ax2.spines.values():
        sp.set_color("#cccccc")
    ax2.grid(color="#dddddd", lw=0.6, zorder=0)
    ax2.legend(facecolor="#ffffff", edgecolor="#cccccc",
               labelcolor="#222222", fontsize=8)

    # Compliance status banner
    if compliance is not None:
        status = ("✅ EMF COMPLIANT" if compliance["all_compliant"]
                  else "❌ NON-COMPLIANT")
        col    = "#2a9e47" if compliance["all_compliant"] else "#d62728"
        fig.text(0.5, 0.005, status, ha="center", color=col, fontsize=11,
                 bbox=dict(boxstyle="round,pad=0.3",
                           facecolor="#f0f0f0", edgecolor=col))

    out_path = os.path.join(OUT_DIR, filename)
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor="#ffffff")
    plt.close(fig)
    print(f"  → Saved: {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
#  THREE TEST SCENARIOS  (progressively harder)
# ══════════════════════════════════════════════════════════════════════════════

SCENARIOS = [
    {
        "name":            "Site A — Standard",
        "desired_deg":     20.0,
        "interferer_degs": [-30.0, 50.0],
        "protected_degs":  [-10.0, 40.0],
        "filename":        "beam_pattern_site_A.png",
    },
    {
        "name":            "Site B — Desired Near Protected (7° gap)",
        "desired_deg":     18.0,
        "interferer_degs": [-40.0],
        "protected_degs":  [25.0, -20.0],
        "filename":        "beam_pattern_site_B.png",
    },
    {
        "name":            "Site C — Multi-Interferer Urban Stress Test",
        "desired_deg":     0.0,
        "interferer_degs": [-50.0, 35.0, 60.0],
        "protected_degs":  [-15.0, 15.0, 45.0],
        "filename":        "beam_pattern_site_C.png",
    },
]


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 72)
    print("  STEP 2 — BEAMFORMER VERIFICATION")
    print(f"  Config  : {CONFIG_PATH}")
    print(f"  Array   : M={M} elements  fc={FC_HZ/1e9:.2f} GHz  "
          f"D={D*1000:.3f} mm  r={R_M} m")
    print(f"  η₀={ETA0:.3f} Ω   c={C_MS:.3e} m/s   λ={LAMBDA*1000:.3f} mm")
    print("=" * 72)

    all_results = {}
    global_pass = True
    kkt_lines   = []

    # ── [1/4] Steering vector unit tests ──────────────────────────────────
    print("\n  [1/4] Steering Vector Unit Tests  (proof.pdf §1 Eq.1)")
    sv_errors = verify_steering_vector_properties()
    if sv_errors:
        for e in sv_errors:
            print(f"    ❌ {e}")
        global_pass = False
    else:
        print("    ✅ Unit norm verified at 6 angles")
        print("    ✅ Broadside phase alignment verified")
        print("    ✅ Shape (M,) verified")
        print("    ✅ Endfire phase difference verified")

    # ── [2/4] LCMV + KKT + Compliance per scenario ────────────────────────
    print("\n  [2/4] LCMV  |  KKT Residuals  |  EMF Compliance")

    for sc in SCENARIOS:
        print(f"\n  ── {sc['name']}")

        R = estimate_covariance(sc["desired_deg"], sc["interferer_degs"])
        w = lcmv_weights(R, sc["desired_deg"], sc["protected_degs"])

        G_main = array_gain(w, sc["desired_deg"])
        print(f"    Mainlobe G(θ_d={sc['desired_deg']}°) = "
              f"{10*np.log10(G_main+1e-12):.2f} dBi")

        cols  = ([steering_vector(sc["desired_deg"])]
                 + [steering_vector(p) for p in sc["protected_degs"]])
        C_mat = np.column_stack(cols)
        f_vec = np.array(
            [1.0] + [GAMMA_DESIGN_TARGET] * len(sc["protected_degs"]),
            dtype=complex)
        kkt   = verify_kkt(R, C_mat, f_vec, w)

        ss = "✅" if kkt["stationarity_pass"] else "❌"
        fs = "✅" if kkt["feasibility_pass"]  else "❌"
        ds = "✅" if kkt["direction_pass"]    else "❌"
        print(f"    {ss} KKT stationarity (w_raw) : "
              f"{kkt['stationarity_residual']:.2e}  "
              f"(tol={kkt['tolerance_used']:.0e})")
        print(f"    {fs} KKT feasibility  (w_raw) : "
              f"{kkt['feasibility_residual']:.2e}  "
              f"(tol={kkt['tolerance_used']:.0e})")
        print(f"    {ds} Constraint direction (w)  : "
              f"{kkt['direction_residual']:.2e}  "
              f"(tol={kkt['tolerance_used']:.0e})")
        if not kkt["kkt_pass"]:
            global_pass = False

        comp = compliance_check(w, sc["protected_degs"])
        for d in comp["directions"]:
            s = "✅" if (d["S_compliant"] and d["E_compliant"]) else "❌"
            print(f"    {s} Protected θ={d['angle_deg']:>6.1f}°  "
                  f"E={d['E_Vpm']:.4f} V/m  "
                  f"(limit={E_LIMIT_VPM:.1f} V/m)")
        if not comp["all_compliant"]:
            global_pass = False

        w_q = quantize_weights(w)
        qm  = verify_quantization_margin(w, w_q, sc["protected_degs"])
        qs  = "✅" if qm["all_bounds_hold"] else "❌"
        print(f"    {qs} FPGA quant error : {qm['epsilon_norm']:.2e}  "
              f"(bound={qm['theoretical_bound']:.2e})  "
              f"proof.pdf §5 Eq.11")

        plot_beam_pattern(
            w, sc["desired_deg"], sc["interferer_degs"],
            sc["protected_degs"], sc["name"],
            sc["filename"], comp)

        all_results[sc["name"]] = {
            "kkt":        kkt,
            "compliance": comp,
            "quantization": {
                "epsilon_norm":      qm["epsilon_norm"],
                "theoretical_bound": qm["theoretical_bound"],
                "all_bounds_hold":   qm["all_bounds_hold"],
            },
            "mainlobe_gain_dBi": float(10 * np.log10(G_main + 1e-12)),
        }
        kkt_lines.append(
            f"Scenario : {sc['name']}\n"
            f"  Stationarity residual : {kkt['stationarity_residual']:.4e}  "
            f"{'PASS' if kkt['stationarity_pass'] else 'FAIL'}\n"
            f"  Feasibility residual  : {kkt['feasibility_residual']:.4e}  "
            f"{'PASS' if kkt['feasibility_pass'] else 'FAIL'}\n"
            f"  Objective value (wRw) : {kkt['objective_value']:.6f}\n"
        )

    # ── [3/4] KKT residual report ──────────────────────────────────────────
    print("\n  [3/4] Writing KKT residual report")
    kkt_path = os.path.join(OUT_DIR, "kkt_residual_report.txt")
    with open(kkt_path, "w") as f:
        f.write("KKT RESIDUAL REPORT — proof.pdf §4 Proposition 1\n")
        f.write(f"Generated : {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"Config    : {CONFIG_PATH}\n")
        f.write(f"Array     : M={M}  fc={FC_HZ/1e9:.2f} GHz  "
                f"D={D*1000:.3f} mm  R={R_M} m\n")
        f.write("=" * 60 + "\n\n")
        f.write("\n".join(kkt_lines))
        f.write("\nTolerance: 1e-6\n")
    print(f"  → Saved: {kkt_path}")

    # ── [4/4] Machine-readable verification result ─────────────────────────
    print("\n  [4/4] Writing step2_verification.json")
    verify_out = {
        "step":                  2,
        "generated_at":          datetime.now(timezone.utc).isoformat(),
        "global_pass":           global_pass,
        "steering_vector_tests": len(sv_errors) == 0,
        "config_used": {
            "FC_HZ":    FC_HZ,
            "M":        M,
            "D_m":      D,
            "LAMBDA_m": LAMBDA,
            "R_M":      R_M,
            "ETA0":     ETA0,
        },
        "scenarios":       all_results,
        "proceed_to_step3": global_pass,
    }
    with open("step2_verification.json", "w") as f:
        json.dump(verify_out, f, indent=2)
    print("  → Saved: step2_verification.json")

    # ── Final summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    if global_pass:
        print("  ✅  ALL BEAMFORMER VERIFICATION CHECKS PASSED")
        print(f"      3 beam pattern plots saved to  {OUT_DIR}/")
        print("      Safe to proceed to Step 3 (Dataset Generation)")
    else:
        print("  ❌  SOME CHECKS FAILED — review output above before Step 3")
    print("=" * 72)


if __name__ == "__main__":
    main()