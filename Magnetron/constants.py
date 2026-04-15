"""
Physical constants and default simulation parameters for the magnetron
thin-film deposition simulator.  All quantities are in SI units unless
a comment states otherwise.
"""

import numpy as np

# ── Physical constants ─────────────────────────────────────────────────────────
E_CHARGE      = 1.602176634e-19   # C  (elementary charge)
M_ELECTRON    = 9.1093837015e-31  # kg
M_PROTON      = 1.67262192369e-27 # kg
K_BOLTZMANN   = 1.380649e-23      # J/K
EPS_0         = 8.8541878128e-12  # F/m  (vacuum permittivity)
MU_0          = 4 * np.pi * 1e-7  # H/m  (vacuum permeability)
N_AVOGADRO    = 6.02214076e23     # mol⁻¹

# ── Working gas: Argon ─────────────────────────────────────────────────────────
M_AR          = 39.948 * M_PROTON # kg  (Ar atom/ion mass)
D_AR          = 3.40e-10          # m   (kinetic diameter, for mean-free-path)
Z_AR          = 18                # atomic number

# ── Target material: Copper ────────────────────────────────────────────────────
M_CU_ATOM     = 63.546e-3 / N_AVOGADRO  # kg  (mass per atom)
M_CU_MOL      = 63.546e-3               # kg/mol
Z_CU          = 29
RHO_CU        = 8960.0           # kg/m³
U_S_CU        = 3.52             # eV  (surface binding energy)
E_TH_CU_AR    = 17.0             # eV  (sputtering threshold, Cu by Ar)

# ── Process parameters ─────────────────────────────────────────────────────────
PRESSURE      = 0.5              # Pa   (working gas pressure)
VOLTAGE       = 400.0            # V    (|target bias|; target is at −VOLTAGE)
V_PLASMA      = 20.0             # V    (plasma potential above ground)
T_ELECTRON_EV = 3.0              # eV   (electron temperature)
ION_CURRENT_DENSITY = 5.0        # A/m² (ion current density at target)

# ── Geometry ───────────────────────────────────────────────────────────────────
CHAMBER_RADIUS      = 0.15       # m
CHAMBER_HEIGHT      = 0.10       # m
TARGET_RADIUS       = 0.075      # m
SUBSTRATE_RADIUS    = 0.075      # m
TARGET_SUBSTRATE_GAP = 0.08      # m   (target–substrate distance)

# Magnetron racetrack (erosion zone on target)
R_RACETRACK_INNER   = 0.020      # m
R_RACETRACK_OUTER   = 0.055      # m
R_RACETRACK         = (R_RACETRACK_INNER + R_RACETRACK_OUTER) / 2  # m

# ── Magnetic field (equivalent current-loop model for permanent magnets) ───────
# Inner pole: central cylinder (N pole, B pointing upward)
R_INNER_POLE   = 0.015           # m   (inner magnet radius)
I_INNER_EQUIV  = 1500.0          # A   (equivalent current per loop, tuned to B_peak)
# Outer pole: ring magnet (S pole, B pointing downward)
R_OUTER_POLE   = 0.062           # m   (outer magnet radius)
I_OUTER_EQUIV  = -1200.0         # A   (negative → opposite field direction)
# Both sets of magnets sit slightly below the target surface
Z_MAGNET_TOP   =  0.000          # m   (top face of magnets = target surface)
Z_MAGNET_BOT   = -0.012          # m   (bottom face of magnets)

# ── Paschen breakdown constants for Argon ─────────────────────────────────────
# Paschen law: V_b = B_PASCH * p * d / (ln(A_PASCH * p * d) − ln(ln(1+1/γ)))
# Derived from α = A·p·exp(−B/(E/p)) with p [Pa], d [m]
A_PASCH  = 10900.0               # m⁻¹ Pa⁻¹  (≈ 11.5 cm⁻¹ Torr⁻¹ for Ar)
B_PASCH  = 176500.0              # V m⁻¹ Pa⁻¹ (≈ 180 V cm⁻¹ Torr⁻¹ for Ar)
GAMMA_SE = 0.07                  # secondary electron emission coefficient (Cu)

# ── Monte-Carlo simulation ─────────────────────────────────────────────────────
N_MC_ATOMS        = 15000        # atoms per Monte-Carlo run
DEPOSITION_TIME   = 60.0         # s
STICKING_COEFF    = 1.0          # Cu sticking on room-temp substrate ≈ 1
