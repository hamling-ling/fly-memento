"""Parameters for the tagless S x P model.

Times are biological minutes. Values marked as the owner's representative
point are copied from the 2026-12-25 scheme. Values marked as chosen after
seeing a result are disclosed again in the Japanese report.
"""

from __future__ import annotations

# Front end. Same sizes as the first reduced model.
N_KC = 100
N_PN = 9
N_CLAWS = 4
K_ACTIVE = 10
N_COMPARTMENTS = 3
KC_FLOOR = 0.03
CS_PLUS_HUE = 0.0
CS_MINUS_HUE = 240.0

# MaleCNS-derived compartment readout already packaged for the first model.
# gamma1pedc, gamma2a'1, a'2a2. The tagless connection uses one DAN pulse
# for every compartment, so these weights do not separate the compartments.
GAINS = (0.21, 0.46, 0.33)

# Synaptic lifetimes. Owner representative point. Assumptions, not measured
# time constants.
TAU_S = 30.0
TAU_A = 48.0 * 60.0
TAU_L = 7.0 * 24.0 * 60.0

# Supply chain. Owner example values.
TAU_PKA = 3.0
K_PKA = 0.2
TAU_C = 10.0
K_C = 0.1
TAU_Q = 90.0
TAU_P = 90.0

# Absolute scale of A and L after the owner connected the readout.
K_A = 0.0015
K_L = 0.018
# Exclusivity. Geometric mean of the owner's sweep range. No molecular source.
K_X = 0.01

# Reward loop. Owner representative point. tau_h has no molecular source.
KAPPA_M = 0.05
G_LOOP = 6.0
THETA_LOOP = 0.3
A_H = 7.0
TAU_H = 180.0
H_DECAY = 10080.0
S_HALF = 0.2

# Readout. Same depression depth as the first model.
DELTA = 0.8
APPROACH_GAIN = 1.25

# Protocol used as the owner's ruler. CS 1 min x 12.
CS_MIN = 1.0
N_TRIALS = 12
REST_SPACED = 15.0
REST_MASSED = 0.0
MASSED_CONTINUOUS_MIN = 12.0

# 2026-12-26 scheme. Middle-term component and MAPK wave.
# Owner representative point. tau_M window 120-360 min is the owner's
# reading of MTM lifetime, not a fitted constant. k_M, tau_W, g_MAPK
# and the PKA share 0.2 are owner example or adjustment values.
TAU_M = 180.0
K_M = 0.004
TAU_W = 10.0
G_MAPK = 0.6
PKA_SHARE = 0.2

# Integration step. 0.05 min keeps the fast PKA step (tau 3 min) resolved.
# The owner's printed table is matched more closely by Euler dt = 0.1 min;
# that coarser step is not used as the model's definition.
DT_MIN = 0.05

# Robot protocol lengths, biological minutes, from the first model.
ROBOT_COLOUR_MIN = 20.0
ROBOT_SHOCK_EVERY_MIN = 1.2
ROBOT_REST_SPACED = 15.0
ROBOT_REST_MASSED = 2.0
TAU_E_ROBOT = 2.0
ROBOT_CYCLES = 12
