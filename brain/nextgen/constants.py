"""Time constants fixed from literature timescales before any separation test.

Values are biological minutes unless the name ends in ``_MS``. Membrane
constants stay in milliseconds and are never multiplied by the slow-layer
compression. Gains that are not timescales were set once, on naive sparse
coding and on a single punished presentation, and then frozen for every
protocol, shuffle, and ablation.
"""

from __future__ import annotations

# Slow-layer compression used only for the molecular clock, matching the
# first model. Membrane time is not compressed.
DEFAULT_COMPRESSION = 5.0

# Main protocol, Tully and Quinn 1985 and Yu et al. 2006.
CS_MIN = 1.0
SHOCKS_PER_CS = 12
# 12 shocks inside 1 min. Interval is 5 s. Refractory must be shorter.
SHOCK_INTERVAL_MIN = CS_MIN / SHOCKS_PER_CS
REFRACTORY_MIN = 2.0 / 60.0  # 2 s; engineering choice under the 5 s interval
N_CYCLES = 5
ITI_SPACED_MIN = 15.0
ITI_MASSED_MIN = 0.0

# Comparison protocol kept from the first model. Same time constants.
LONG_CS_MIN = 20.0
LONG_SHOCK_EVERY_MIN = 1.2
LONG_IN_VIEW_MIN = 1.0

# Eligibility. CS-US pairing in flies is on the order of seconds. 15 s is
# an assumption inside that range, short enough that a 15 min rest clears it.
TAU_E_MIN = 2.0 / 60.0  # 2 s; refreshed while the colour stays on

# Plasticity signal q. Fast relative to the tag, slower than a spike.
TAU_Q_MIN = 0.50

# Short-term component. Tully and Quinn 1985: early memory decays over
# minutes to about an hour. 45 min is an assumption on that scale.
TAU_S_MIN = 45.0

# ARM. Tully et al. 1994: cycloheximide-resistant memory lasting many hours.
# 24 h matches the first model's ARM scale and is an assumption.
TAU_ARM_MIN = 24.0 * 60.0

# Long-term component. Days-long retention after spaced training
# (Tully and Quinn 1985). 7 days matches the first model and is an assumption.
TAU_L_MIN = 7.0 * 24.0 * 60.0

# Synaptic tag. Frey and Morris 1997: the tag decays in less than 3 h.
# Weak-before-strong capture succeeds at 1 h and fails or weakens at 2-4 h
# (Frey and Morris 1998). 120 min is the literature-scale candidate.
# It is a mammalian hippocampal result, not a measurement in the fly MB.
TAU_TAG_MIN = 120.0

# Supply chain. CXM leaves memory intact through about 3 h and impairs it
# from about 6 h (Tully et al. 1994; Krashes and Waddell 2008). CREB-dependent
# transcription after spaced training is observed over hours (Hirano et al.
# 2016; Yin et al. 1994). The cascade below puts the protein peak a few
# hours after training onset. Individual taus are assumptions on that scale.
TAU_X_MIN = 30.0
TAU_R_MIN = 60.0
TAU_M_MIN = 45.0
TAU_P_MIN = 60.0

# Coincidence average. Plaçais et al. 2012 oscillations are seconds-scale
# in the fly; the first model's reduced oscillator has a period of several
# biological minutes. 10 min averages a few of those cycles. Assumption.
TAU_Z_MIN = 10.0

# Slow suppression of MP1/MV1 oscillation.
# Rise: a punished minute is enough to load the state. Assumption.
# Recovery: Plaçais et al. 2012 still saw weakened oscillation 30-45 min
# after massed training, so recovery is slower than that window. 45 min
# is an assumption on that scale, not a value fitted to the separation.
TAU_SIGMA_RISE_MIN = 2.0
TAU_PHI_MIN = 90.0
# Supply eligibility after a cycle. Shorter than the 15 min spaced rest
# would erase the ITI drive; 20 min lets one rest still see the trace.
# Assumption.
TAU_W_MIN = 20.0

# Quiet-period average of KC population rate, used only when chi is enabled.
TAU_RBAR_MIN = 2.0

# Membrane. KC time constant of order 10-20 ms is a common modelling range
# (the research log used 5 ms). Not measured here.
DT_MS = 1.0
TAU_V_MS = 20.0
TAU_A_MS = 10.0
TAU_ADAPT_MS = 50.0
TAU_U_MS = 20.0
REFRACTORY_MS = 2.0
E_L = 0.0
V_RESET = 0.0
V_THRESH = 1.0
ELECTRICAL_MS = 200.0

# Frozen gains. Chosen once so naive KC activity is sparse and one punished
# colour presentation writes a measurable short-term component.
G_PN = 10.0
W_APL = 4.0
W_ADAPT = 0.35
G_MBON = 1.0
G_APL_IN = 8.0
KAPPA_APL = 0.10

K_S = 2.40
K_T = 2.20
K_A = 0.120
K_L = 0.80
K_P = 1.0
K_F = 0.020  # ongoing DA forgetting of S, Berry et al. 2012 direction
K_E = 0.004  # coincidence weakens ARM; resting z is subtracted in the step
Z_REST = 0.85  # free-run coincidence average, measured once and frozen
THETA_E = 0.15
THETA_T = 0.18
THETA_X = 0.08
K_X = 0.12
K_R = 0.40
N_HILL = 2.0
THETA_Z = 0.25
THETA_CHI = 0.02
P_CHI = 2.0
ALPHA_R = 0.0  # main prototype
CHI_FIXED = 1.0  # main prototype
O_ARM = 1.0  # octopamine/serotonin proxy held constant in the first prototype
DELTA_S = 0.70
DELTA_A = 0.75
DELTA_L = 0.85
BETA_PPL1 = 1.0
BETA_PAM = 2.2  # reward drives supply more strongly; single-trial LTM
PAM_SUSTAIN_MIN = 90.0
PAM_PULSE = 2.4
SHOCK_DRIVE = 1.5
B_PHI = 0.80
ALPHA_PHI = 1.20
# Oscillation remaining when suppression is high. Massed flies in
# Plaçais et al. 2012 were often non-oscillatory, not fully silent.
OSC_FLOOR = 0.15
# Supply gain. Set once so five spaced cycles drive CREB across threshold
# while one cycle stays near it. Not retuned per protocol.
K_W = 3.0

# Subsample used by the prototype. Full 4064 is available as n_kc=None.
N_KC_PROTOTYPE = 512
SHUFFLE_SEED = 7

HUES = None  # colour proxy uses PN-specific preferred hues, see sensory.py
CS_BLUE_HUE = 240.0
CS_RED_HUE = 0.0
