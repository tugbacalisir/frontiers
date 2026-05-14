"""Strategy-specific outcome model and decision-boundary mapping.

Outcome decomposition (eq. (1) of methodology):
    p_a(T_g, T_h) = pi_LVO * g_a(T_g) + (1 - pi_LVO) * h_a(T_h)

where T_g is the onset-to-EVT-puncture time evaluated against the
endovascular outcome curve and T_h is the onset-to-IV-bolus time
evaluated against the IVT outcome curve. The two times differ by
strategy: drip-and-ship and the mobile stroke unit deliver IV bolus
substantially earlier than they reach the angiosuite, while in the
mothership branch the two times are close.

Workflow anchors:
- PSC and CSC door-to-needle times: AHA Get-With-The-Guidelines targets
  (ALT 30-45 min, TNK shortened by ~10-15 min per Muir 2025 / Menon 2022).
- CSC door-to-puncture time: HERMES range, 45-60 min.
- DS door-in-door-out (DIDO) at the PSC: ~80 min per Zhao 2018.
- MSU on-scene IV bolus: 20 min ALT / 15 TNK per BEST-MSU (Grotta 2021).
"""

from __future__ import annotations

import numpy as np

from priors import default_decay_coefficients


def expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def logistic_decay(coefs: np.ndarray, T_min: np.ndarray) -> np.ndarray:
    """Evaluate expit(a0 + a1 log T + a2 log^2 T) at T_min minutes."""
    T = np.maximum(T_min, 1.0)
    logT = np.log(T)
    return expit(coefs[0] + coefs[1] * logT + coefs[2] * logT ** 2)


# ---------------------------------------------------------------------------
# Workflow-time priors per strategy and IVT pharmacology (minutes).
# ---------------------------------------------------------------------------

T_CALL_MEAN = 30.0       # symptom-to-call (typical urban)
T_RESP_MEAN = 8.0        # EMS response time

# Door-to-needle times for IV bolus, by hospital and pharmacology.
DTN_PSC = dict(ALT=30.0, TNK=25.0)
DTN_CSC = dict(ALT=45.0, TNK=30.0)

# CSC door-to-puncture (EVT) time, applied to all LVO patients arriving at CSC.
DTP_CSC = dict(ALT=60.0, TNK=45.0)

# Drip-and-ship secondary-transfer overhead at the PSC (door-in-door-out).
T_DIDO = 80.0

# Mobile-stroke-unit on-scene IV bolus time.
T_MSU_BOLUS = dict(ALT=20.0, TNK=15.0)


def workflow_times(
    strategy: str,
    pharma: str,
    transit_PSC_min: float,
    transit_CSC_min: float,
) -> tuple[float, float]:
    """Return (T_to_IVT, T_to_EVT) in minutes for a strategy/pharmacology.

    T_to_IVT is used in the non-LVO outcome curve h_a; T_to_EVT is used
    in the LVO outcome curve g_a (since LVO patients ultimately require
    endovascular reperfusion at the comprehensive stroke centre).

    Drip-and-ship: bolus given at the primary stroke centre, then
    door-in-door-out, secondary transport to CSC, and CSC door-to-
    puncture. Mothership: direct transport to CSC, bolus and puncture
    delivered there. Mobile stroke unit: on-scene bolus, then transport
    to CSC for puncture.
    """
    base = T_CALL_MEAN + T_RESP_MEAN
    if strategy == "DS":
        T_ivt = base + transit_PSC_min + DTN_PSC[pharma]
        T_evt = (
            base + transit_PSC_min + DTN_PSC[pharma]
            + T_DIDO + transit_CSC_min + DTP_CSC[pharma]
        )
    elif strategy == "MS":
        T_ivt = base + transit_CSC_min + DTN_CSC[pharma]
        T_evt = base + transit_CSC_min + DTP_CSC[pharma]
    elif strategy == "MSU":
        T_ivt = base + T_MSU_BOLUS[pharma]
        T_evt = T_ivt + transit_CSC_min + DTP_CSC[pharma]
    else:
        raise ValueError(strategy)
    return T_ivt, T_evt


def total_OTR(
    strategy: str,
    pharma: str,
    transit_PSC_min: float,
    transit_CSC_min: float,
) -> float:
    """Backwards-compatible total onset-to-reperfusion (puncture for LVO)."""
    _, T_evt = workflow_times(strategy, pharma, transit_PSC_min, transit_CSC_min)
    return T_evt


def good_outcome_prob(
    strategy: str,
    pharma: str,
    pi_LVO: float,
    transit_PSC_min: float,
    transit_CSC_min: float,
    coefs: dict[str, np.ndarray],
) -> float:
    """P(mRS 0-2 at 90d) under a strategy/pharmacology pair.

    LVO branch uses g_EVT evaluated at the strategy-specific time to
    EVT puncture; non-LVO branch uses the pharmacology-specific h
    curve evaluated at the strategy-specific time to IV bolus.
    """
    T_ivt, T_evt = workflow_times(strategy, pharma, transit_PSC_min, transit_CSC_min)
    g_curve = coefs["g_EVT"]
    h_curve = coefs["h_TNK"] if pharma == "TNK" else coefs["h_ALT"]
    g = float(logistic_decay(g_curve, np.array([T_evt])))
    h = float(logistic_decay(h_curve, np.array([T_ivt])))
    return pi_LVO * g + (1 - pi_LVO) * h


def decision_boundary_grid(
    pharma: str,
    pi_LVO_grid: np.ndarray,
    delta_transit_grid: np.ndarray,
    transit_PSC_baseline: float = 15.0,
) -> np.ndarray:
    """Map argmax strategy over (pi_LVO, delta_transit) grid.

    delta_transit = transit_CSC - transit_PSC (minutes); positive means
    CSC is farther. Returns int array with codes {0: DS, 1: MS, 2: MSU}.
    """
    coefs = default_decay_coefficients()
    H, W = len(pi_LVO_grid), len(delta_transit_grid)
    out = np.zeros((H, W), dtype=int)
    for i, pi in enumerate(pi_LVO_grid):
        for j, dT in enumerate(delta_transit_grid):
            transit_CSC = transit_PSC_baseline + dT
            scores = [
                good_outcome_prob("DS",  pharma, pi, transit_PSC_baseline, transit_CSC, coefs),
                good_outcome_prob("MS",  pharma, pi, transit_PSC_baseline, transit_CSC, coefs),
                good_outcome_prob("MSU", pharma, pi, transit_PSC_baseline, transit_CSC, coefs),
            ]
            out[i, j] = int(np.argmax(scores))
    return out


def expected_outcome_grid(
    strategy: str,
    pharma: str,
    pi_LVO_grid: np.ndarray,
    delta_transit_grid: np.ndarray,
    transit_PSC_baseline: float = 15.0,
) -> np.ndarray:
    coefs = default_decay_coefficients()
    H, W = len(pi_LVO_grid), len(delta_transit_grid)
    out = np.zeros((H, W))
    for i, pi in enumerate(pi_LVO_grid):
        for j, dT in enumerate(delta_transit_grid):
            transit_CSC = transit_PSC_baseline + dT
            out[i, j] = good_outcome_prob(
                strategy, pharma, pi, transit_PSC_baseline, transit_CSC, coefs
            )
    return out
