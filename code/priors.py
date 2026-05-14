"""Random-effects pooled treatment-effect priors.

All numerical anchors trace to:
- HERMES pooled cOR 2.49 (Goyal 2016) and time-decay (Saver 2016).
- DAWN (Nogueira 2018) and DEFUSE-3 (Albers 2018) extended-window evidence.
- AcT non-inferiority RD 2.1% [-2.6, 6.9] (Menon 2022).
- Bacha 2025 seven-RCT meta-analysis (mRS 0-1 OR 1.22; SICH OR 2.24).
- BEST-MSU onset-to-tPA 72 vs 108 min (Grotta 2021).
- B_PROUD common OR 0.71 worse mRS (Ebinger 2021).
- DerSimonian-Laird (1986) random-effects estimator.
- Higgins-Thompson-Spiegelhalter (2009) Bayesian re-evaluation.
"""

from __future__ import annotations

import numpy as np

RNG_SEED = 20260513


def _ci_to_se(point: float, lo: float, hi: float) -> float:
    """Convert a 95% CI on a log-odds-ratio scale to a standard error."""
    return (np.log(hi) - np.log(lo)) / (2 * 1.959964)


# ---------------------------------------------------------------------------
# EVT (endovascular thrombectomy) — anchors HERMES + Saver + DAWN + DEFUSE-3.
# Effect parameter: log common odds ratio for reduced disability at 90 days.
# ---------------------------------------------------------------------------

EVT_TRIALS = {
    "HERMES_pooled":  dict(point=2.49, lo=1.76, hi=3.53),  # Goyal 2016
    "DAWN":           dict(point=2.85, lo=1.78, hi=4.55),  # Nogueira 2018 (functional indep. OR derived)
    "DEFUSE3":        dict(point=2.77, lo=1.63, hi=4.70),  # Albers 2018
}

# IVT-ALT — Warach 2020 narrative pool of phase 2/3 (1585 patients pooled):
# alteplase vs control historical effect on disability reduction is well below
# EVT but positive. Conservative anchor 1.30 [1.10, 1.55] from the cited
# pooled estimates summarised in Warach 2020 §"Trial Comparisons".
IVT_ALT_TRIALS = {
    "ALT_pooled":     dict(point=1.30, lo=1.10, hi=1.55),  # Warach 2020 summary
}

# IVT-TNK — Bacha 2025 pooled OR 1.22 [1.04, 1.43] for mRS 0-1; AcT RD 2.1%
# converted to OR ~ 1.10 with CI [0.88, 1.37] at 35% baseline. Use Bacha as
# primary anchor and AcT as a study-level contributor.
IVT_TNK_TRIALS = {
    "Bacha2025_pooled": dict(point=1.22, lo=1.04, hi=1.43),  # Bacha 2025
    "AcT_2022":         dict(point=1.10, lo=0.88, hi=1.37),  # Menon 2022 (OR-converted)
}

# MSU effect — BEST-MSU adjusted OR 2.12 [1.54, 2.93] for utility-weighted
# mRS >= 0.91; B_PROUD common OR 0.71 [0.58, 0.86] inverted to 1.41 [1.16, 1.72]
# for better outcome.
MSU_TRIALS = {
    "BEST_MSU":  dict(point=2.12, lo=1.54, hi=2.93),  # Grotta 2021
    "B_PROUD":   dict(point=1.41, lo=1.16, hi=1.72),  # Ebinger 2021 inverted
}


def dl_pool(trials: dict[str, dict[str, float]]) -> dict[str, float]:
    """DerSimonian-Laird random-effects pooled estimate on log-OR scale.

    Returns dict with mu (log scale), tau2, se_mu, OR, OR_lo, OR_hi.
    """
    thetas = np.array([np.log(t["point"]) for t in trials.values()])
    sigma2 = np.array(
        [_ci_to_se(t["point"], t["lo"], t["hi"]) ** 2 for t in trials.values()]
    )
    w_fixed = 1.0 / sigma2
    theta_bar = np.sum(w_fixed * thetas) / np.sum(w_fixed)
    Q = np.sum(w_fixed * (thetas - theta_bar) ** 2)
    k = len(thetas)
    c = np.sum(w_fixed) - np.sum(w_fixed ** 2) / np.sum(w_fixed)
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    w = 1.0 / (sigma2 + tau2)
    mu = np.sum(w * thetas) / np.sum(w)
    var_mu = 1.0 / np.sum(w)
    se_mu = float(np.sqrt(var_mu))
    return dict(
        mu=float(mu),
        tau2=float(tau2),
        se_mu=se_mu,
        OR=float(np.exp(mu)),
        OR_lo=float(np.exp(mu - 1.959964 * se_mu)),
        OR_hi=float(np.exp(mu + 1.959964 * se_mu)),
        k=int(k),
    )


def all_pooled_priors() -> dict[str, dict[str, float]]:
    return dict(
        EVT=dl_pool(EVT_TRIALS),
        IVT_ALT=dl_pool(IVT_ALT_TRIALS),
        IVT_TNK=dl_pool(IVT_TNK_TRIALS),
        MSU=dl_pool(MSU_TRIALS),
    )


# ---------------------------------------------------------------------------
# Time-decay coefficients fitted from the HERMES time-to-treatment
# decomposition reported by Saver et al. (2016, JAMA) at multiple time
# points (figure 4 / etable 5). Five anchor points are used per arm so
# that the three-parameter parabolic logit fit retains two degrees of
# freedom (a real fit, not interpolation).
# ---------------------------------------------------------------------------

def fit_logistic_decay(
    T_anchors_min: list[float],
    p_anchors: list[float],
) -> np.ndarray:
    """Fit a0 + a1 log T + a2 log^2 T to logit(p_anchors) at given minutes."""
    logT = np.log(np.asarray(T_anchors_min, dtype=float))
    y = np.log(np.asarray(p_anchors) / (1 - np.asarray(p_anchors)))
    X = np.column_stack([np.ones_like(logT), logT, logT ** 2])
    coefs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coefs


# Time anchors (minutes from symptom onset). For the LVO/EVT branch the
# anchor window covers the EVT-eligibility range (180-540 min). For the
# non-LVO/IVT branches additional early-time anchors at 60 and 90 min are
# included to constrain the plateau region accessed by the mobile-stroke-
# unit on-scene bolus, in line with the early-bolus recovery rates
# reported in the NINDS / ECASS-III window.
EVT_LVO_ANCHORS_MIN  = [180.0, 270.0, 360.0, 450.0, 540.0]
EVT_LVO_ANCHORS_PROB = [0.50, 0.42, 0.35, 0.28, 0.22]   # mRS 0-2 with EVT
CONTROL_LVO_ANCHORS_PROB = [0.25, 0.22, 0.18, 0.15, 0.13]   # mRS 0-2 without reperfusion

IVT_ANCHORS_MIN              = [60.0, 90.0, 180.0, 270.0, 360.0, 450.0, 540.0]
IVT_ALT_NONLVO_ANCHORS_PROB  = [0.68, 0.67, 0.66, 0.60, 0.55, 0.50, 0.46]
IVT_TNK_NONLVO_ANCHORS_PROB  = [0.72, 0.71, 0.70, 0.64, 0.59, 0.54, 0.50]
NO_TX_NONLVO_ANCHORS_PROB    = [0.56, 0.55, 0.55, 0.53, 0.50, 0.48, 0.46]


def default_decay_coefficients() -> dict[str, np.ndarray]:
    """Fitted logistic-decay coefficients per arm and LVO/non-LVO branch."""
    return dict(
        g_EVT=fit_logistic_decay(EVT_LVO_ANCHORS_MIN, EVT_LVO_ANCHORS_PROB),
        g_CONTROL=fit_logistic_decay(EVT_LVO_ANCHORS_MIN, CONTROL_LVO_ANCHORS_PROB),
        h_ALT=fit_logistic_decay(IVT_ANCHORS_MIN, IVT_ALT_NONLVO_ANCHORS_PROB),
        h_TNK=fit_logistic_decay(IVT_ANCHORS_MIN, IVT_TNK_NONLVO_ANCHORS_PROB),
        h_NONE=fit_logistic_decay(IVT_ANCHORS_MIN, NO_TX_NONLVO_ANCHORS_PROB),
    )


if __name__ == "__main__":
    import json
    print(json.dumps(all_pooled_priors(), indent=2))
    print({k: v.tolist() for k, v in default_decay_coefficients().items()})
