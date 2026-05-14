"""Sobol global sensitivity analysis (Saltelli design) for the
prehospital stroke triage decision framework.

Reference implementations:
- Saltelli (2006): variance-based sensitivity, recommendation against OAT.
- Gatelli, Kucherenko, Ratto, Tarantola (2009): A/B/AB_i benchmark, cost N(k+2).
- Saltelli et al. (2019): convergence diagnostics + bootstrap SEs.
"""

from __future__ import annotations

import numpy as np

from SALib.sample import saltelli
from SALib.analyze import sobol

from outcome_model import good_outcome_prob, default_decay_coefficients


PROBLEM = {
    "num_vars": 7,
    "names": [
        "pi_LVO",         # prehospital LVO posterior
        "transit_PSC",    # minutes
        "delta_transit",  # minutes (CSC - PSC)
        "T_call",         # symptom-to-call (minutes)
        "T_resp",         # EMS response (minutes)
        "DTN_PSC_mult",   # PSC door-to-needle multiplier
        "DTP_CSC_mult",   # CSC door-to-puncture multiplier
    ],
    "bounds": [
        [0.10, 0.80],
        [5.0, 30.0],
        [0.0, 90.0],
        [10.0, 90.0],
        [4.0, 15.0],
        [0.7, 1.3],
        [0.7, 1.3],
    ],
}


def model_eval(X: np.ndarray, pharma: str, strategy: str) -> np.ndarray:
    """Evaluate p_a(mRS 0-2) at each row of X under the IVT/EVT-split model."""
    from outcome_model import (
        logistic_decay, DTN_PSC, DTN_CSC, DTP_CSC, T_DIDO, T_MSU_BOLUS,
    )
    coefs = default_decay_coefficients()
    out = np.empty(X.shape[0])
    for n, row in enumerate(X):
        pi, t_psc, dT, T_call, T_resp, sDTN_PSC, sDTP = row
        t_csc = t_psc + dT
        base = T_call + T_resp
        if strategy == "DS":
            T_ivt = base + t_psc + DTN_PSC[pharma] * sDTN_PSC
            T_evt = T_ivt + T_DIDO + t_csc + DTP_CSC[pharma] * sDTP
        elif strategy == "MS":
            T_ivt = base + t_csc + DTN_CSC[pharma]
            T_evt = base + t_csc + DTP_CSC[pharma] * sDTP
        else:  # MSU
            T_ivt = base + T_MSU_BOLUS[pharma]
            T_evt = T_ivt + t_csc + DTP_CSC[pharma] * sDTP
        g = float(logistic_decay(coefs["g_EVT"], np.array([T_evt])))
        h_curve = coefs["h_TNK"] if pharma == "TNK" else coefs["h_ALT"]
        h = float(logistic_decay(h_curve, np.array([T_ivt])))
        out[n] = pi * g + (1 - pi) * h
    return out


def run_sobol(
    pharma: str = "TNK",
    strategy: str = "MS",
    N: int = 1024,
    seed: int = 20260513,
) -> dict:
    np.random.seed(seed)
    X = saltelli.sample(PROBLEM, N, calc_second_order=False)
    Y = model_eval(X, pharma, strategy)
    Si = sobol.analyze(PROBLEM, Y, calc_second_order=False, print_to_console=False)
    return dict(
        names=PROBLEM["names"],
        S1=Si["S1"].tolist(),
        S1_conf=Si["S1_conf"].tolist(),
        ST=Si["ST"].tolist(),
        ST_conf=Si["ST_conf"].tolist(),
        N=N,
        n_evals=int(X.shape[0]),
        Y_var=float(np.var(Y)),
        Y_mean=float(np.mean(Y)),
    )


def convergence_table(pharma: str, strategy: str) -> dict[int, dict]:
    return {N: run_sobol(pharma, strategy, N=N) for N in (256, 1024, 4096)}
