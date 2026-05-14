"""End-to-end orchestration: priors -> decision boundaries -> Sobol GSA
-> stochastic dominance -> figures + summary tables.

All outputs land under output/.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "image.cmap": "cividis",
})
PALETTE = {"DS": "#3b82f6", "MS": "#ef4444", "MSU": "#10b981"}
STRAT_CMAP = matplotlib.colors.ListedColormap([PALETTE["DS"], PALETTE["MS"], PALETTE["MSU"]])

from priors import (
    all_pooled_priors,
    default_decay_coefficients,
    EVT_LVO_ANCHORS_MIN,
    EVT_LVO_ANCHORS_PROB,
    fit_logistic_decay,
)
from outcome_model import (
    decision_boundary_grid,
    expected_outcome_grid,
    good_outcome_prob,
)
from sensitivity import run_sobol, PROBLEM
from dominance import fsd_test, ssd_test


HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "output"))
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

RNG = np.random.default_rng(20260513)


# ---------------------------------------------------------------------------
# 1. Pooled priors
# ---------------------------------------------------------------------------

priors = all_pooled_priors()
with open(os.path.join(TAB, "pooled_priors.json"), "w") as f:
    json.dump(priors, f, indent=2)


# ---------------------------------------------------------------------------
# 2. Deterministic decision boundaries (alteplase vs tenecteplase)
# ---------------------------------------------------------------------------

pi_grid = np.linspace(0.05, 0.85, 81)
dT_grid = np.linspace(0.0, 90.0, 91)

bnd_ALT = decision_boundary_grid("ALT", pi_grid, dT_grid)
bnd_TNK = decision_boundary_grid("TNK", pi_grid, dT_grid)

np.save(os.path.join(TAB, "boundary_ALT.npy"), bnd_ALT)
np.save(os.path.join(TAB, "boundary_TNK.npy"), bnd_TNK)


def plot_boundary(bnd: np.ndarray, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    im = ax.imshow(
        bnd, origin="lower", aspect="auto", cmap=STRAT_CMAP, vmin=-0.5, vmax=2.5,
        extent=[dT_grid[0], dT_grid[-1], pi_grid[0], pi_grid[-1]],
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2], pad=0.02)
    cbar.ax.set_yticklabels(["DS", "MS", "MSU"])
    cbar.outline.set_visible(False)
    ax.set_xlabel(r"Transit-time differential $\Delta T_{\mathrm{transit}}$ (CSC$-$PSC, min)")
    ax.set_ylabel(r"Posterior LVO probability $\pi_{\mathrm{LVO}}$")
    ax.set_title(title, loc="left")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


plot_boundary(bnd_ALT, "Optimal strategy (alteplase paradigm)", "boundary_ALT.png")
plot_boundary(bnd_TNK, "Optimal strategy (tenecteplase paradigm)", "boundary_TNK.png")


# Difference map: where TNK shifts the boundary relative to ALT
diff = (bnd_TNK != bnd_ALT).astype(int)
fig, ax = plt.subplots(figsize=(5.4, 4.0))
im = ax.imshow(
    diff, origin="lower", aspect="auto",
    cmap=matplotlib.colors.ListedColormap(["#f1f5f9", "#1e293b"]),
    extent=[dT_grid[0], dT_grid[-1], pi_grid[0], pi_grid[-1]],
    interpolation="nearest", vmin=-0.5, vmax=1.5,
)
ax.set_xlabel(r"$\Delta T_{\mathrm{transit}}$ (min)")
ax.set_ylabel(r"$\pi_{\mathrm{LVO}}$")
ax.set_title("Cells where the tenecteplase paradigm shifts the optimal strategy", loc="left")
cbar = fig.colorbar(im, ax=ax, ticks=[0, 1], pad=0.02)
cbar.ax.set_yticklabels(["unchanged", "shifted"])
cbar.outline.set_visible(False)
ax.grid(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "boundary_shift.png"))
plt.close(fig)

shift_fraction = float(diff.mean())
with open(os.path.join(TAB, "boundary_shift.json"), "w") as f:
    json.dump({"shift_fraction": shift_fraction}, f, indent=2)


# ---------------------------------------------------------------------------
# 3. Posterior credible interval on the optimal strategy
#    (Monte Carlo over the EVT and IVT effect anchors)
# ---------------------------------------------------------------------------

def sample_anchor_curves(n_draws: int, sd_evt: float = 0.06,
                          sd_ivt: float = 0.04) -> list[dict[str, np.ndarray]]:
    """Resample logistic-decay coefficients by perturbing anchor probabilities.

    sd_evt and sd_ivt are the per-anchor perturbation standard deviations
    (probability scale) for the EVT and IVT branches respectively.
    """
    rng = np.random.default_rng(20260513)
    K_evt = len(EVT_LVO_ANCHORS_MIN)
    out: list[dict[str, np.ndarray]] = []
    from priors import (
        IVT_ANCHORS_MIN,
        IVT_ALT_NONLVO_ANCHORS_PROB, IVT_TNK_NONLVO_ANCHORS_PROB,
    )
    K_ivt = len(IVT_ANCHORS_MIN)
    for _ in range(n_draws):
        p_evt = np.clip(np.array(EVT_LVO_ANCHORS_PROB) + rng.normal(0, sd_evt, K_evt), 0.05, 0.95)
        coefs = default_decay_coefficients()
        coefs["g_EVT"] = fit_logistic_decay(EVT_LVO_ANCHORS_MIN, p_evt.tolist())
        p_alt = np.clip(np.array(IVT_ALT_NONLVO_ANCHORS_PROB) + rng.normal(0, sd_ivt, K_ivt), 0.05, 0.95)
        p_tnk = np.clip(np.array(IVT_TNK_NONLVO_ANCHORS_PROB) + rng.normal(0, sd_ivt, K_ivt), 0.05, 0.95)
        coefs["h_ALT"] = fit_logistic_decay(IVT_ANCHORS_MIN, p_alt.tolist())
        coefs["h_TNK"] = fit_logistic_decay(IVT_ANCHORS_MIN, p_tnk.tolist())
        out.append(coefs)
    return out


def boundary_posterior(pharma: str, n_draws: int = 200,
                        sd_evt: float = 0.06, sd_ivt: float = 0.04) -> np.ndarray:
    """Returns array (n_draws, H, W) of argmax strategies under resampled coefs."""
    H, W = len(pi_grid), len(dT_grid)
    samples = np.zeros((n_draws, H, W), dtype=np.int8)
    transit_PSC = 15.0
    coef_draws = sample_anchor_curves(n_draws, sd_evt=sd_evt, sd_ivt=sd_ivt)
    for d, coefs in enumerate(coef_draws):
        for i, pi in enumerate(pi_grid):
            for j, dT in enumerate(dT_grid):
                transit_CSC = transit_PSC + dT
                p = np.array([
                    good_outcome_prob("DS",  pharma, pi, transit_PSC, transit_CSC, coefs),
                    good_outcome_prob("MS",  pharma, pi, transit_PSC, transit_CSC, coefs),
                    good_outcome_prob("MSU", pharma, pi, transit_PSC, transit_CSC, coefs),
                ])
                samples[d, i, j] = int(np.argmax(p))
    return samples


post_ALT = boundary_posterior("ALT", n_draws=150)
post_TNK = boundary_posterior("TNK", n_draws=150)

# Modal strategy + agreement fraction
modal_ALT = np.apply_along_axis(lambda v: np.bincount(v, minlength=3).argmax(), 0, post_ALT)
modal_TNK = np.apply_along_axis(lambda v: np.bincount(v, minlength=3).argmax(), 0, post_TNK)
agree_ALT = (post_ALT == modal_ALT).mean(axis=0)
agree_TNK = (post_TNK == modal_TNK).mean(axis=0)


def plot_posterior_agreement(agree: np.ndarray, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    im = ax.imshow(
        agree, origin="lower", aspect="auto", cmap="cividis", vmin=0.5, vmax=1.0,
        extent=[dT_grid[0], dT_grid[-1], pi_grid[0], pi_grid[-1]],
        interpolation="bilinear",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Posterior probability of modal strategy")
    cbar.outline.set_visible(False)
    ax.set_xlabel(r"$\Delta T_{\mathrm{transit}}$ (min)")
    ax.set_ylabel(r"$\pi_{\mathrm{LVO}}$")
    ax.set_title(title, loc="left")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


plot_posterior_agreement(agree_ALT, "Posterior agreement (alteplase)", "agreement_ALT.png")
plot_posterior_agreement(agree_TNK, "Posterior agreement (tenecteplase)", "agreement_TNK.png")

decisive_frac_ALT = float((agree_ALT >= 0.95).mean())
decisive_frac_TNK = float((agree_TNK >= 0.95).mean())


# ---------------------------------------------------------------------------
# 4. Sobol global sensitivity analysis
# ---------------------------------------------------------------------------

sobol_TNK_MS  = run_sobol(pharma="TNK", strategy="MS",  N=2048)
sobol_TNK_DS  = run_sobol(pharma="TNK", strategy="DS",  N=2048)
sobol_TNK_MSU = run_sobol(pharma="TNK", strategy="MSU", N=2048)

# Convergence: re-run at multiple N for one strategy
convergence = {N: run_sobol("TNK", "MS", N=N) for N in (256, 1024, 4096)}

with open(os.path.join(TAB, "sobol.json"), "w") as f:
    json.dump(
        dict(MS=sobol_TNK_MS, DS=sobol_TNK_DS, MSU=sobol_TNK_MSU,
             convergence=convergence),
        f, indent=2,
    )


def plot_sobol(res: dict, title: str, fname: str) -> None:
    names = res["names"]
    S1 = np.array(res["S1"]); ST = np.array(res["ST"])
    S1c = np.array(res["S1_conf"]); STc = np.array(res["ST_conf"])
    order = np.argsort(ST)[::-1]
    names = [names[i] for i in order]
    S1, ST, S1c, STc = S1[order], ST[order], S1c[order], STc[order]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(y - 0.2, S1, 0.38, xerr=S1c, label=r"$S_i$ (first order)",
            color="#0ea5e9", edgecolor="white", linewidth=0.6,
            error_kw=dict(ecolor="#334155", lw=0.8, capsize=2))
    ax.barh(y + 0.2, ST, 0.38, xerr=STc, label=r"$S_i^{T}$ (total order)",
            color="#f59e0b", edgecolor="white", linewidth=0.6,
            error_kw=dict(ecolor="#334155", lw=0.8, capsize=2))
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Sobol index")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right")
    ax.set_xlim(0, max(ST.max() + STc.max(), 0.05) * 1.15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


plot_sobol(sobol_TNK_MS,  "Sobol indices (MS, tenecteplase)",  "sobol_MS.png")
plot_sobol(sobol_TNK_DS,  "Sobol indices (DS, tenecteplase)",  "sobol_DS.png")
plot_sobol(sobol_TNK_MSU, "Sobol indices (MSU, tenecteplase)", "sobol_MSU.png")


# ---------------------------------------------------------------------------
# 5. Stochastic-dominance tests
# ---------------------------------------------------------------------------

def sample_outcomes(strategy: str, pharma: str, pi_LVO: float, dT: float,
                    n: int = 5000) -> np.ndarray:
    """Posterior outcome samples at a fixed (pi_LVO, dT) point."""
    coef_draws = sample_anchor_curves(n)
    transit_PSC = 15.0
    transit_CSC = transit_PSC + dT
    out = np.empty(n)
    for k, coefs in enumerate(coef_draws):
        out[k] = good_outcome_prob(strategy, pharma, pi_LVO,
                                   transit_PSC, transit_CSC, coefs)
    return out


# H3-relevant region: high LVO, small transit differential
samples_MS_high  = sample_outcomes("MS",  "TNK", pi_LVO=0.65, dT=10.0, n=2000)
samples_DS_high  = sample_outcomes("DS",  "TNK", pi_LVO=0.65, dT=10.0, n=2000)
fsd_high = fsd_test(samples_MS_high, samples_DS_high)
ssd_high = ssd_test(samples_MS_high, samples_DS_high)

# Counter-region: low LVO, large transit differential
samples_MS_low  = sample_outcomes("MS",  "TNK", pi_LVO=0.20, dT=70.0, n=2000)
samples_DS_low  = sample_outcomes("DS",  "TNK", pi_LVO=0.20, dT=70.0, n=2000)
fsd_low = fsd_test(samples_MS_low, samples_DS_low)
ssd_low = ssd_test(samples_MS_low, samples_DS_low)

# MSU vs MS in the LVO-positive subgroup, alteplase vs tenecteplase
samples_MSU_lvo_ALT = sample_outcomes("MSU", "ALT", pi_LVO=0.70, dT=20.0, n=2000)
samples_MS_lvo_ALT  = sample_outcomes("MS",  "ALT", pi_LVO=0.70, dT=20.0, n=2000)
samples_MSU_lvo_TNK = sample_outcomes("MSU", "TNK", pi_LVO=0.70, dT=20.0, n=2000)
samples_MS_lvo_TNK  = sample_outcomes("MS",  "TNK", pi_LVO=0.70, dT=20.0, n=2000)

marg_MSU_ALT = float(np.mean(samples_MSU_lvo_ALT - samples_MS_lvo_ALT))
marg_MSU_TNK = float(np.mean(samples_MSU_lvo_TNK - samples_MS_lvo_TNK))


with open(os.path.join(TAB, "dominance.json"), "w") as f:
    json.dump(dict(
        high_LVO_small_dT=dict(fsd=fsd_high, ssd=ssd_high,
                                MS_mean=float(samples_MS_high.mean()),
                                DS_mean=float(samples_DS_high.mean())),
        low_LVO_large_dT=dict(fsd=fsd_low, ssd=ssd_low,
                              MS_mean=float(samples_MS_low.mean()),
                              DS_mean=float(samples_DS_low.mean())),
        MSU_marginal_LVO=dict(ALT=marg_MSU_ALT, TNK=marg_MSU_TNK,
                              MSU_ALT_mean=float(samples_MSU_lvo_ALT.mean()),
                              MSU_TNK_mean=float(samples_MSU_lvo_TNK.mean())),
    ), f, indent=2)


# CDF figure for dominance illustration
fig, ax = plt.subplots(figsize=(6.0, 3.8))
styles = [
    (samples_MS_high, "MS  | high LVO, small $\\Delta T$", PALETTE["MS"], "-"),
    (samples_DS_high, "DS  | high LVO, small $\\Delta T$", PALETTE["DS"], "-"),
    (samples_MS_low,  "MS  | low LVO, large $\\Delta T$",  PALETTE["MS"], "--"),
    (samples_DS_low,  "DS  | low LVO, large $\\Delta T$",  PALETTE["DS"], "--"),
]
for arr, lbl, c, ls in styles:
    a = np.sort(arr)
    ax.step(a, np.arange(1, a.size + 1) / a.size, where="post",
            label=lbl, color=c, linestyle=ls, linewidth=1.6)
ax.set_xlabel("P(mRS 0-2 at 90 d)")
ax.set_ylabel("Posterior CDF")
ax.set_title("Stochastic dominance: MS vs DS in two regimes", loc="left")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "dominance_cdf.png"))
plt.close(fig)


# ---------------------------------------------------------------------------
# 6b. Additional artefacts: forest plot, time-decay curves,
#     expected-outcome heatmaps per strategy, screening table,
#     consolidated decision table.
# ---------------------------------------------------------------------------

# Forest plot of pooled treatment-effect priors
fig, ax = plt.subplots(figsize=(6.4, 3.4))
labels = ["EVT", "IVT-ALT", "IVT-TNK", "MSU"]
keys   = ["EVT", "IVT_ALT", "IVT_TNK", "MSU"]
colors = ["#0ea5e9", "#22c55e", "#a855f7", "#f97316"]
for i, (k, lab, c) in enumerate(zip(keys, labels, colors)):
    p = priors[k]
    ax.errorbar(p["OR"], i, xerr=[[p["OR"] - p["OR_lo"]], [p["OR_hi"] - p["OR"]]],
                fmt="o", color=c, ecolor=c, capsize=4, lw=1.6, ms=8,
                markeredgecolor="white", markeredgewidth=1.0)
    ax.text(p["OR_hi"] + 0.08, i,
            f'{p["OR"]:.2f} ({p["OR_lo"]:.2f}-{p["OR_hi"]:.2f})',
            va="center", fontsize=8.5)
ax.axvline(1.0, color="#475569", lw=0.8, linestyle=":")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel("Pooled odds ratio (95% CI)")
ax.set_title("Random-effects pooled treatment-effect priors", loc="left")
ax.set_xlim(0.8, 4.0)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "forest_priors.png"))
plt.close(fig)


# Time-decay curves
from outcome_model import logistic_decay
coefs0 = default_decay_coefficients()
T_axis = np.linspace(60, 540, 200)
fig, ax = plt.subplots(figsize=(6.0, 3.6))
for key, lbl, c, ls in [
    ("g_EVT",  r"$g_{\mathrm{EVT}}(T)$ (LVO, EVT branch)",            "#1d4ed8", "-"),
    ("h_TNK",  r"$h_{\mathrm{TNK}}(T)$ (non-LVO, tenecteplase)",       "#a855f7", "-"),
    ("h_ALT",  r"$h_{\mathrm{ALT}}(T)$ (non-LVO, alteplase)",          "#22c55e", "--"),
    ("h_NONE", r"$h_{\varnothing}(T)$ (no thrombolytic)",              "#94a3b8", ":"),
]:
    ax.plot(T_axis, logistic_decay(coefs0[key], T_axis), label=lbl,
            color=c, linestyle=ls, linewidth=1.8)
ax.scatter(EVT_LVO_ANCHORS_MIN, EVT_LVO_ANCHORS_PROB,
           color="#1d4ed8", s=28, zorder=5, edgecolor="white",
           label="EVT anchor probabilities (Saver 2016)")
ax.set_xlabel(r"Onset-to-reperfusion $T$ (min)")
ax.set_ylabel("P(mRS 0-2 at 90 d)")
ax.set_title("Calibrated logistic-decay outcome curves", loc="left")
ax.set_xlim(60, 540); ax.set_ylim(0.05, 0.85)
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "decay_curves.png"))
plt.close(fig)


# Expected-outcome heatmaps per strategy (tenecteplase paradigm)
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True, constrained_layout=True)
grids = {a: expected_outcome_grid(a, "TNK", pi_grid, dT_grid) for a in ("DS", "MS", "MSU")}
vmin = min(g.min() for g in grids.values())
vmax = max(g.max() for g in grids.values())
for ax, a in zip(axes, ("DS", "MS", "MSU")):
    im = ax.imshow(grids[a], origin="lower", aspect="auto", cmap="cividis",
                   extent=[dT_grid[0], dT_grid[-1], pi_grid[0], pi_grid[-1]],
                   vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax.set_title(f"{a}", loc="left")
    ax.set_xlabel(r"$\Delta T_{\mathrm{transit}}$ (min)")
    ax.grid(False)
axes[0].set_ylabel(r"$\pi_{\mathrm{LVO}}$")
cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
cbar.set_label("Expected P(mRS 0-2)")
cbar.outline.set_visible(False)
fig.savefig(os.path.join(FIG, "expected_outcome_TNK.png"))
plt.close(fig)


# LVO screening posterior table
def post_pos(pi0, sens, spec):
    return sens * pi0 / (sens * pi0 + (1 - spec) * (1 - pi0))
def post_neg(pi0, sens, spec):
    return (1 - sens) * pi0 / ((1 - sens) * pi0 + spec * (1 - pi0))

screening = {"prevalences": [0.10, 0.21, 0.40], "rows": []}
for nm, sens, spec in [("RACE>=5", 0.85, 0.68), ("ACT-FAST", 0.857, 0.935)]:
    screening["rows"].append({
        "scale": nm,
        "sens": sens, "spec": spec,
        "PPV": [round(post_pos(p, sens, spec), 3) for p in screening["prevalences"]],
        "pi_neg": [round(post_neg(p, sens, spec), 3) for p in screening["prevalences"]],
    })
with open(os.path.join(TAB, "screening.json"), "w") as f:
    json.dump(screening, f, indent=2)


# Consolidated decision table
def partition(bnd):
    n = bnd.size
    return {a: float((bnd == c).sum()) / n for c, a in enumerate(("DS", "MS", "MSU"))}

decision = {
    "alteplase": partition(bnd_ALT),
    "tenecteplase": partition(bnd_TNK),
    "shift_fraction": shift_fraction,
}
# Sub-region breakdown
def subregion_majority(bnd, pi_lo, pi_hi, dT_lo, dT_hi):
    pi_mask = (pi_grid >= pi_lo) & (pi_grid <= pi_hi)
    dT_mask = (dT_grid >= dT_lo) & (dT_grid <= dT_hi)
    sub = bnd[np.ix_(pi_mask, dT_mask)]
    counts = np.bincount(sub.ravel(), minlength=3)
    winner = ("DS", "MS", "MSU")[int(counts.argmax())]
    return winner, {a: int(counts[i]) for i, a in enumerate(("DS", "MS", "MSU"))}

regions = [
    ("low LVO, short transit",  0.05, 0.30, 0.0, 30.0),
    ("low LVO, long transit",   0.05, 0.30, 30.0, 90.0),
    ("mid LVO, short transit",  0.30, 0.55, 0.0, 30.0),
    ("mid LVO, long transit",   0.30, 0.55, 30.0, 90.0),
    ("high LVO, short transit", 0.55, 0.85, 0.0, 30.0),
    ("high LVO, long transit",  0.55, 0.85, 30.0, 90.0),
]
decision["regions"] = []
for nm, plo, phi, dlo, dhi in regions:
    a_alt, _ = subregion_majority(bnd_ALT, plo, phi, dlo, dhi)
    a_tnk, _ = subregion_majority(bnd_TNK, plo, phi, dlo, dhi)
    decision["regions"].append({
        "region": nm, "pi_LVO": [plo, phi], "delta_T": [dlo, dhi],
        "majority_ALT": a_alt, "majority_TNK": a_tnk,
        "shift": a_alt != a_tnk,
    })
with open(os.path.join(TAB, "decision_table.json"), "w") as f:
    json.dump(decision, f, indent=2)


# Face-validity check: AcT non-inferiority margin reproduction
T_anchor = 120.0
p_alt = float(logistic_decay(coefs0["h_ALT"], np.array([T_anchor])))
p_tnk = float(logistic_decay(coefs0["h_TNK"], np.array([T_anchor])))
face = {"T_anchor_min": T_anchor, "p_ALT": p_alt, "p_TNK": p_tnk,
        "RD_TNK_minus_ALT": p_tnk - p_alt,
        "AcT_observed_RD": 0.021,
        "AcT_CI_lower": -0.026, "AcT_CI_upper": 0.069}
with open(os.path.join(TAB, "face_validity.json"), "w") as f:
    json.dump(face, f, indent=2)


# ---------------------------------------------------------------------------
# 6c. External face-validity: HERMES cOR, RACECAT MS-vs-DS null, AcT TNK RD
# ---------------------------------------------------------------------------

def _logistic(curve, T):
    from outcome_model import logistic_decay
    return float(logistic_decay(curve, np.array([T])))


coefs0 = default_decay_coefficients()
# HERMES check: at the median onset-to-puncture (~270 min) the EVT-vs-control
# odds ratio for mRS 0-2 should reproduce the pooled cOR of 2.49 (Goyal 2016).
T_hermes = 270.0
p_evt = _logistic(coefs0["g_EVT"], T_hermes)
p_ctrl = _logistic(coefs0["g_CONTROL"], T_hermes)
or_hermes_model = (p_evt / (1 - p_evt)) / (p_ctrl / (1 - p_ctrl))

# RACECAT check: in nonurban Catalonia the RACE>=5-positive patient at
# baseline LVO prevalence ~0.21 has post-screening pi_LVO ~0.41; transit
# differential ~30 min is typical. Model MS vs DS expected outcome
# difference should be near zero (RACECAT cOR 1.03, null).
pi_racecat = 0.414
dT_racecat = 30.0
transit_PSC_baseline = 15.0
transit_CSC_baseline = transit_PSC_baseline + dT_racecat
p_MS_rc = good_outcome_prob("MS", "ALT", pi_racecat,
                            transit_PSC_baseline, transit_CSC_baseline, coefs0)
p_DS_rc = good_outcome_prob("DS", "ALT", pi_racecat,
                            transit_PSC_baseline, transit_CSC_baseline, coefs0)
or_racecat_model = (p_MS_rc / (1 - p_MS_rc)) / (p_DS_rc / (1 - p_DS_rc))

# AcT check (already present face_validity.json) for completeness
T_act = 120.0
p_alt_act = _logistic(coefs0["h_ALT"], T_act)
p_tnk_act = _logistic(coefs0["h_TNK"], T_act)

ext_validity = dict(
    HERMES=dict(T_min=T_hermes,
                model_OR_EVT_vs_control=float(or_hermes_model),
                published_pooled_cOR=2.49,
                published_cOR_lo=1.76,
                published_cOR_hi=3.53),
    RACECAT=dict(pi_LVO=pi_racecat, dT_min=dT_racecat,
                 model_p_MS=float(p_MS_rc), model_p_DS=float(p_DS_rc),
                 model_OR_MS_vs_DS=float(or_racecat_model),
                 model_RD_MS_minus_DS=float(p_MS_rc - p_DS_rc),
                 published_cOR=1.03,
                 published_cOR_lo=0.82, published_cOR_hi=1.29),
    AcT=dict(T_min=T_act,
             model_p_ALT=float(p_alt_act), model_p_TNK=float(p_tnk_act),
             model_RD=float(p_tnk_act - p_alt_act),
             observed_RD=0.021, observed_lo=-0.026, observed_hi=0.069),
)
with open(os.path.join(TAB, "external_validity.json"), "w") as f:
    json.dump(ext_validity, f, indent=2)


fig, ax = plt.subplots(figsize=(7.0, 3.6))
checks = [
    ("HERMES cOR EVT vs control",
     or_hermes_model, 2.49, 1.76, 3.53, "OR"),
    ("RACECAT cOR MS vs DS",
     or_racecat_model, 1.03, 0.82, 1.29, "OR"),
    ("AcT RD TNK − ALT (×10)",
     10 * (p_tnk_act - p_alt_act), 10 * 0.021, 10 * -0.026, 10 * 0.069, "RD×10"),
]
ys = np.arange(len(checks))[::-1]
labels = [c[0] for c in checks]
model_vals = [c[1] for c in checks]
pub_vals = [c[2] for c in checks]
pub_lo = [c[3] for c in checks]
pub_hi = [c[4] for c in checks]
ax.errorbar(pub_vals, ys, xerr=[np.array(pub_vals) - np.array(pub_lo),
                                 np.array(pub_hi) - np.array(pub_vals)],
            fmt="o", color="#475569", capsize=4, label="Published (mean ± 95% CI)")
ax.scatter(model_vals, ys, marker="D", s=70, color="#ef4444",
           zorder=5, label="Model prediction")
ax.set_yticks(ys)
ax.set_yticklabels(labels)
ax.set_xlabel("Effect estimate")
ax.set_title("External face-validity vs. published anchors", loc="left")
ax.legend(frameon=False, loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "external_validity.png"))
plt.close(fig)


# ---------------------------------------------------------------------------
# 6d. Sensitivity to perturbation standard deviation
# ---------------------------------------------------------------------------

sd_sweep = {}
for sd in (0.03, 0.06, 0.10):
    post = boundary_posterior("TNK", n_draws=80, sd_evt=sd, sd_ivt=max(sd - 0.02, 0.02))
    modal = np.apply_along_axis(lambda v: np.bincount(v, minlength=3).argmax(), 0, post)
    agree = (post == modal).mean(axis=0)
    sd_sweep[f"{sd:.2f}"] = dict(
        sd_evt=sd, sd_ivt=max(sd - 0.02, 0.02),
        decisive_fraction_geq_0p95=float((agree >= 0.95).mean()),
        decisive_fraction_geq_0p80=float((agree >= 0.80).mean()),
        mean_agreement=float(agree.mean()),
    )
with open(os.path.join(TAB, "sd_sweep.json"), "w") as f:
    json.dump(sd_sweep, f, indent=2)


# ---------------------------------------------------------------------------
# 7. Summary printout
# ---------------------------------------------------------------------------

summary = dict(
    pooled_priors=priors,
    boundary_shift_fraction_ALT_vs_TNK=shift_fraction,
    decisive_fraction_posterior_ALT=decisive_frac_ALT,
    decisive_fraction_posterior_TNK=decisive_frac_TNK,
    sobol_top_S1_MS=sorted(zip(PROBLEM["names"], sobol_TNK_MS["S1"]),
                           key=lambda kv: -kv[1])[:3],
    sobol_top_ST_MS=sorted(zip(PROBLEM["names"], sobol_TNK_MS["ST"]),
                           key=lambda kv: -kv[1])[:3],
    dominance_high_LVO_MS_dominates_DS_FSD=fsd_high["fsd_A_dominates_B"],
    dominance_high_LVO_MS_dominates_DS_SSD=ssd_high["ssd_A_dominates_B"],
    MSU_marginal_LVO_ALT=marg_MSU_ALT,
    MSU_marginal_LVO_TNK=marg_MSU_TNK,
)

with open(os.path.join(TAB, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(json.dumps(summary, indent=2, default=str))
