# frontiers — supplementary material

Code, parameter inputs and result tables for the manuscript

> **A Bayesian conditional-probability simulation framework for pre-hospital
> stroke triage under tenecteplase-era reperfusion parameters**
> Tuğba Çalışır, Department of Neurology, Hatay Mustafa Kemal University,
> Hatay, Türkiye. ORCID 0000-0001-8337-6991.

This is everything you need to re-run the simulation behind the paper. No
patient data, no proprietary inputs — just published trial-level numbers
and the code that pools and simulates from them.

## What is in here

```
code/      python sources (priors, outcome model, sensitivity, dominance, runner)
tables/    JSON + .npy files; one-to-one with the tables and grids in the paper
figures/   the PNGs that appear in the manuscript
```

The mapping from artefacts back to the paper is the obvious one:
`pooled_priors.json` matches Table 1 / Figure 1, `decision_table.json`
matches Table 2, `sobol.json` matches Table 3, `external_validity.json`
matches Table 4 / Figure 6, `sd_sweep.json` matches Table 5, and
`screening.json` matches Table 6. The two `boundary_*.npy` files are the
81 × 91 argmax grids plotted in Figure 3 (codes: 0 = drip-and-ship,
1 = mothership, 2 = mobile stroke unit).

## Reproducing the run

You will need Python ≥ 3.10 and the usual scientific stack:

```
pip install numpy scipy matplotlib SALib
```

Then, from the repo root:

```
python code/run_all.py
```

It takes a few minutes on a laptop. Everything is seeded from a single
integer (`s0 = 20260513`) so the output is bit-wise reproducible —
re-running should overwrite the contents of `tables/` and `figures/`
with byte-identical files.

## Where the numbers come from

All effect-size and time anchors are pinned to published trials. The
docstring at the top of `code/priors.py` lists them with attribution, but
the short version is: HERMES and Saver for the EVT branch and its time
decomposition, DAWN and DEFUSE-3 for the extended window, AcT and
Bacha 2025 for the alteplase-versus-tenecteplase comparison, BEST-MSU
and B_PROUD for the mobile stroke unit, and DerSimonian–Laird with the
Higgins–Thompson–Spiegelhalter re-evaluation for the pooling.

## License and citation

Code is released under the MIT licence (see `LICENSE`). If you use any
part of it, please cite the manuscript above.

## Issues and corrections

Spot a bug or a parameter you would calibrate differently? Open an issue
on this repository — happy to discuss.
