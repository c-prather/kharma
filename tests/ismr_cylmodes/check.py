#!/usr/bin/env python

# Cylindrical linear modes: check L1 error of the evolved state against the
# analytic Alfven mode solution at t_end, as a function of resolution.
# The wake generated at the polar/axis-side boundary should converge away.
#
# All parameters are read from the dump's Parameters section (the <cylmodes>
# block plus the mesh block), so this stays in sync with pars/tests/cylmodes.par
# automatically.  pyharm's Grid does not know the cylindrical coordinate system
# yet, so we load without a grid and build native coordinates from the mesh.

import sys
import numpy as np

from pyharm.fluid_state import FluidState

RES = [int(x) for x in sys.argv[1].split(",")]

VARS = ["RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3"]
MODE_VARS = ["U3", "B3"]  # carry the propagating perturbation
BG_VARS = ["RHO", "UU", "B1", "B2"]  # must hold the equilibrium


def analytic(r, th, t, cm, gam):
    """Background equilibrium + axis-regular (m=1) Alfven mode, native prims."""
    B0, p0, rho0 = cm["b0"], cm["p0"], cm["rho0"]
    k2, amp, phase, prop = cm["k2"], cm["amp"], cm["phase"], cm["prop"]
    p = p0 - B0 * B0 * r * r
    w_m = rho0 + gam * p / (gam - 1.0) + B0 * B0 * r * r
    omega = k2 * B0 / np.sqrt(w_m)
    mode = amp * (r / cm["rmax"]) * np.cos(k2 * th - prop * omega * t + phase)
    return dict(
        RHO=np.full_like(r, rho0),
        UU=p / (gam - 1.0),
        U1=np.zeros_like(r),
        U2=np.zeros_like(r),
        U3=mode,
        B1=np.zeros_like(r),
        B2=np.full_like(r, B0),
        B3=-prop * np.sqrt(w_m) * mode,
    )


L1 = {v: [] for v in VARS}
t_end = None

for res in RES:
    dump = FluidState("ismr_cyl_{}_end.phdf".format(res), add_grid=False)
    params = dump.params
    cm = params["cylmodes"]
    gam = float(params["gamma"])

    # Native mesh coordinates (data arrays are ordered (i, j, k))
    x1min, x1max = float(params["x1min"]), float(params["x1max"])
    x2min, x2max = float(params["x2min"]), float(params["x2max"])
    x1c = (np.arange(res) + 0.5) / res * (x1max - x1min) + x1min
    x2c = (np.arange(res) + 0.5) / res * (x2max - x2min) + x2min
    X1 = x1c.reshape(res, 1, 1) * np.ones((1, res, 1))
    X2 = x2c.reshape(1, res, 1) * np.ones((res, 1, 1))

    # t_end, recomputed exactly as InitializeCylModes does
    cm["rmax"] = x1max
    p_edge = cm["p0"] - cm["b0"] ** 2 * x1max ** 2
    w_m_out = (
        cm["rho0"] + gam * p_edge / (gam - 1.0) + cm["b0"] ** 2 * x1max ** 2
    )
    t = 2.0 * np.pi * cm["periods"] / (cm["k2"] * cm["b0"] / np.sqrt(w_m_out))
    if t_end is None:
        t_end = t
    elif abs(t - t_end) > 1e-9:
        raise RuntimeError("tlim changed between resolutions: {} != {}".format(t, t_end))
    print("res={}  checking against analytic solution at t = {}".format(res, t))

    sol = analytic(X1, X2, t, cm, gam)
    for v in VARS:
        err = np.mean(np.abs(dump[v] - sol[v]))
        L1[v].append(err)
        print("res={:4d}  L1({}) = {:.3e}".format(res, v, err))

L1 = {v: np.array(l) for v, l in L1.items()}

fail = 0
print()
# The mode-solution error converges at second order in the interior, but the
# polar/axis-side boundary layer leaves a wake that converges much more
# slowly (empirically ~N^-0.7 at the inner rings, plateauing at fixed width).
# This is the point of the test: the wake must at least be converging away,
# and must stay a small fraction of the mode amplitude.
for v in MODE_VARS:
    fit = np.polyfit(np.log(RES), np.log(L1[v]), 1)[0]
    print("Mode variable {}: power fit = {:.2f}".format(v, fit))
    if fit > -0.5:
        print("  FAIL: L1({}) is not converging away (fit {:.2f})".format(v, fit))
        fail = 1
    if L1[v][-1] > 0.1 * cm["amp"]:
        print("  FAIL: L1({}) = {} is >10% of mode amplitude".format(v, L1[v][-1]))
        fail = 1

# Background equilibrium must not break down
for v in BG_VARS:
    print("Background variable {}: L1 = {}".format(v, L1[v]))
    if np.any(L1[v] > 10.0 * cm["amp"]):
        print("  FAIL: background variable {} drifted by {}".format(v, L1[v]))
        fail = 1

# Sanity: the wave must actually have propagated. Compare against the t=0
# analytic state; if the mode is frozen the "error" against t=0 is just the
# mode amplitude itself, and converged physics would look identical.
dump = FluidState("ismr_cyl_{}_end.phdf".format(RES[-1]), add_grid=False)
params = dump.params
cm = params["cylmodes"]
gam = float(params["gamma"])
cm["rmax"] = float(params["x1max"])
res = RES[-1]
x1min, x1max = float(params["x1min"]), float(params["x1max"])
x2min, x2max = float(params["x2min"]), float(params["x2max"])
X1 = (((np.arange(res) + 0.5) / res * (x1max - x1min) + x1min).reshape(res, 1, 1)
      * np.ones((1, res, 1)))
X2 = (((np.arange(res) + 0.5) / res * (x2max - x2min) + x2min).reshape(1, res, 1)
      * np.ones((res, 1, 1)))
sol0 = analytic(X1, X2, 0.0, cm, gam)
moved = np.mean(np.abs(dump["U3"] - sol0["U3"]))
mode_scale = np.mean(np.abs(sol0["U3"]))
print("\nDisplacement vs t=0 state: {:.3e} (mode scale {:.3e})".format(moved, mode_scale))
if moved < 0.5 * mode_scale:
    print("  FAIL: mode does not appear to have propagated")
    fail = 1

# Plots
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(1, 1, 1)
    for v in VARS:
        ax.plot(RES, L1[v], marker="s", label=v)
    norm = L1["U3"][0] * RES[0] ** 2
    xmin, xmax = RES[0] / 2, RES[-1] * 2
    ax.plot([xmin, xmax], norm * np.asarray([xmin, xmax]) ** -2, "k--", label="N^-2")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim([RES[0] / np.sqrt(2), RES[-1] * np.sqrt(2)])
    ax.set_xlabel("N")
    ax.set_ylabel("L1")
    ax.legend(loc=1)
    plt.subplots_adjust(left=0.22, bottom=0.18, top=0.97, right=0.97)
    plt.savefig("convergence_ismr_cylmodes.png", dpi=300)
except ImportError:
    print("matplotlib not available, skipping plot")

sys.exit(fail)
