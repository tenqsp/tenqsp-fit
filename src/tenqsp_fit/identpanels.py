# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``result.plot_diagnostics(panels="identifiability")``: what the fit says about which
quantities the data determine, in four panels, from what is already computed (no model run):

- **the profiles** computed (``result.profile(name)``): -2LL above its minimum against the
  value held, with the cut-off;
- **the eigenvalue spectrum** the doctor reads: of the curvature of -2LL at the estimates
  (after ``nuts``, of the posterior precision), on the estimation scales, as the doctor's
  curvature ratio (the square root of each eigenvalue over the largest), with the line under
  which the doctor calls a ridge;
- **the rank check's directions** (``result.identifiability()`` or
  ``tf.identifiability(problem)``): each direction's loadings on the quantities;
- **the prior-to-posterior contraction** after ``nuts``: each quantity's posterior SD over its
  prior's (estimation scale), and for each named prediction computed with its prior, the
  width of its 95 % interval over the prior's.

A panel without its input says how to compute it.
"""

from __future__ import annotations

import math

import numpy as np


def _note(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", wrap=True, fontsize=9,
            transform=ax.transAxes, color="0.35")  # fmt: skip
    ax.set_xticks([])
    ax.set_yticks([])


def _profiles(ax, result) -> None:
    profiles = getattr(result, "_profiles", {}) or {}
    ax.set_title("profiles", fontsize=10)
    if not profiles:
        _note(ax, "no profile computed:\nresult.profile(name)")
        return
    cut = math.nan
    for name, prof in profiles.items():
        d = prof.table.sort_values("value")
        v = d["value"].to_numpy(float)
        rise = d["-2LL"].to_numpy(float) - prof.m2ll
        rel = v / prof.estimate if prof.estimate not in (0.0,) and np.all(v > 0) else v
        ax.plot(rel, rise, "-o", ms=3, lw=1.2, label=name)
        cut = prof.cut if math.isfinite(prof.cut) else cut
    if math.isfinite(cut):
        ax.axhline(cut, color="0.4", ls="--", lw=0.9)
    if all(np.all(p.table["value"].to_numpy(float) > 0) and p.estimate > 0
           for p in profiles.values()):  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlabel("value held / estimate")
    else:
        ax.set_xlabel("value held")
    ax.set_ylabel("-2LL above its minimum")
    ax.legend(fontsize=8, frameon=False)


def _curvature(result):
    """The matrix whose eigenvalues the doctor reads, on the estimation scales: the Hessian of
    -2LL; after ``nuts``, the posterior precision (the inverse covariance of the draws)."""
    if result.method == "nuts":
        from .doctor import _u_of

        names, sc = list(result.names), list(result.scales)
        U = np.column_stack([_u_of(result.draws[n].to_numpy(float), sc[i])
                             for i, n in enumerate(names)])  # fmt: skip
        U = U[np.all(np.isfinite(U), axis=1)]
        U = U[:, np.ptp(U, axis=0) > 0]
        if U.shape[1] < 2 or len(U) <= U.shape[1]:
            return None, ""
        return np.linalg.inv(np.cov(U, rowvar=False)), "posterior precision"
    H = np.asarray(getattr(result, "hessian_u", np.nan), float)
    if H.ndim != 2 or len(H) < 2 or not np.all(np.isfinite(H)):
        return None, ""
    return 0.5 * (H + H.T), "curvature of -2LL"


def _spectrum(ax, result) -> None:
    from .doctor import RIDGE

    ax.set_title("eigenvalue spectrum", fontsize=10)
    M, what = _curvature(result)
    if M is None:
        _note(ax, "no curvature at the estimates\n(standard errors not computed)")
        return
    w = np.sort(np.linalg.eigvalsh(M))[::-1]
    top = float(w[0])
    # as the doctor reads them: below -RIDGE^2 of the largest it curves down; otherwise the
    # curvature ratio sqrt(eigenvalue / largest), 0 for round-off below 0 (an exact ridge)
    down = w < -(RIDGE**2) * top
    ratio = np.sqrt(np.clip(w, 0.0, None) / top)
    floor = RIDGE**2
    x = np.arange(1, len(w) + 1)
    up = ~down
    ax.semilogy(x[up], np.maximum(ratio[up], floor), "o-", ms=4, lw=1.2, color="#1f77b4")
    flat = up & (ratio < floor)
    if flat.any():
        ax.plot(x[flat], np.full(flat.sum(), floor), "s", color="#d62728", ms=5,
                label="flat (ratio 0)")  # fmt: skip
    if down.any():
        ax.plot(x[down], np.full(down.sum(), floor), "v", color="#9467bd", ms=6,
                label="curves down: not a minimum")  # fmt: skip
    if flat.any() or down.any():
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.axhline(RIDGE, color="#d62728", ls="--", lw=0.9)
    ax.text(x[-1], RIDGE, " ridge", va="bottom", ha="right", fontsize=8, color="#d62728")
    ax.set_xticks(x)
    ax.set_xlabel("direction (strongest first)")
    ax.set_ylabel(f"curvature ratio: sqrt(eigenvalue / largest)\n({what}, estimation "
                  "scales)")  # fmt: skip
    ax.set_ylim(floor / 5, 2.0)


def _directions(ax, result) -> None:
    from .passport import _ident

    ax.set_title("rank check: directions not determined", fontsize=10)
    ident = _ident(result)
    if ident is None:
        _note(ax, "rank check not run:\nresult.identifiability()")
        return
    dirs = list(ident.directions) + list(getattr(ident, "weak", []) or [])
    if not dirs:
        _note(ax, f"every quantity determined\n(rank {ident.rank} of {ident.q})")
        return
    names = list(dict.fromkeys(n for d in dirs for n in d.loadings))
    width = 0.8 / len(dirs)
    x = np.arange(len(names))
    for k, d in enumerate(dirs):
        v = [float(d.loadings.get(n, 0.0)) for n in names]
        what = "not determined" if d in ident.directions else "weak"
        ax.bar(x + (k - (len(dirs) - 1) / 2) * width, v, width, label=f"{k + 1}: {what}")
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("loading (estimation scale)")
    ax.legend(fontsize=8, frameon=False)


def _contraction(ax, result) -> None:
    ax.set_title("prior to posterior", fontsize=10)
    if result.method != "nuts":
        _note(ax, f"contraction is for method nuts;\nthis fit is {result.method}")
        return
    ev = {}
    for f in result.doctor().findings:
        if f.check == "prior and data":
            ev = dict(f.evidence)
    rows = [(n, float(v), "quantity") for n, v in ev.items()]
    for out in (getattr(result, "_summaries", {}) or {}).values():
        t = out.table
        if "contraction" not in t.columns:
            continue
        # its contraction is 1 minus the width ratio: shown as the ratio, as the quantities'
        rows += [(str(r["name"]), 1.0 - float(r["contraction"]), "named prediction")
                 for _, r in t.iterrows() if np.isfinite(r["contraction"])]  # fmt: skip
    rows = list({r[0]: r for r in rows}.values())
    if not rows:
        _note(ax, "no prior to compare with")
        return
    y = np.arange(len(rows))[::-1]
    col = ["#1f77b4" if k == "quantity" else "#2ca02c" for _, _, k in rows]
    ax.barh(y, [max(v, 1e-12) for _, v, _ in rows], color=col, left=1e-12)
    ax.set_yticks(y, [n for n, _, _ in rows], fontsize=8)
    ax.axvline(1.0, color="0.4", ls="--", lw=0.9)
    ax.set_xscale("log")
    vals = [v for _, v, _ in rows if v > 0]
    ax.set_xlim(min(min(vals, default=0.1), 0.1) / 2, max(2.0, max(vals, default=1) * 1.5))
    ax.set_xlabel("posterior SD / prior SD (log scale; 1: the data add nothing)\n"
                  "green: named predictions, the 95 % intervals' widths")  # fmt: skip


def plot_identifiability(result, fig=None):
    """See the module. Returns the figure."""
    from .results import _pyplot

    plt = _pyplot()
    if fig is None:
        fig = plt.figure(figsize=(11.0, 7.6), layout="constrained")
    ax = fig.subplots(2, 2).ravel()
    _profiles(ax[0], result)
    _spectrum(ax[1], result)
    _directions(ax[2], result)
    _contraction(ax[3], result)
    fig.suptitle(f"{result.problem.name}: what the data determine ({result.method})",
                 fontsize=11)  # fmt: skip
    return fig
