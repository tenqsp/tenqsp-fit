# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method laplace`` with levels above the unit (``group STUDY, SITE``).

**The scores.** Besides each unit's scores (``laplace``), each group of each level has a
standard-normal score per quantity with a spread at that level; a unit's value adds its
groups' effects (``sd_level * score``) on the scale where the family is normal. The units of
one outermost group share their groups' scores, so they are no longer independent: the
Laplace approximation integrates each outermost group with everything inside it.

**One inner problem per outermost group.** Its scores are the groups' scores gamma_b (all
levels, in one vector) and its units' scores z_i. The curvature (FOCE-I, as ``laplace``) is a
block arrow: a block D_i per unit (its own scores, with R^-1), a block A_b for the groups'
scores (with I), and the cross terms C_i between a unit and its groups. With the Schur
complement S_b = A_b - sum_i C_i' D_i^-1 C_i, the Newton step and the log-determinant

    log|H_b| = sum_i log|D_i| + log|S_b|

cost time linear in the units and cubic only in the groups' scores of one outermost group.
The steps are Fisher scoring with step halving per outermost group, from the same starts as
``laplace`` (zero, the modes in hand, fixed random draws; per outermost group the lowest).

**-2LL** = sum_b [L_b + sum_i z_i' R^-1 z_i + |gamma_b|^2 + log|H_b|] + n log|R|.

**The gradient** by the implicit function theorem, as ``laplace``: dO/du = dF/du + dF/dz
dz/du, with dz/du = -H^-1 d(grad g)/du solved by the same Schur complement per outermost
group. When the solver gives second derivatives, every term is an automatic derivative of the
units' predictions as quadratics in their model parameters (one run). Otherwise the inner
gradient's derivatives come from central differences at fixed modes (no inner fit: the units'
scores all at once, and each position of the groups' scores in every block at once, as the
blocks are independent), and -2LL is differenced along each direction with the modes moved
by their derivative: a total derivative, 4p + 2q single runs. The modes' derivative predicts
the modes at the next point.

**The modes as the methods see them**: each unit's scores followed by its groups' scores
(one column per level and quantity, ``CL@STUDY``): ``cond._model_params(x, Z)`` gives each
unit's values with its groups' effects. ``q`` counts those columns, and ``_R`` is the
correlation of the unit's scores with an identity for the groups' (a new unit draws new
groups)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .laplace import (
    FD_GRAD,
    HALVINGS,
    INNER_MAXITER,
    INNER_TOL,
    NOISE,
    SEARCH_MAXITER,
    SEARCH_SD,
    SEARCH_STARTS,
    Laplace,
)
from .optimize import to_x


class NestedLaplace(Laplace):
    """The Laplace objective of a problem with group levels (see the module notes)."""

    def __init__(self, problem):
        super().__init__(problem)
        cond = self._cond
        gr = cond.groups
        self.qu = cond.n_scores  # each unit's own scores
        self.r = cond.n_group_cols  # each unit's groups' score columns
        self.q = self.qu + self.r
        self.groups = gr
        n = self.n
        # each group score's place: per column c (a level and a quantity), the groups of that
        # level; a score belongs to the outermost group above its group
        top = gr.index[:, 0]
        nb = int(top.max()) + 1
        size = np.zeros(nb, np.int64)
        place: dict[tuple[int, int], int] = {}  # (column, group) -> position in its block
        pos = np.zeros((n, self.r), np.int64)
        for c, (_, _, j, _, _, _) in enumerate(cond.group_spec):
            for i in range(n):
                key = (c, int(gr.index[i, j]))
                if key not in place:
                    b = int(top[i])
                    place[key] = int(size[b])
                    size[b] += 1
                pos[i, c] = place[key]
        self.nb, self.rmax = nb, int(size.max())
        self._blk = jnp.asarray(top)
        self._pos = jnp.asarray(pos)
        mask = np.arange(self.rmax)[None, :] < size[:, None]
        self._gmask = jnp.asarray(mask, dtype=jnp.float64)  # (blocks, rmax): real scores
        rng = np.random.default_rng(0)
        self._draws = SEARCH_SD * rng.standard_normal((SEARCH_STARTS, n, self.qu))
        self._gdraws = SEARCH_SD * rng.standard_normal((SEARCH_STARTS, nb, self.rmax)) * mask
        self._quadratic = False  # (the base class's per-unit gradient: not used here)
        # the gradient through the units' quadratic predictions (module notes), else by
        # differences with the modes refitted
        self._exact_gradient = bool(cond._wrt)
        self._compiled = core = jax.jit(cond._tolerant(self._core))
        self._core_jit = lambda u, Z0, want, tol: core(
            u, Z0, want, tol=cond._tol0 if tol is None else tol
        )
        search = jax.jit(cond._tolerant(self._search))
        self._search_jit = lambda u, Zs, Gs, tol: search(
            u, Zs, Gs, tol=cond._tol0 if tol is None else tol
        )

    # ------------------------------------------------------------------ the scores
    def _R(self, x):
        """The unit's scores' correlation, then an identity for its groups' scores."""
        Ru = super()._R(x)
        out = jnp.eye(self.q)
        return out.at[: self.qu, : self.qu].set(Ru[: self.qu, : self.qu])

    def _Ru(self, x):
        return super()._R(x)[: self.qu, : self.qu]

    def _zx(self, Z, G):
        """Each unit's scores, then its groups' (units, q)."""
        return jnp.concatenate([Z, G[self._blk[:, None], self._pos]], axis=1)

    def _split(self, Zx):
        """(units' scores, groups' scores (blocks, rmax)) from each unit's extended scores."""
        Zx = jnp.asarray(Zx, dtype=jnp.float64)
        G = jnp.zeros((self.nb, self.rmax)).at[self._blk[:, None], self._pos].set(Zx[:, self.qu :])
        return Zx[:, : self.qu], G

    def _seg(self, v):
        return jax.ops.segment_sum(v, self._blk, num_segments=self.nb)

    def _scatter_vec(self, v):  # (units, r) -> (blocks, rmax)
        return jnp.zeros((self.nb, self.rmax)).at[self._blk[:, None], self._pos].add(v)

    def _scatter_mat(self, M):  # (units, r, r) -> (blocks, rmax, rmax)
        b, p = self._blk[:, None, None], self._pos
        return jnp.zeros((self.nb, self.rmax, self.rmax)).at[b, p[:, :, None], p[:, None, :]].add(M)

    def _pieces(self, x, Z, G, Rinv, full=False, grads=False):
        """At (Z, G): per outermost group 2g and log|H_b|, and the Fisher-scoring step (with
        ``full``, also each unit's L, D, D^-1 C and each block's S)."""
        qu = self.qu
        Zx = self._zx(Z, G)
        preds, Jp = self._Jp(x, Zx)
        parts, L = self._local(x, preds)
        E = jnp.eye(self.q)[:, None, :] * jnp.ones((1, self.n, 1))
        mp = self._cond._model_params
        dP = jax.vmap(lambda e: jax.jvp(lambda Z_: mp(x, Z_), (Zx,), (e,))[1])(E)
        Ht = jnp.zeros((self.n, self.q, self.q))
        gL = jnp.zeros((self.n, self.q))
        for (_, dterm, info), jp in zip(parts, Jp, strict=True):
            J = jnp.einsum("wnm,knw->nmk", jp, dP)
            Ht = Ht + jnp.einsum("nmk,nm,nml->nkl", J, info, J)
            gL = gL + jnp.einsum("nmk,nm->nk", J, dterm)
        D = Ht[:, :qu, :qu] + Rinv
        C = Ht[:, :qu, qu:]
        A = Ht[:, qu:, qu:]
        gz = 0.5 * gL[:, :qu] + Z @ Rinv
        g2 = self._seg(L + jnp.sum((Z @ Rinv) * Z, axis=1)) + jnp.sum(G * G, axis=1)
        DinvC = jnp.linalg.solve(D, C)
        Dinvg = jnp.linalg.solve(D, gz[..., None])[..., 0]
        eye = jnp.eye(self.rmax)[None] * jnp.ones((self.nb, 1, 1))
        S = eye + self._scatter_mat(A - jnp.einsum("nqr,nqs->nrs", C, DinvC))
        gG = G + self._scatter_vec(0.5 * gL[:, qu:])
        rhs = -gG + self._scatter_vec(jnp.einsum("nqr,nq->nr", C, Dinvg))
        if grads:  # the inner problem's gradient, by the units' and by the groups' scores
            logD_ = 2.0 * jnp.sum(
                jnp.log(jnp.diagonal(jnp.linalg.cholesky(D), axis1=1, axis2=2)), 1
            )
            logS_ = 2.0 * jnp.sum(
                jnp.log(jnp.diagonal(jnp.linalg.cholesky(S), axis1=1, axis2=2)), 1
            )
            return g2, self._seg(logD_) + logS_, gz, gG * self._gmask
        dG = jnp.linalg.solve(S, rhs[..., None])[..., 0] * self._gmask
        dZ = -(Dinvg + jnp.einsum("nqr,nr->nq", DinvC, dG[self._blk[:, None], self._pos]))
        logD = 2.0 * jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(D), axis1=1, axis2=2)), 1)
        logS = 2.0 * jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(S), axis1=1, axis2=2)), 1)
        # where the step is not a number: down the gradient, at most 1 long
        unit_bad = (~jnp.all(jnp.isfinite(dZ), axis=1)).astype(jnp.float64)
        bad = ~jnp.all(jnp.isfinite(dG), axis=1) | (self._seg(unit_bad) > 0)
        size = jnp.maximum(1.0, jnp.sqrt(self._seg(jnp.sum(gz * gz, 1)) + jnp.sum(gG * gG, 1)))
        dZ = jnp.where(bad[self._blk][:, None], -jnp.nan_to_num(gz) / size[self._blk][:, None], dZ)
        dG = jnp.where(bad[:, None], -jnp.nan_to_num(gG) / size[:, None], dG) * self._gmask
        if full:
            return g2, self._seg(logD) + logS, L, D, DinvC, S
        return g2, self._seg(logD) + logS, dZ, dG

    # ------------------------------------------------------------------ the inner fit
    def _modes_nested(self, x, Z0, G0, maxiter=INNER_MAXITER):
        """The conditional modes at x from (Z0, G0), by Fisher scoring with step halving per
        outermost group: (Z, G, 2g per block, log|H| per block, iterations)."""
        x = jax.lax.stop_gradient(x)
        Rinv = jnp.linalg.inv(self._Ru(x))
        blk = self._blk
        first = self._pieces(x, Z0, G0, Rinv)
        bad = ~jnp.isfinite(first[0])  # a block whose run fails from the start: from 0
        Z0 = jnp.where(bad[blk][:, None], 0.0, Z0)
        G0 = jnp.where(bad[:, None], 0.0, G0)
        g0, _, dZ0, dG0 = jax.lax.cond(
            jnp.any(bad), lambda: self._pieces(x, Z0, G0, Rinv), lambda: first
        )

        def body(c):
            Z, G, g, a, dZ, dG, done, it = c
            step = jnp.where(done, 0.0, a)
            Zt = Z + step[blk][:, None] * dZ
            Gt = G + step[:, None] * dG
            gt, _, dZt, dGt = self._pieces(x, Zt, Gt, Rinv)
            ok = ~done & jnp.isfinite(gt) & (gt <= g + NOISE)
            Z = jnp.where(ok[blk][:, None], Zt, Z)
            G = jnp.where(ok[:, None], Gt, G)
            g = jnp.where(ok, gt, g)
            moved = jnp.maximum(
                jax.ops.segment_max(jnp.max(jnp.abs(a[blk][:, None] * dZ), 1), blk, self.nb),
                jnp.max(jnp.abs(a[:, None] * dG), axis=1),
            )
            done = done | (ok & (moved < INNER_TOL)) | (~ok & (a < 0.5**HALVINGS))
            dZ = jnp.where(ok[blk][:, None], dZt, dZ)
            dG = jnp.where(ok[:, None], dGt, dG)
            a = jnp.where(ok, 1.0, 0.5 * a)
            return Z, G, g, a, dZ, dG, done, it + 1

        c0 = (Z0, G0, g0, jnp.ones(self.nb), dZ0, dG0, ~jnp.isfinite(g0), 0)
        Z, G, g, _, _, _, _, it = jax.lax.while_loop(
            lambda c: (c[7] < maxiter) & ~jnp.all(c[6]), body, c0
        )
        g, logH, _, _ = self._pieces(x, Z, G, Rinv)
        return Z, G, g, logH, it

    def _value(self, x, Z0, G0):
        Z, G, g, logH, it = self._modes_nested(x, Z0, G0)
        Ru = self._Ru(x)
        logdetR = 2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(Ru))))
        return jnp.sum(g + logH) + self.n * logdetR, Z, G, it

    def _core(self, u, Zx0, want):
        """-2LL at u with the modes from Zx0; when ``want``, its gradient and the modes'
        derivative by u, by central differences with the modes refitted (module notes)."""
        x = to_x(u, self.scales)
        Z0, G0 = self._split(Zx0)
        value, Z, G, it = self._value(x, Z0, G0)
        Zx = self._zx(Z, G)
        p = u.shape[0]

        def differences():
            if self._exact_gradient:
                try:
                    return self._gradient_quadratic(u, Z, G)
                except (ValueError, NotImplementedError):  # no second derivatives
                    self._exact_gradient = False
            return self._gradient_fixed(u, Z, G)

        none = (jnp.zeros(p), jnp.zeros((self.n, self.q, p)))
        grad, dz = jax.lax.cond(want, differences, lambda: none)
        return value, Zx, grad, dz, it

    def _ift(self, D, Ct, A, r_Z, r_G):
        """The modes' derivative by u from the inner Hessian's blocks (D: units' own, Ct: a
        unit's scores by its block's group scores, A: the block's group scores) and the
        gradients' derivatives by u (r_Z, r_G), by the Schur complement per block."""
        eye = jnp.eye(self.rmax)[None] * jnp.ones((self.nb, 1, 1))
        D = 0.5 * (D + jnp.swapaxes(D, 1, 2))
        A = 0.5 * (A + jnp.swapaxes(A, 1, 2))
        A = A * self._gmask[:, :, None] * self._gmask[:, None, :]
        A = A + (1.0 - self._gmask)[:, :, None] * eye  # the padding: an identity
        DinvC = jnp.linalg.solve(D, Ct)
        S = A - jax.ops.segment_sum(jnp.einsum("nqr,nqs->nrs", Ct, DinvC), self._blk, self.nb)
        Dinv_rZ = jnp.linalg.solve(D, r_Z)  # (units, qu, p)
        rhs = -r_G + jax.ops.segment_sum(jnp.einsum("nqr,nqp->nrp", Ct, Dinv_rZ), self._blk,
                                         self.nb)  # fmt: skip
        dG = jnp.linalg.solve(S, rhs) * self._gmask[:, :, None]  # (blocks, rmax, p)
        dZ = -(Dinv_rZ + jnp.einsum("nqr,nrp->nqp", DinvC, dG[self._blk]))
        return dZ, dG

    def _gradient_fixed(self, u, Z, G):
        """The gradient and the modes' derivative by central differences at fixed modes (no
        inner fit): the inner gradient's derivatives by u and by the scores give dZ/du (the
        units' scores all at once; each group-score position in every block at once, as the
        blocks are independent), then -2LL along each direction with the modes moved by it.
        2p + 2qu + 2rmax + 2p single runs."""
        sc, p, h, qu = self.scales, u.shape[0], FD_GRAD, self.qu

        def fg(w, Z_, G_):
            x_ = to_x(w, sc)
            Ru = self._Ru(x_)
            g2, logH, gz, gG = self._pieces(x_, Z_, G_, jnp.linalg.inv(Ru), grads=True)
            logdetR = 2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(Ru))))
            return jnp.sum(g2 + logH) + self.n * logdetR, gz, gG

        Eu = jnp.eye(p) * h
        _, gz, gG = jax.vmap(lambda w: fg(w, Z, G))(jnp.concatenate([u + Eu, u - Eu]))
        r_Z = jnp.transpose((gz[:p] - gz[p:]) / (2 * h), (1, 2, 0))  # (units, qu, p)
        r_G = jnp.transpose((gG[:p] - gG[p:]) / (2 * h), (1, 2, 0))  # (blocks, rmax, p)
        EZ = jnp.eye(qu)[:, None, :] * jnp.ones((1, self.n, 1)) * h
        _, gz, _ = jax.vmap(lambda e: fg(u, Z + e, G))(jnp.concatenate([EZ, -EZ]))
        D = jnp.transpose((gz[:qu] - gz[qu:]) / (2 * h), (1, 2, 0))  # (units, qu, qu)
        EG = jnp.eye(self.rmax)[:, None, :] * self._gmask[None] * h
        _, gz, gG = jax.vmap(lambda e: fg(u, Z, G + e))(jnp.concatenate([EG, -EG]))
        m = self.rmax
        Ct = jnp.transpose((gz[:m] - gz[m:]) / (2 * h), (1, 2, 0))  # (units, qu, rmax)
        A = jnp.transpose((gG[:m] - gG[m:]) / (2 * h), (1, 2, 0))  # (blocks, rmax, rmax)
        dZ, dG = self._ift(D, Ct, A, r_Z, r_G)
        # -2LL along u_k with the modes moving along their derivative: a total derivative
        steps = jnp.concatenate([jnp.eye(p), -jnp.eye(p)]) * h
        dZt = jnp.concatenate([jnp.moveaxis(dZ, 2, 0), -jnp.moveaxis(dZ, 2, 0)]) * h
        dGt = jnp.concatenate([jnp.moveaxis(dG, 2, 0), -jnp.moveaxis(dG, 2, 0)]) * h
        F = jax.vmap(lambda s, a, b: fg(u + s, Z + a, G + b)[0])(steps, dZt, dGt)
        grad = (F[:p] - F[p:]) / (2 * h)
        dzx = jnp.concatenate([dZ, dG[self._blk[:, None], self._pos]], axis=1)
        return grad, dzx

    def _gradient_quadratic(self, u, Z, G):
        """The gradient of -2LL by u at the modes (Z, G) by the implicit function theorem,
        every derivative automatic through the units' quadratic predictions (one run), and
        the modes' derivative by u: the inner problem's Hessian is a block arrow, solved by
        its Schur complement as the Newton step."""
        sc, mp, qu = self.scales, self._cond._model_params, self.qu
        fq = self._quadratic_of(to_x(u, sc), self._zx(Z, G))
        E = jnp.eye(self.q)[:, None, :] * jnp.ones((1, self.n, 1))
        eye = jnp.eye(self.rmax)[None] * jnp.ones((self.nb, 1, 1))

        def FG(u_, Z_, G_):
            """-2LL (a number) and the gradient of g by the scores, (units, qu) and
            (blocks, rmax), at u_ and the scores, through the quadratic predictions."""
            x_ = to_x(u_, sc)
            Ru = self._Ru(x_)
            Rinv = jnp.linalg.inv(Ru)
            logdetR = 2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(Ru))))
            Zx = self._zx(Z_, G_)
            preds, lin = jax.linearize(lambda Zz: fq(mp(x_, Zz)), Zx)
            Jz = jax.vmap(lin)(E)  # per link (q, units, measurements)
            parts, L = self._local(x_, preds)
            Ht = jnp.zeros((self.n, self.q, self.q))
            gL = jnp.zeros((self.n, self.q))
            for (_, dterm, info), J in zip(parts, Jz, strict=True):
                Ht = Ht + jnp.einsum("knm,nm,lnm->nkl", J, info, J)
                gL = gL + jnp.einsum("knm,nm->nk", J, dterm)
            D = Ht[:, :qu, :qu] + Rinv
            C = Ht[:, :qu, qu:]
            DinvC = jnp.linalg.solve(D, C)
            S = eye + self._scatter_mat(Ht[:, qu:, qu:] - jnp.einsum("nqr,nqs->nrs", C, DinvC))
            logD = jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(D), axis1=1, axis2=2)), 1)
            logS = jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(S), axis1=1, axis2=2)), 1)
            g2 = jnp.sum(L + jnp.sum((Z_ @ Rinv) * Z_, axis=1)) + jnp.sum(G_ * G_)
            F = g2 + 2.0 * (jnp.sum(logD) + jnp.sum(logS)) + self.n * logdetR
            gz = 0.5 * gL[:, :qu] + Z_ @ Rinv
            gG = (G_ + self._scatter_vec(0.5 * gL[:, qu:])) * self._gmask
            return F, gz, gG

        F_u = jax.grad(lambda v: FG(v, Z, G)[0])(u)  # (p,)
        F_Z, F_G = jax.grad(lambda Zz, Gg: FG(u, Zz, Gg)[0], argnums=(0, 1))(Z, G)
        r_Z, r_G = jax.jacfwd(lambda v: FG(v, Z, G)[1:])(u)  # (units, qu, p), (blocks, rmax, p)

        def grads(Zz, Gg):
            return FG(u, Zz, Gg)[1:]

        # the inner Hessian's blocks: by the units' scores (each unit's own), and by the
        # groups' scores (each block's own; a unit's cross terms with its block's scores)
        EZ = jnp.eye(qu)[:, None, :] * jnp.ones((1, self.n, 1))
        D = jax.vmap(lambda e: jax.jvp(grads, (Z, G), (e, jnp.zeros_like(G)))[1][0])(EZ)
        D = jnp.transpose(D, (1, 2, 0))  # (units, qu, qu)
        EG = jnp.eye(self.rmax)[:, None, :] * jnp.ones((1, self.nb, 1))
        CG = jax.vmap(lambda e: jax.jvp(grads, (Z, G), (jnp.zeros_like(Z), e))[1])(EG)
        Ct = jnp.transpose(CG[0], (1, 2, 0))  # (units, qu, rmax): d gz_i / d G_b
        A = jnp.transpose(CG[1], (1, 2, 0))  # (blocks, rmax, rmax)
        dZ, dG = self._ift(D, Ct, A, r_Z, r_G)
        grad = F_u + jnp.einsum("nq,nqp->p", F_Z, dZ) + jnp.einsum("br,brp->p", F_G, dG)
        dzx = jnp.concatenate([dZ, dG[self._blk[:, None], self._pos]], axis=1)
        return grad, dzx

    def _search(self, u, Zs, Gs):
        """Per outermost group, where the inner fit (at most SEARCH_MAXITER iterations) gets
        with the lowest 2g over the starts."""
        x = to_x(u, self.scales)

        def one(Z0, G0):
            Z, G, g, _, _ = self._modes_nested(x, Z0, G0, SEARCH_MAXITER)
            return Z, G, g

        Zk, Gk, gk = jax.vmap(one)(Zs, Gs)
        gk = jnp.where(jnp.isfinite(gk), gk, jnp.inf)
        k = jnp.argmin(gk, axis=0)  # (blocks,)
        G = jnp.take_along_axis(Gk, k[None, :, None], axis=0)[0]
        Z = jnp.take_along_axis(Zk, k[self._blk][None, :, None], axis=0)[0]
        return self._zx(Z, G)

    def search(self, u, Z=None, *, tol=None) -> np.ndarray:
        """The modes at u by a search per outermost group (as ``Laplace.search``)."""
        Zx = np.zeros((self.n, self.q)) if Z is None else np.asarray(Z, float)
        Z1, G1 = self._split(Zx)
        Zs = np.concatenate([np.zeros((1, self.n, self.qu)), np.asarray(Z1)[None], self._draws])
        Gs = np.concatenate([np.zeros((1, self.nb, self.rmax)), np.asarray(G1)[None],
                             self._gdraws])  # fmt: skip
        u = jnp.asarray(u, dtype=jnp.float64)
        return np.asarray(self._search_jit(u, jnp.asarray(Zs), jnp.asarray(Gs), tol))

    # ------------------------------------------------------------------ draws of the scores
    def new_scores(self, rng, n):
        """``n`` studies of new units in the data's design (n, units, q), standard normal:
        each unit its own scores, each group of each level its own, shared by its units."""
        gr, cond = self.groups, self._cond
        E = rng.standard_normal((n, self.n, self.q))
        for c, (_, _, j, _, _, _) in enumerate(cond.group_spec):
            g = rng.standard_normal((n, gr.counts[j]))
            E[:, :, self.qu + c] = g[:, gr.index[:, j]]
        return E

    def _factors(self, u, Zx):
        """At u and the modes Zx: each block's log|H_b|, each unit's D and D^-1 C, each
        block's S (the Laplace posterior of the scores is normal with that precision)."""
        if not hasattr(self, "_factors_jit"):
            cond = self._cond

            def f(u, Zx):
                x = to_x(u, self.scales)
                Z, G = self._split(Zx)
                Rinv = jnp.linalg.inv(self._Ru(x))
                _, logH, _, D, DinvC, S = self._pieces(x, Z, G, Rinv, full=True)
                return logH, D, DinvC, S

            fn = jax.jit(cond._tolerant(f))
            self._factors_jit = lambda u, Zx: fn(u, Zx, tol=cond._tol0)
        out = self._factors_jit(jnp.asarray(u, dtype=jnp.float64),
                                jnp.asarray(Zx, dtype=jnp.float64))  # fmt: skip
        return tuple(np.asarray(a) for a in out)

    def draws(self, u, Zx, n, rng, df=None):
        """``n`` draws of every unit's scores (units, q) from the Laplace posterior at u, the
        modes Zx: per outermost group its groups' scores, then each unit's given them, so the
        units of a group share their groups' draws. ``df``: a multivariate t with ``df``
        degrees of freedom instead of the normal. Returns the draws (n, units, q) and each
        block's log-density of its draw (n, blocks)."""
        from scipy.special import gammaln

        logH, D, DinvC, S = self._factors(u, Zx)
        blk, pos = np.asarray(self._blk), np.asarray(self._pos)
        mask = np.asarray(self._gmask)
        LD, LS = np.linalg.cholesky(D), np.linalg.cholesky(S)
        eg = rng.standard_normal((n, self.nb, self.rmax)) * mask
        ez = rng.standard_normal((n, self.n, self.qu))
        dg = np.linalg.solve(np.swapaxes(LS, -1, -2)[None], eg[..., None])[..., 0]
        dz0 = np.linalg.solve(np.swapaxes(LD, -1, -2)[None], ez[..., None])[..., 0]
        m = np.sum(eg**2, axis=2)
        np.add.at(m.T, blk, np.sum(ez**2, axis=2).T)  # each block's |eps|^2
        d = mask.sum(1) + np.bincount(blk, minlength=self.nb) * self.qu
        if df is None:
            s = np.ones((n, self.nb))
            logq = -0.5 * (d * np.log(2 * np.pi) - logH + m)
        else:
            s = np.sqrt(df / rng.chisquare(df, size=(n, self.nb)))
            logq = (gammaln((df + d) / 2) - gammaln(df / 2) - d / 2 * np.log(df * np.pi)
                    + 0.5 * logH - (df + d) / 2 * np.log1p(s**2 * m / df))  # fmt: skip
        dg = dg * s[:, :, None]
        dz = dz0 * s[:, blk, None] - np.einsum("uqr,nur->nuq", DinvC, dg[:, blk[:, None], pos])
        Zx = np.asarray(Zx, float)
        Z0, G0 = (np.asarray(a) for a in self._split(Zx))
        Zd = Z0[None] + dz
        Gd = G0[None] + dg
        return np.concatenate([Zd, Gd[:, blk[:, None], pos]], axis=2), logq

    def importance(self, x, Zx, samples=1000, seed=7, df=5, chunk=50):
        """-2LL at x by importance sampling per outermost group (a multivariate t proposal at
        the modes with the Laplace curvature, all the block's scores together): (value, its
        Monte Carlo SE, each block's effective sample size)."""
        from scipy.special import logsumexp

        x = np.asarray(x, float)
        u = self._u(x)
        rng = np.random.default_rng(seed)
        Zs, logq = self.draws(u, Zx, samples, rng, df=df)
        if not hasattr(self, "_L_jit"):
            cond = self._cond

            def L_of(x, Zx):
                return self._local(x, self._preds(cond._model_params(x, Zx)))[1]

            fn = jax.jit(cond._tolerant(jax.vmap(L_of, in_axes=(None, 0))))
            self._L_jit = lambda x, Zs: fn(x, Zs, tol=cond._tol0)
        L = np.concatenate([np.asarray(self._L_jit(jnp.asarray(x), jnp.asarray(Zs[a : a + chunk])))
                            for a in range(0, samples, chunk)])  # fmt: skip
        blk = np.asarray(self._blk)
        Ru = np.asarray(self._Ru(jnp.asarray(x)))
        Rinv = np.linalg.inv(Ru)
        logdetR = np.linalg.slogdet(Ru)[1]
        Z, G = Zs[:, :, : self.qu], np.asarray(Zs)
        quad = np.einsum("nuq,qr,nur->nu", Z, Rinv, Z)
        per_unit = -0.5 * (L + quad + self.qu * np.log(2 * np.pi) + logdetR)
        lw = np.zeros((samples, self.nb))
        np.add.at(lw.T, blk, per_unit.T)
        # the groups' scores, each once per block (standard normal)
        Gb = np.zeros((samples, self.nb, self.rmax))
        Gb[:, blk[:, None], np.asarray(self._pos)] = G[:, :, self.qu :]
        r = np.asarray(self._gmask).sum(1)
        lw += -0.5 * (np.sum(Gb**2, axis=2) + r * np.log(2 * np.pi))
        lw -= logq
        lw = np.where(np.isfinite(lw), lw, -np.inf)
        logp = logsumexp(lw, axis=0) - np.log(samples)
        w = np.exp(lw - lw.max(0))
        ess = w.sum(0) ** 2 / np.sum(w**2, axis=0)
        rel = np.std(w, axis=0, ddof=1) / (np.mean(w, axis=0) * np.sqrt(samples))
        return float(-2 * logp.sum()), float(2 * np.sqrt(np.sum(rel**2))), ess

    # ------------------------------------------------------------------ not with groups
    def unit_gradients(self, u, Z):
        raise NotImplementedError(
            "options se=sandwich: with group levels the units are not independent (the "
            "outermost groups are); the sandwich over groups is not available yet."
        )

    def curvature(self, u, Z):
        raise NotImplementedError(
            "the per-unit curvature: with group levels the units of a group are integrated "
            "together."
        )


def laplace_objective(problem):
    """The Laplace objective of ``problem``: nested with a group line."""
    if getattr(problem, "_groups", None):
        return NestedLaplace(problem)
    return Laplace(problem)
