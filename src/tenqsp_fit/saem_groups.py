# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method saem`` with levels above the unit (``group STUDY, SITE``).

**What is independent.** With group levels the units of one outermost group (a study, with
its sites) share their groups' effects, so the outermost groups, not the units, are
independent. ``view`` presents the problem to SAEM that way: one entity per outermost group,
whose scores are its units' scores (each unit in a slot, padded to the largest group; a slot
without a unit has no data and is left out, as an occasion a unit does not have) followed by
its groups' scores.

**Centred latent values** (SAEM's, which do not move with the population values): on the
scale where each family is normal, an outermost group's ``m* + sd_study gamma``, an inner
group's ``sd_site gamma``, and a unit's ``m_i - m* + s_i z_i``, with m* the units' mean typical
value of the quantity; a unit's value is its latent value plus its groups'. The latent values
without the typical value (``m_i + s_i z_i`` and ``sd gamma``) give the same model, but then
the complete data determine the typical value through the units alone, and with few groups a
shift of the typical value against all their effects costs almost nothing: SAEM crawls along
it (an EM rate near 1). Centred, the typical value is learnt from the outermost groups, as
the data determine it. The distribution between units and groups, its
sufficient statistics, the M step, the -2LL by importance sampling and the standard errors by
Louis' formula then run per entity with the code of ``saem``; the M step of a spread at a
level is the mean square of its groups' latent values, as an occasion's.

**The MCMC** (``GroupEngine.sweep``) is not per entity: a proposal that moves every unit of a
study at once is rarely accepted. A unit's scores are proposed as in ``saem`` (from the
distribution between units, random walks, one score at a time, and an independent proposal
from the unit's Laplace approximation given its groups' scores: ``z_i | gamma`` normal at
``z^_i - D_i^-1 C_i (gamma - gamma^)`` with covariance ``D_i^-1``), each accepted on the unit's
own -2LL with its groups' scores held. A group's scores are proposed from their distribution
and by a random walk on the outermost group's scores together, accepted on the sum of its
units' -2LL."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .distributions import occasion_sd
from .laplace import INNER_MAXITER
from .saem import ACCEPT, KERNELS, PROPOSAL_STEPS, Engine, unit_loc_scale

GROUP_KERNELS = (2, 2)  # the groups' scores: from their distribution, random walk


class _CondView:
    """The objective's likelihood with the scores of the entities: each unit's values from
    its entity's slot and its groups' scores."""

    def __init__(self, cond, view):
        self._c, self._v = cond, view
        self.active = view.active

    def __getattr__(self, name):
        return getattr(self._c, name)

    def _model_params(self, x, Z):
        return self._c._model_params(x, self._v.to_units(Z))


class BlockView:
    """A NestedLaplace objective as SAEM sees it: one entity per outermost group (see the
    module notes)."""

    def __init__(self, base):
        self.base = base
        cond = base._cond
        blk = np.asarray(base._blk)
        n, nb, qu, rmax = base.n, base.nb, base.qu, base.rmax
        slot = np.zeros(n, np.int64)
        seen = np.zeros(nb, np.int64)
        for i, b in enumerate(blk):
            slot[i] = seen[b]
            seen[b] += 1
        self.umax = int(seen.max())
        self.n_units, self.nb, self.qu, self.rmax = n, nb, qu, rmax
        self.n, self.q = nb, self.umax * qu + rmax
        self._blk, self._slot = jnp.asarray(blk), slot
        self._ucols = jnp.asarray(slot[:, None] * qu + np.arange(qu)[None])  # (units, qu)
        self._gcols = jnp.asarray(self.umax * qu + np.asarray(base._pos))  # (units, r)
        act = np.zeros((nb, self.q), bool)
        act[blk[:, None], np.asarray(self._ucols)] = np.asarray(cond.active, bool)
        act[:, self.umax * qu :] = np.asarray(base._gmask) > 0
        self.active = act
        # each group position's column (level and quantity): its spread
        col = np.zeros((nb, rmax), np.int64)
        col[blk[:, None], np.asarray(base._pos)] = np.arange(base.r)[None]
        self._col = jnp.asarray(col)
        self._gmask = base._gmask
        self._unit_ls = unit_loc_scale(base)
        # hierarchical centring: per quantity with spreads at levels, its outermost column
        spec = cond.group_spec
        tops = {}
        for c, k, j, _, _, _ in spec:
            if k not in tops or j < spec[tops[k]][2]:
                tops[k] = c
        self._centred = np.zeros(qu, bool)
        self._centred[list(tops)] = True
        is_top = np.zeros(base.r, bool)
        is_top[list(tops.values())] = True
        self._top = jnp.asarray(is_top[col] & (np.asarray(base._gmask) > 0))  # (blocks, rmax)
        self._top_k = jnp.asarray(np.asarray([spec[c][1] for c in range(base.r)])[col])
        # a unit score without spread (sdlog=fix(0) with spreads at levels): not a latent value
        _, s0 = self._unit_ls(jnp.asarray(base.x0, dtype=jnp.float64))
        self._fixed = jnp.asarray(np.asarray(s0) == 0)  # (units, qu)
        act[blk[:, None], np.asarray(self._ucols)] &= ~np.asarray(self._fixed)
        self.active = act
        # the parameter expansion (GroupEngine.prior_step): per group position, +1 on itself
        # and -1 on its children (the next inner level's groups of the quantity, or the
        # units in it); none where the units of the quantity have no spread
        G0 = self.umax * qu
        T = np.zeros((nb, self.q, rmax))
        pos, ucols, fixed = np.asarray(base._pos), np.asarray(self._ucols), np.asarray(self._fixed)
        for i in range(n):
            b = blk[i]
            for c, k, j, _, _, _ in spec:
                inner = [c2 for c2, k2, j2, *_ in spec if k2 == k and j2 > j]
                a = pos[i, c]
                if inner:
                    child = G0 + pos[i, min(inner, key=lambda c2: spec[c2][2])]
                elif not fixed[i, k]:
                    child = ucols[i, k]
                else:
                    continue
                T[b, G0 + a, a] = 1.0
                T[b, child, a] = -1.0
        self._T = jnp.asarray(T)
        self.names, self.scales, self.x0 = base.names, base.scales, base.x0
        self.varying, self._pairs, self.groups = base.varying, base._pairs, base.groups
        self._preds = base._preds
        self._cond = _CondView(cond, self)

    # ------------------------------------------------------------------ the scores
    def to_units(self, Z):
        """(..., entities, q) -> (..., units, unit's scores + its groups')."""
        Z = jnp.asarray(Z)
        Zu = Z[..., self._blk[:, None], self._ucols]
        Zg = Z[..., self._blk[:, None], self._gcols]
        return jnp.concatenate([Zu, Zg], axis=-1)

    def from_units(self, Zx):
        """(units, q of a unit) -> (entities, q): the inverse of ``to_units``."""
        Zx = jnp.asarray(Zx, dtype=jnp.float64)
        Z = jnp.zeros((self.nb, self.q))
        Z = Z.at[self._blk[:, None], self._ucols].set(Zx[:, : self.qu])
        return Z.at[self._blk[:, None], self._gcols].set(Zx[:, self.qu :])

    def unit_sum(self, v):
        """Each entity's sum of a per-unit quantity (units,)."""
        return jax.ops.segment_sum(v, self._blk, num_segments=self.nb)

    def _R(self, x):
        """The entity's scores: each slot's correlation of a unit's scores, the groups' an
        identity."""
        Ru = self.base._Ru(x)
        R = jnp.eye(self.q)
        for k in range(self.umax):
            a = k * self.qu
            R = R.at[a : a + self.qu, a : a + self.qu].set(Ru)
        return R

    def loc_scale(self, x):
        """Each entity's typical values and spreads on the scale where each family is
        normal, centred (module notes): a unit's typical value less the units' mean m* of
        its quantity, when the quantity has spreads at levels; the outermost group's m*,
        the inner groups' 0; the level's spread. A unit score without a spread: 0 and 1."""
        m_u, s_u = self._unit_ls(x)
        mstar = jnp.mean(m_u, axis=0)  # (qu,)
        m_u = m_u - jnp.where(jnp.asarray(self._centred), mstar, 0.0)[None]
        m_u = jnp.where(self._fixed, 0.0, m_u)
        s_u = jnp.where(self._fixed, 1.0, s_u)
        m = jnp.zeros((self.nb, self.q)).at[self._blk[:, None], self._ucols].set(m_u)
        s = jnp.ones((self.nb, self.q)).at[self._blk[:, None], self._ucols].set(s_u)
        cond = self.base._cond
        sd = jnp.stack([occasion_sd(key, val if kind == "const" else x[val])
                        for _, _, _, key, kind, val in cond.group_spec])  # fmt: skip
        g = jnp.where(self._gmask > 0, sd[self._col], 1.0)
        G0 = self.umax * self.qu
        m = m.at[:, G0:].set(jnp.where(self._top, mstar[self._top_k], 0.0))
        return m, s.at[:, G0:].set(g)

    def _local(self, x, preds):
        parts, L = self.base._local(x, preds)
        return parts, self.unit_sum(L)

    # ------------------------------------------------------------------ Laplace
    def _u(self, x):
        return self.base._u(x)

    def search(self, u, Z=None):
        Zx = None if Z is None else np.asarray(self.to_units(Z))
        return np.asarray(self.from_units(self.base.search(u, Zx)))

    def curvature(self, u, Z):
        """Each entity's FOCE-I curvature at the modes Z (entities, q, q): the units' blocks
        D_i, their cross terms with their groups' scores, the groups' block; a slot without a
        unit an identity."""
        Zx = np.asarray(self.to_units(Z))
        _, D, DinvC, S = self.base._factors(u, Zx)
        blk, uc, gc = np.asarray(self._blk), np.asarray(self._ucols), np.asarray(self._gcols)
        G0 = self.umax * self.qu
        H = np.zeros((self.nb, self.q, self.q))
        H[:, np.arange(G0), np.arange(G0)] = 1.0  # the slots; a unit's own block replaces it
        H[:, G0:, G0:] = S  # S_b = A_b - sum C' D^-1 C (an identity on the padding)
        C = np.einsum("nqk,nkr->nqr", D, DinvC)  # (units, qu, r)
        CtDinvC = np.einsum("nqr,nqs->nrs", C, DinvC)
        for i in range(self.n_units):
            b = blk[i]
            H[b][np.ix_(uc[i], uc[i])] = D[i]
            H[b][np.ix_(uc[i], gc[i])] += C[i]
            H[b][np.ix_(gc[i], uc[i])] += C[i].T
            H[b][np.ix_(gc[i], gc[i])] += CtDinvC[i]
        return H


def view(obj) -> BlockView:
    return BlockView(obj)


class GroupEngine(Engine):
    """SAEM's pieces on a ``BlockView``: per entity as ``Engine``, with the MCMC of the
    module notes."""

    def __init__(self, V: BlockView):
        super().__init__(V)
        base, cond = V.base, V.base._cond
        self.V = V
        nu, qu = V.n_units, V.qu
        blk, gmask = V._blk, V._gmask
        G0 = V.umax * qu
        gpos = base._pos  # (units, r): each unit's groups' scores in its block

        def unit_terms(x, Zx):  # each unit's -2LL and the predictions
            preds = base._preds(cond._model_params(x, Zx))
            L = base._local(x, preds)[1]
            return jnp.where(jnp.isfinite(L), L, jnp.inf), preds

        uterms = jax.vmap(jax.vmap(unit_terms, in_axes=(None, 0)), in_axes=(0, 0))

        def ulocal(x, preds):
            L = base._local(x, preds)[1]
            return jnp.where(jnp.isfinite(L), L, jnp.inf)

        ulocal = jax.vmap(jax.vmap(ulocal, in_axes=(None, 0)), in_axes=(0, 0))

        def bsum(Lu):  # (..., units) -> (..., blocks)
            return jnp.zeros((*Lu.shape[:-1], V.nb)).at[..., blk].add(Lu)

        def gather(G):  # (..., blocks, rmax) -> (..., units, r)
            return G[..., blk[:, None], gpos]

        def sweep(X, Z, L, preds, scale, key, M, Lh):
            su, sg = scale
            Zx = V.to_units(Z)
            Zu, G = Zx[..., :qu], Z[..., G0:]
            Lu = ulocal(X, preds)
            Ru = jax.vmap(base._Ru)(X)
            Cu = jnp.linalg.cholesky(Ru)
            Ruinv = jnp.linalg.inv(Ru)

            def quad(Zu):
                return jnp.einsum("rcni,rij,rcnj->rcn", Zu, Ruinv, Zu)

            def unit_move(state, Zp, prior_change, key):
                Zu, G, Lu, preds = state
                Lp, pp = uterms(X, jnp.concatenate([Zp, gather(G)], axis=-1))
                ok = jnp.log(jax.random.uniform(key, Lu.shape)) < -(Lp - Lu) / 2 + prior_change
                ok = ok & jnp.isfinite(Lp)
                Zu = jnp.where(ok[..., None], Zp, Zu)
                Lu = jnp.where(ok, Lp, Lu)
                preds = tuple(
                    jnp.where(ok[..., None], a, b) for a, b in zip(pp, preds, strict=True)
                )
                return (Zu, G, Lu, preds), ok

            def group_move(state, Gp, prior_change, key):
                Zu, G, Lu, preds = state
                Lp, pp = uterms(X, jnp.concatenate([Zu, gather(Gp)], axis=-1))
                Lb, Lpb = bsum(Lu), bsum(Lp)
                d = -(Lpb - Lb) / 2 + prior_change
                ok = (jnp.log(jax.random.uniform(key, Lb.shape)) < d) & jnp.isfinite(Lpb)
                okU = ok[..., blk]
                G = jnp.where(ok[..., None], Gp, G)
                Lu = jnp.where(okU, Lp, Lu)
                preds = tuple(
                    jnp.where(okU[..., None], a, b) for a, b in zip(pp, preds, strict=True)
                )
                return (Zu, G, Lu, preds), ok

            state = (Zu, G, Lu, preds)
            keys = iter(jax.random.split(key, 96))
            for _ in range(KERNELS[0]):  # a unit's scores from the distribution between units
                e = jax.random.normal(next(keys), Zu.shape)
                state, _ = unit_move(state, jnp.einsum("rij,rcnj->rcni", Cu, e), 0.0, next(keys))
            for _ in range(GROUP_KERNELS[0]):  # the groups' scores from their distribution
                e = jax.random.normal(next(keys), G.shape) * gmask
                state, _ = group_move(state, e, 0.0, next(keys))
            for _ in range(KERNELS[1]):  # random walks: a unit's scores, an outermost group's
                e = jax.random.normal(next(keys), Zu.shape)
                Zp = state[0] + su[..., None] * jnp.einsum("rij,rcnj->rcni", Cu, e)
                state, ok = unit_move(state, Zp, -(quad(Zp) - quad(state[0])) / 2, next(keys))
                su = su * (1.0 + 0.4 * (ok - ACCEPT))
            for _ in range(GROUP_KERNELS[1]):
                e = jax.random.normal(next(keys), G.shape) * gmask
                Gc = state[1]
                Gp = Gc + sg[..., None] * e
                change = -(jnp.sum(Gp**2, -1) - jnp.sum(Gc**2, -1)) / 2
                state, ok = group_move(state, Gp, change, next(keys))
                sg = sg * (1.0 + 0.4 * (ok - ACCEPT))
            for _ in range(KERNELS[2]):  # one score of a unit at a time
                for k in range(qu):
                    e = jax.random.normal(next(keys), Zu.shape[:-1])
                    Zp = state[0].at[..., k].add(su * e)
                    state, _ = unit_move(state, Zp, -(quad(Zp) - quad(state[0])) / 2, next(keys))
            if KERNELS[3]:  # a unit's Laplace approximation given its groups' scores
                Zh, Gh = M
                LD, DinvC = Lh
                LDinv = jnp.linalg.inv(LD)
                for _ in range(KERNELS[3]):
                    dG = gather(state[1]) - gather(Gh)[:, None]
                    mean = Zh[:, None] - jnp.einsum("rnqk,rcnk->rcnq", DinvC, dG)

                    def log_q(Zu, mean=mean):
                        y = jnp.einsum("rnij,rcnj->rcni", LDinv, Zu - mean)
                        return -0.5 * jnp.sum(y**2, axis=-1)

                    e = jax.random.normal(next(keys), Zu.shape)
                    Zp = mean + jnp.einsum("rnij,rcnj->rcni", LD, e)
                    change = -(quad(Zp) - quad(state[0])) / 2 + log_q(state[0]) - log_q(Zp)
                    state, _ = unit_move(state, Zp, change, next(keys))
            Zu, G, Lu, preds = state
            Z = Z.at[..., blk[:, None], V._ucols].set(Zu).at[..., G0:].set(G)
            return Z, bsum(Lu), preds, (su, sg)

        self._gsweep = jax.jit(cond._tolerant(sweep, values=True))

        def laplace(X, Zu0, G0_, maxiter):
            def one(x, Zu0, G0_):
                Z, G, _, _, _ = base._modes_nested(x, Zu0, G0_, maxiter=maxiter)
                Rinv = jnp.linalg.inv(base._Ru(x))
                _, _, _, D, DinvC, _ = base._pieces(x, Z, G, Rinv, full=True)
                LD = jnp.linalg.cholesky(jnp.linalg.inv(D) + 1e-8 * jnp.eye(qu))
                ok = jnp.all(jnp.isfinite(LD), axis=(-1, -2)) & jnp.all(
                    jnp.isfinite(DinvC), (-1, -2)
                )
                LD = jnp.where(ok[:, None, None], LD, jnp.eye(qu))
                DinvC = jnp.where(ok[:, None, None], DinvC, 0.0)
                return (jnp.where(jnp.isfinite(Z), Z, 0.0), jnp.where(jnp.isfinite(G), G, 0.0),
                        LD, DinvC)  # fmt: skip

            return jax.vmap(one)(X, Zu0, G0_)

        self._glaplace = jax.jit(cond._tolerant(laplace))
        # the spreads at levels (their starts: fit_saem)
        self.level_idx = sorted({int(val) for _, _, _, _, kind, val in cond.group_spec
                                 if kind == "x"})  # fmt: skip
        # the parameter expansion of the M step (prior_step)
        self._nd = V.nb * V.rmax
        p = self.p

        def q_px(ue, S1, S2):
            D = self._shift_of(ue[p:])
            S2x = (S2 + S1[:, :, None] * D[:, None, :] + D[:, :, None] * S1[:, None, :]
                   + D[:, :, None] * D[:, None, :])  # fmt: skip
            return self.q_prior(ue[:p], S1 + D, S2x)

        from .saem import _newton

        idx = list(self.prior_idx) + list(range(p, p + self._nd))
        self._newton_px = jax.jit(jax.vmap(_newton(q_px, idx)))
        self.runs_per_sweep = (KERNELS[0] + KERNELS[1] + KERNELS[2] * qu + KERNELS[3]
                               + sum(GROUP_KERNELS))  # fmt: skip
        self._nu = self.n_units = nu

    def _shift_of(self, d):
        """The latent values' shift (entities, q) by d (entities x group positions): +d on a
        group, -d on its children."""
        V = self.V
        return jnp.einsum("bqr,br->bq", V._T, d.reshape(V.nb, V.rmax))

    def prior_step(self, U, S1, S2, Phi):
        """The M step with a parameter expansion (PX-EM; Liu, Rubin & Wu 1998): jointly with
        the population values, a shift d per group that moves its latent value by +d and its
        children's (its inner groups of the quantity, or its units) by -d. Every unit's
        value, so the data's likelihood, is unchanged; the complete data's likelihood is
        not, and its best d moves an offset the children carry into their group (or back),
        directions along which plain SAEM crawls (a study's effect against its sites', the
        typical value against the studies'). The statistics and the chains' latent values
        are shifted by the best d."""
        Ue = jnp.concatenate([jnp.asarray(U), jnp.zeros((U.shape[0], self._nd))], 1)
        Ue = self._newton_px(Ue, S1, S2)
        D = jax.vmap(self._shift_of)(Ue[:, self.p :])  # (r, entities, q)
        S2 = (S2 + S1[..., :, None] * D[..., None, :] + D[..., :, None] * S1[..., None, :]
              + D[..., :, None] * D[..., None, :])  # fmt: skip
        return Ue[:, : self.p], S1 + D, S2, Phi + D[:, None]

    def initial_scale(self, replicates, chains):
        return (jnp.full((replicates, chains, self._nu), 0.5),
                jnp.full((replicates, chains, self.V.nb), 0.5))  # fmt: skip

    def to_units(self, Z):
        return np.asarray(self.V.to_units(Z))

    def sweep(self, X, Z, L, preds, scale, key, M, Lh):
        self.runs += self.runs_per_sweep
        return self._gsweep(X, Z, L, preds, scale, key, M, Lh, tol=self.cond._tol0)

    def laplace(self, X, Z0, quick=False):
        """Each replicate's modes (the units', the groups') from Z0 (the entities' scores, or
        the last modes) and each unit's Laplace factors given its groups' scores."""
        if isinstance(Z0, tuple):
            Zu0, G0 = Z0
        else:
            Zx = self.V.to_units(Z0)
            Zu0, G0 = Zx[..., : self.V.qu], jnp.asarray(Z0)[..., self.V.umax * self.V.qu :]
        steps = jnp.asarray(PROPOSAL_STEPS if quick else INNER_MAXITER)
        Z, G, LD, DinvC = self._glaplace(X, Zu0, G0, steps, tol=self.cond._tol0)
        return (Z, G), (LD, DinvC)


__all__ = ["BlockView", "GroupEngine", "view"]
