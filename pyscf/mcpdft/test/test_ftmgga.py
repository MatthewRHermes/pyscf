#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
'''Unit tests specific to fully-translated meta-GGA on-top functionals:

1. Single-determinant limit: the fully-translated spin densities,
   gradients, and kinetic energy densities are exact for a single
   determinant wherever zeta is not smoothed (R < R0).
2. The Jacobian of the translation (ftransfnal.jT_op) against finite
   differences of ftransfnal.get_rho_translated.
3. The chain rule through the input sanitization of libxc
   (tfnal_derivs._libxc_mgga_chain_rule) against finite differences of the
   libxc energy.
4. The 2-body effective integrals have only the 8-fold permutation
   symmetry of ordinary ERIs, (pq|rs) != (ps|rq), for ftMGGAs, and the
   full 24-fold symmetry for tMGGAs.
5. The von Weizsaecker clamp (ftransfnal.vw_clamp): partial derivatives
   against finite differences, both vW bounds and the sum rule
   tau_a + tau_b = tau on a real density, and (via 1. and 2.) the
   single-determinant limit and the Jacobian with the clamp switched on.
6. The vW raise of tau (ftransfnal.vw_rw): partial derivatives against
   finite differences, its rw = 0 and rw = inf limits, and (via 1. and 2.)
   the single-determinant limit and the Jacobian with it switched on.
7. The absolute requirements on the ftMGGA translation, with the clamp
   and raise on:
     #1 0 <= zeta <= 1;
     #2 single-determinant limit (tested by 1.);
     #3 dropping all derivatives of zeta recovers tMGGA;
     #4 tau_rho = tau_Pi = 0 recovers ftGGA (the GGA ingredients are those
        of ftGGA);
     #5 the translation is at least twice smoothly differentiable (tested
        by 2. and 6.);
     #6 both vW bounds hold everywhere, including where Sigma <= 0, so that
        libxc does not clip the translated densities.
'''

import numpy as np
import warnings
from pyscf import gto, scf, lib, dft
from pyscf import mcpdft
from pyscf.mcpdft import _dms, tfnal_derivs
from pyscf.mcpdft.otpd import get_ontop_pair_density
import unittest


def setUpModule():
    global lih, lih_trip
    lih = scf.RHF(gto.M(atom='Li 0 0 0; H 1.6 0 0', basis='6-31g',
                        output='/dev/null', verbose=0)).run()
    lih_trip = scf.ROHF(gto.M(atom='Li 0 0 0; H 1.6 0 0', basis='6-31g',
                              spin=2, output='/dev/null', verbose=0)).run()


def tearDownModule():
    global lih, lih_trip
    lih.mol.stdout.close()
    lih_trip.mol.stdout.close()
    del lih, lih_trip


def get_dens(mc):
    '''Spin densities and on-top pair density on mc's grid in the layout of
    otfnal.energy_ot'''
    ot = mc.otfnal
    ncas, nelecas = mc.ncas, mc.nelecas
    casdm1s = np.asarray(mc.fcisolver.make_rdm1s(mc.ci, ncas, nelecas))
    casdm2 = mc.fcisolver.make_rdm2(mc.ci, ncas, nelecas)
    cascm2 = _dms.dm2_cumulant(casdm2, casdm1s)
    dm1s = _dms.casdm1s_to_dm1s(mc, casdm1s)
    mo_cas = mc.mo_coeff[:, mc.ncore:mc.ncore + ncas]
    ni = ot._numint
    if ot.grids.coords is None: ot.grids.build()
    ao = ni.eval_ao(mc.mol, ot.grids.coords, deriv=1)
    rho = np.asarray([ni.eval_rho(mc.mol, ao, dm, xctype='MGGA',
                                  with_lapl=False) for dm in dm1s])
    Pi = get_ontop_pair_density(ot, rho, ao, cascm2, mo_cas, deriv=2,
                                with_lapl=False)
    return rho, Pi


class KnownValues(unittest.TestCase):

    def setUp(self):
        warnings.simplefilter('ignore', mcpdft.otfnal.FtMGGAPrototypeWarning)

    def test_single_det_limit(self):
        # CAS(2,2) (2,0) on top of a closed-shell core is one determinant.
        # Its beta density comes from one orbital, so it sits exactly on the
        # vW bound everywhere: the clamp must leave it alone below R0.
        mc = mcpdft.CASCI(lih_trip, 'ftM06L', 2, (2, 0), grids_level=2)
        mc.run()
        ot = mc.otfnal
        rho, Pi = get_dens(mc)
        rho_tot = rho.sum(0)
        R = ot.get_ratio(Pi[:4], rho_tot[:4] / 2)[0]
        idx = (R < ot.R0 - 0.05) & (rho_tot[0] > 1e-4)
        self.assertGreater(np.count_nonzero(idx), 1000)
        # (vw_clamp, vw_rw, vw_eps_min, vw_eta, tol): exact in the limit
        # eps_min, eta -> 0 (requirement #2), and within O(eps_min, eta) of
        # exact at the defaults (1e-8), which are formally smooth.
        for clamp, rw, eps_min, eta, tol in (
                (False, None, 0, 0, 1e-8), (True, None, 0, 0, 1e-8),
                (True, 1.0, 0, 0, 1e-8), (True, 10.0, 0, 0, 1e-8),
                (True, None, 1e-8, 1e-8, 1e-6), (True, 1.0, 1e-8, 1e-8, 1e-6)):
            ot.vw_clamp, ot.vw_rw, ot.vw_eps_min, ot.vw_eta = (clamp, rw,
                                                                eps_min, eta)
            rho_t = ot.get_rho_translated(Pi, rho)
            for row, lbl in enumerate(('rho', 'rho_x', 'rho_y', 'rho_z',
                                       'tau')):
                with self.subTest(vw_clamp=clamp, vw_rw=rw, eps_min=eps_min,
                                  row=lbl):
                    err = np.abs(rho_t[:, row, idx] - rho[:, row, idx])
                    scale = 1 + np.abs(rho[:, row, idx])
                    self.assertLess((err / scale).max(), tol)

    def test_jT_op(self):
        mc = mcpdft.CASSCF(lih_trip, 'ftM06L', 4, (3, 1), grids_level=1)
        mc.run()
        ot = mc.otfnal
        rho, Pi = get_dens(mc)
        # Without, and with, the vW clamp. Wide shoulders (eps_max = 0.5)
        # so that many points are on them.
        # With the clamp, the hard clip below R0 has kinks, and near
        # zeta = 1 (R ~ 0) the translated tau is so sensitive to the
        # densities that a step floor of 1e-4 is far too large; so use
        # purely relative steps, and expect fewer testable points. Below R0
        # the residual finite-difference error near those kinks reaches
        # ~1e-4, and so does it on the ramp R0 <= R < R0 + vw_delta, where
        # the shoulders are narrow and the clamp is stiff; so the tolerance
        # is looser there. For R >= R0 + vw_delta it is the same as without.
        # With the raise, eps_min and eta are widened so that the smooth
        # maximum and the shoulders below R0 are resolved by the steps
        # (the upper shoulder width eps (1 - zeta) / 2 still makes the clamp
        # stiff near zeta = 1, where the finite differences do not converge
        # and are excluded).
        for clamp, rw, min_frac, step_floor, abs_tol, loose_tol in (
                (False, None, 0.5, 1e-4, 1e-8, 1e-4),
                (True, None, 0.15, 1e-12, 1e-6, 1e-3),
                (True, 1.0, 0.15, 1e-12, 1e-6, 1e-3),
                (True, 10.0, 0.15, 1e-12, 1e-6, 1e-3)):
            ot.vw_clamp, ot.vw_eps_max, ot.vw_delta = clamp, 0.5, 0.1
            ot.vw_rw = rw
            ot.vw_eps_min, ot.vw_eta = (0.0, 0.0) if rw is None else (0.3,
                                                                      0.1)
            with self.subTest(vw_clamp=clamp, vw_rw=rw):
                self._check_jT_op(ot, rho, Pi, min_frac, step_floor, abs_tol,
                                  loose_tol,
                                  zeta_margin=(0 if rw is None else 1e-3))
        ot.vw_rw, ot.vw_eps_min, ot.vw_eta = None, 0.0, 0.0
        ot.vw_clamp = False
        tau_free = ot.get_rho_translated(Pi, rho)[:, 4]
        ot.vw_clamp = True
        tau_clamp = ot.get_rho_translated(Pi, rho)[:, 4]
        self.assertGreater(np.count_nonzero(
            np.abs(tau_clamp - tau_free) > 1e-6 * np.abs(tau_free)), 1000)

    def _check_jT_op(self, ot, rho, Pi, min_frac, step_floor, abs_tol,
                     loose_tol, zeta_margin=0):
        # zeta_margin: exclude points with 1 - zeta < zeta_margin, where the
        # shoulders of the clamp (if eps_min > 0) are too narrow for the steps
        rho_tot = rho.sum(0)
        R = ot.get_ratio(Pi[:4], rho_tot[:4] / 2)[0]
        zeta = ot.get_zeta(R, fn_deriv=0)[0]
        R_tight = ot.R0 + (ot.vw_delta if ot.vw_clamp else 0)
        tol = np.where(R >= R_tight, 1e-4, loose_tol)
        ngrid = rho.shape[-1]
        rng = np.random.default_rng(0)
        x = [rng.standard_normal(ngrid) for i in range(7)]
        vr, vP = tfnal_derivs._unpack_sigma_vector(ot.jT_op(x, rho, Pi),
            deriv1=rho_tot[1:4], deriv2=Pi[1:4])
        def xdot(rho_t, absval=False):
            vals = [rho_t[0, 0], rho_t[1, 0],
                    (rho_t[0, 1:4] * rho_t[0, 1:4]).sum(0),
                    (rho_t[0, 1:4] * rho_t[1, 1:4]).sum(0),
                    (rho_t[1, 1:4] * rho_t[1, 1:4]).sum(0),
                    rho_t[0, 4], rho_t[1, 4]]
            if absval:
                return sum(np.abs(xi * v) for xi, v in zip(x, vals))
            return sum(xi * v for xi, v in zip(x, vals))
        # Only test value and kinetic rows; gradient rows have ~0 components
        # where finite differences are uninformative
        for kind, row in (('rho', 0), ('rho', 4), ('Pi', 0), ('Pi', 4)):
            base = rho_tot[row] if kind == 'rho' else Pi[row]
            num = []
            rho_t0 = ot.get_rho_translated(Pi, rho)
            f0, f0_abs = xdot(rho_t0), xdot(rho_t0, absval=True)
            for h in (1e-5, 1e-6):
                d = h * np.maximum(np.abs(base), step_floor)
                r1, r2, P1, P2 = rho.copy(), rho.copy(), Pi.copy(), Pi.copy()
                if kind == 'rho':
                    r1[:, row] += d / 2
                    r2[:, row] -= d / 2
                else:
                    P1[row] += d
                    P2[row] -= d
                fp = xdot(ot.get_rho_translated(P1, r1))
                fm = xdot(ot.get_rho_translated(P2, r2))
                num.append((fp - fm) / (2 * d))
            fwd, bwd = (fp - f0) / d, (f0 - fm) / d
            ana = (vr if kind == 'rho' else vP)[row]
            # Roundoff floor of the central difference with the smaller step,
            # which is added to the allowed error: where the step barely
            # changes the result (e.g., near zeta = 1, where tau_R~ ~ tau_Pi
            # / rho^2 with tiny tau_Pi and the clamp is nearly saturated),
            # fp - fm is resolved only to a few ulps of f.
            noise = 10 * np.finfo(float).eps * f0_abs / d
            scale = np.maximum(np.abs(ana), np.abs(num[1])) + abs_tol
            kink_scale = np.maximum(np.abs(fwd), np.abs(bwd)) + abs_tol
            # Exclude points where the finite difference is not converged
            # (i.e., the step crosses R0, R1, or a 1e-15 density cutoff), or
            # where the step crosses a kink, at which the central difference
            # converges to the mean of the one-sided slopes (e.g., the hard
            # clip of the vW clamp at one-orbital spin densities)
            idx = ((rho_tot[0] > 1e-6) & (1 - zeta >= zeta_margin)
                   & (np.abs(num[0] - num[1]) < 1e-4 * scale + noise)
                   & (np.abs(fwd - bwd) < 1e-4 * kink_scale + 2 * noise))
            err = np.maximum(np.abs(num[1] - ana) - noise, 0)
            rel = err[idx] / scale[idx] / tol[idx]
            with self.subTest(kind=kind, row=row):
                self.assertGreater(np.count_nonzero(idx),
                                   min_frac * rho.shape[-1])
                self.assertLess(rel.max(), 1)

    def test_libxc_chain_rule(self):
        rng = np.random.default_rng(2)
        ngrid = 200
        rho_t = np.empty((2, 5, ngrid))
        rho_t[:, 0] = rng.uniform(0.05, 0.5, (2, ngrid))
        rho_t[:, 1:4] = rng.uniform(-0.3, 0.3, (2, 3, ngrid))
        sigma = (rho_t[:, 1:4] ** 2).sum(1)
        # tau between 0.5 tau_W and 2 tau_W: about half capped
        rho_t[:, 4] = rng.uniform(0.5, 2, (2, ngrid)) * sigma / (8 * rho_t[:, 0])
        def energy(r):
            exc = dft.libxc.eval_xc('M06L', (r[0], r[1]), spin=1, deriv=0)[0]
            return exc * r[:, 0].sum(0)
        vxc = dft.libxc.eval_xc('M06L', (rho_t[0], rho_t[1]), spin=1,
                                deriv=1)[1]
        vxc = list(vxc[0].T) + list(vxc[1].T) + list(vxc[3].T)
        vxc, ncap = tfnal_derivs._libxc_mgga_chain_rule(rho_t, vxc)
        self.assertGreater(ncap, 100)
        # d/d rho_s, d/d tau_s, and d/d (rho_s)_x
        for s in range(2):
            for row in (0, 1, 4):
                h = 1e-6
                r1, r2 = rho_t.copy(), rho_t.copy()
                r1[s, row] += h
                r2[s, row] -= h
                num = (energy(r1) - energy(r2)) / (2 * h)
                if row == 0: ana = vxc[s]
                elif row == 4: ana = vxc[5 + s]
                else:
                    ana = (2 * vxc[2 * (s + 1)] * rho_t[s, row]
                           + vxc[3] * rho_t[1 - s, row])
                with self.subTest(spin=s, row=row):
                    self.assertLess(np.abs(num - ana).max(), 1e-5)

    def test_tau_floor_chain_rule(self):
        rng = np.random.default_rng(3)
        ngrid = 200
        rho_t = np.empty((2, 5, ngrid))
        rho_t[:, 0] = rng.uniform(0.05, 0.5, (2, ngrid))
        rho_t[:, 1:4] = rng.uniform(-0.3, 0.3, (2, 3, ngrid))
        sigma = (rho_t[:, 1:4] ** 2).sum(1)
        rho_t[:, 4] = rng.uniform(-0.5, 2, (2, ngrid)) * sigma / (8 * rho_t[:, 0])
        def energy(r):
            r = tfnal_derivs._apply_tau_floor(r, 'vW')[0]
            exc = dft.libxc.eval_xc('M06L', (r[0], r[1]), spin=1, deriv=0)[0]
            return exc * r[:, 0].sum(0)
        r_fl, floored = tfnal_derivs._apply_tau_floor(rho_t, 'vW')
        self.assertGreater(np.count_nonzero(floored), 100)
        vxc = dft.libxc.eval_xc('M06L', (r_fl[0], r_fl[1]), spin=1, deriv=1)[1]
        vxc = list(vxc[0].T) + list(vxc[1].T) + list(vxc[3].T)
        vxc = tfnal_derivs._libxc_mgga_chain_rule(r_fl, vxc)[0]
        vxc = tfnal_derivs._tau_floor_chain_rule(r_fl, vxc, floored)
        for s in range(2):
            for row in (0, 1, 4):
                h = 1e-6
                r1, r2 = rho_t.copy(), rho_t.copy()
                r1[s, row] += h
                r2[s, row] -= h
                num = (energy(r1) - energy(r2)) / (2 * h)
                if row == 0: ana = vxc[s]
                elif row == 4: ana = vxc[5 + s]
                else:
                    ana = (2 * vxc[2 * (s + 1)] * rho_t[s, row]
                           + vxc[3] * rho_t[1 - s, row])
                with self.subTest(spin=s, row=row):
                    self.assertLess(np.abs(num - ana).max(), 1e-5)

    def test_vw_clamp_partials(self):
        # Random inputs, wide shoulders, and large |tau_R~| so that the
        # clamp is active (hard and soft) at many points
        ot = mcpdft.otfnal.get_transfnal(lih.mol, 'ftM06L')
        v = self._random_slack_inputs(ot, R=(0.6, 1.2))
        kw = dict(eps_max=0.5, delta=0.1, R0=ot.R0)
        def f(v, deriv=False):
            return tfnal_derivs._vw_clamp_slacks(*(v[k] for k in
                tfnal_derivs._VW_SLACK_VARS), deriv=deriv, **kw)
        sa_t, sb_t, skipped, dsa, dsb = f(v, deriv=True)
        self.assertGreater(np.count_nonzero(np.abs(sa_t - v['sa']) > 1e-8),
                           1000)
        for i, key in enumerate(tfnal_derivs._VW_SLACK_VARS):
            for out, d in ((0, dsa[i]), (1, dsb[i])):
                num = []
                for h in (1e-5, 1e-6):
                    p, m = dict(v), dict(v)
                    p[key] = v[key] + h
                    m[key] = v[key] - h
                    num.append((f(p)[out] - f(m)[out]) / (2 * h))
                # exclude steps across a kink of the hard clip (R < R0)
                conv = (np.abs(num[0] - num[1]) < 1e-5 * (1 + np.abs(num[1])))
                conv &= ~skipped
                err = np.abs(num[1] - d)[conv] / (1 + np.abs(d[conv]))
                with self.subTest(var=key, out=out):
                    self.assertGreater(np.count_nonzero(conv), 0.9 * len(conv))
                    self.assertLess(err.max(), 1e-6)

    def test_vw_clamp_tau_partials(self):
        # Chain rule from the translated spin densities to the slacks
        ot = mcpdft.otfnal.get_transfnal(lih.mol, 'ftM06L')
        rng = np.random.default_rng(6)
        n = 4000
        rho_t = np.empty((2, 5, n))
        rho_t[:, 0] = rng.uniform(0.05, 1, (2, n))
        rho_t[:, 1:4] = rng.uniform(-0.3, 0.3, (2, 3, n))
        sigma = (rho_t[:, 1:4] ** 2).sum(1)
        rho_t[:, 4] = rng.uniform(0.2, 2, (2, n)) * sigma / (8 * rho_t[:, 0])
        R = rng.uniform(0.6, 1.2, n)
        kw = dict(eps_max=0.5, delta=0.1, R0=ot.R0, rw=1.0, eps_min=1e-2,
                  eta=1e-2)
        tau_t, skipped, d = tfnal_derivs._vw_clamp_tau(rho_t, R, deriv=True,
                                                       **kw)
        self.assertGreater(np.count_nonzero(
            np.abs(tau_t - rho_t[:, 4]) > 1e-8), 1000)
        # (rho_a, rho_b, sigma_aa, sigma_bb, tau_a, tau_b, R) as functions of
        # (rho_t, R); sigma_ss is varied through the x component of the
        # gradient of spin s
        def f(rho_t, R):
            return tfnal_derivs._vw_clamp_tau(rho_t, R, **kw)[0]
        for i, key in enumerate(tfnal_derivs._VW_SPIN_VARS):
            num = []
            for h in (1e-6, 1e-7):
                rp, rm, Rp, Rm = rho_t.copy(), rho_t.copy(), R.copy(), R.copy()
                if key == 'R':
                    Rp += h
                    Rm -= h
                    dx = h
                elif key.startswith('sigma'):
                    s = 'ab'.index(key[-1])
                    rp[s, 1] += h
                    rm[s, 1] -= h
                    dx = 2 * h * rho_t[s, 1]   # d sigma_ss / d (rho_s)_x
                else:
                    s = 'ab'.index(key[-1])
                    row = 0 if key.startswith('rho') else 4
                    rp[s, row] += h
                    rm[s, row] -= h
                    dx = h
                num.append((f(rp, Rp) - f(rm, Rm)) / (2 * dx))
            conv = (np.abs(num[0] - num[1]) < 1e-4 * (1 + np.abs(num[1])))
            conv &= ~skipped
            err = np.abs(num[1] - d[:, i])[conv] / (1 + np.abs(d[:, i][conv]))
            with self.subTest(var=key):
                self.assertGreater(np.count_nonzero(conv), 0.9 * conv.size)
                self.assertLess(err.max(), 1e-5)

    def test_vw_clamp_bounds(self):
        mc = mcpdft.CASSCF(lih_trip, 'ftM06L', 4, (3, 1), grids_level=1)
        mc.run()
        ot = mc.otfnal
        rho, Pi = get_dens(mc)
        tau = rho.sum(0)[4]
        def violations(rho_t):
            sigma = (rho_t[:, 1:4] ** 2).sum(1)
            ok = rho_t[:, 0] > 1e-10
            slack = np.zeros_like(sigma)
            slack[ok] = rho_t[:, 4][ok] - sigma[ok] / (8 * rho_t[:, 0][ok])
            # the hard clip lets w exceed [0,1] by clip_tol = 1e-8, i.e.,
            # the bound may be violated by 1e-8 Sigma <= 1e-8 tau
            tol = 1e-7 * np.abs(tau) + 1e-14
            return np.count_nonzero(slack < -tol, axis=1)
        ot.vw_rw = None  # clamp alone (keeps tau_a + tau_b = tau)
        for clamp in (False, True):
            ot.vw_clamp = clamp
            rho_t = ot.get_rho_translated(Pi, rho)
            nviol = violations(rho_t)
            with self.subTest(vw_clamp=clamp, check='vW'):
                if clamp:
                    self.assertEqual(nviol.sum(), 0)
                else:  # otherwise the test is not testing anything
                    self.assertGreater(nviol.sum(), 1000)
            with self.subTest(vw_clamp=clamp, check='sum rule'):
                err = np.abs(rho_t[:, 4].sum(0) - rho.sum(0)[4]).max()
                self.assertLess(err, 1e-12)

    def _random_slack_inputs(self, ot, n=4000, seed=1, R=(0.0, 1.2)):
        '''Random inputs of tfnal_derivs._vw_clamp_slacks, made from random
        (rho, R, |rho'|^2, |R'|^2, tau, tau_R~) so that their distribution
        resembles that of real translated densities (see the section "vW
        enforcement on the translated spin kinetic energy densities" in
        tfnal_derivs.py)'''
        rng = np.random.default_rng(seed)
        r = rng.uniform(0.05, 1, n)
        RR = rng.uniform(R[0], R[1], n)
        srr = rng.uniform(0, 0.3, n)
        sRR = rng.uniform(0, 2, n)
        tau = rng.uniform(0.2, 2, n)
        tau_Rt = rng.normal(0, 3, n)
        z = ot.get_zeta(RR, fn_deriv=2)
        tau_zeta = z[1] * tau_Rt + z[2] * sRR / 8
        szz = z[1] * z[1] * sRR
        T = tau - srr / (8 * r)
        zz = z[0]
        sa = (r * tau_zeta + (1 + zz) * T - r * szz / (8 * (1 + zz))) / 2
        sb = (-r * tau_zeta + (1 - zz) * T - r * szz / (8 * (1 - zz))) / 2
        return dict(sa=sa, sb=sb, zeta=zz, R=RR, tau=tau)

    def test_vw_raise_partials(self):
        ot = mcpdft.otfnal.get_transfnal(lih.mol, 'ftM06L')
        v = self._random_slack_inputs(ot)
        for rw, tol in ((0.0, 1e-5), (1.0, 1e-5), (10.0, 1e-5),
                        (np.inf, 1e-3)):
            kw = dict(eps_max=0.5, delta=0.1, R0=ot.R0, eps_min=1e-2, rw=rw,
                      eta=1e-2)
            def f(v, deriv=False):
                return tfnal_derivs._vw_clamp_slacks(*(v[k] for k in
                    tfnal_derivs._VW_SLACK_VARS), deriv=deriv, **kw)
            sa_t, sb_t, skipped, dsa, dsb = f(v, deriv=True)
            self.assertEqual(np.count_nonzero(skipped), 0)
            # rw = 0 raises only where Sigma < 0 (+ eta)
            self.assertGreater(np.count_nonzero(
                sa_t + sb_t > v['sa'] + v['sb']), 100)
            for i, key in enumerate(tfnal_derivs._VW_SLACK_VARS):
                for out, d in ((0, dsa[i]), (1, dsb[i])):
                    num = []
                    for h in (1e-6, 1e-7):
                        p, m = dict(v), dict(v)
                        p[key] = v[key] + h
                        m[key] = v[key] - h
                        num.append((f(p)[out] - f(m)[out]) / (2 * h))
                    conv = (np.abs(num[0] - num[1])
                            < 1e-4 * (1 + np.abs(num[1])))
                    err = np.abs(num[1] - d)[conv] / (1 + np.abs(d[conv]))
                    with self.subTest(rw=rw, var=key, out=out):
                        self.assertGreater(np.count_nonzero(conv),
                                           0.99 * len(conv))
                        self.assertLess(err.max(), tol)

    def test_vw_raise_limits(self):
        # Hard versions (eps = eta = 0): rw = 0 raises tau by exactly
        # max(0, -Sigma), rw = inf by exactly the amount that makes both
        # slacks nonnegative with tau_zeta^ft kept. With a tiny margin eta
        # (at eta = 0, rw = 0 lands on Sigma~ = 0, where the clamp is
        # undefined) any rw then satisfies both vW bounds, and rw = inf
        # keeps tau_zeta^ft (and so tau_Pi).
        ot = mcpdft.otfnal.get_transfnal(lih.mol, 'ftM06L')
        v = self._random_slack_inputs(ot, seed=4)
        sa, sb, z, tau = v['sa'], v['sb'], v['zeta'], v['tau']
        self.assertGreater(np.count_nonzero(sa + sb < 0), 100)
        self.assertGreater(np.count_nonzero(np.minimum(sa, sb) < 0), 1000)
        # (where both slacks are negative, rw = inf adds the two face
        # shares; see _vw_raise)
        expect = {0.0: np.maximum(0, -(sa + sb)),
                  np.inf: np.maximum(-(sa + sb),
                                     2 * np.maximum(-sa, 0) / (1 + z)
                                     + 2 * np.maximum(-sb, 0) / (1 - z))}
        for rw in (0.0, 0.1, 1.0, 10.0, np.inf):
            dT = tfnal_derivs._vw_raise(sa, sb, z, tau, rw, 0.0)[0]
            if rw in expect:
                with self.subTest(rw=rw, check='raise'):
                    err = np.abs(dT - expect[rw]) / (1 + expect[rw])
                    self.assertLess(err.max(), 1e-10)
            sa1, sb1, skipped = tfnal_derivs._vw_clamp_slacks(sa, sb, z,
                v['R'], tau, eps_max=0.0, delta=0.05, R0=ot.R0, rw=rw,
                eta=1e-10, eps_min=0.0)
            ok = ~skipped
            with self.subTest(rw=rw, check='vW'):
                self.assertGreater(np.count_nonzero(ok), 0.99 * len(ok))
                self.assertGreater(np.minimum(sa1, sb1)[ok].min(),
                                   -1e-7 * tau[ok].max())
            if np.isinf(rw):
                # tau_zeta kept <=> Delta = (1+zeta) Sigma / 2 - s_a kept
                with self.subTest(rw=rw, check='tau_Pi kept'):
                    D0 = (1 + z) * (sa + sb) / 2 - sa
                    D1 = (1 + z) * (sa1 + sb1) / 2 - sa1
                    err = np.abs(D1 - D0)[ok] / (1 + np.abs(D0[ok]))
                    self.assertLess(err.max(), 1e-6)

    def test_absolute_requirements(self):
        # Requirement numbers refer to item 7. of the module docstring
        # The singlet LiH CAS(2,2) density has many points with Sigma <= 0
        # (one-orbital-dominated, below R0); the (3,1) density has none.
        for mf, ncas, nelecas in ((lih, 2, 2), (lih_trip, 4, (3, 1))):
            mc = mcpdft.CASSCF(mf, 'ftM06L', ncas, nelecas, grids_level=1)
            mc.run()
            with self.subTest(nelecas=nelecas):
                self._check_requirements(mc, expect_skip=(nelecas == 2))

    def _check_requirements(self, mc, expect_skip):
        ot = mc.otfnal
        rho, Pi = get_dens(mc)
        tau = rho.sum(0)[4]
        with self.subTest(req=1):
            z = ot.get_zeta(np.linspace(0, 2, 2001), fn_deriv=0)[0]
            self.assertGreaterEqual(z.min(), 0)
            self.assertLessEqual(z.max(), 1)
        # #4: compare with the ftGGA translation of the same densities
        ot_gga = mcpdft.otfnal.get_transfnal(mc.mol, 'ftPBE')
        rho_gga = ot_gga.get_rho_translated(Pi[:4], rho[:, :4])
        # without the raise, Sigma <= 0 points are left in violation
        ot.vw_clamp, ot.vw_rw = True, None
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always',
                                  mcpdft.otfnal.FtMGGAPrototypeWarning)
            ot.get_rho_translated(Pi, rho)
        nskip_before = sum('skipped' in str(x.message) for x in w)
        for rw in (0.0, 1.0, 10.0):
            ot.vw_clamp, ot.vw_rw = True, rw
            ot.vw_eps_min, ot.vw_eta = 1e-8, 1e-8
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always',
                                      mcpdft.otfnal.FtMGGAPrototypeWarning)
                rho_t = ot.get_rho_translated(Pi, rho)
            with self.subTest(req=4, rw=rw):
                self.assertLess(np.abs(rho_t[:, :4] - rho_gga).max(), 1e-12)
            with self.subTest(req=6, rw=rw, check='no skipped points'):
                self.assertFalse(any('skipped' in str(x.message) for x in w))
            with self.subTest(req=6, rw=rw, check='vW'):
                sigma = (rho_t[:, 1:4] ** 2).sum(1)
                ok = rho_t[:, 0] > 1e-10
                slack = np.zeros_like(sigma)
                slack[ok] = rho_t[:, 4][ok] - sigma[ok] / (8 * rho_t[:, 0][ok])
                self.assertGreater(slack.min(), -1e-7 * np.abs(tau).max())
            with self.subTest(req=6, rw=rw, check='tau~ >= tau'):
                self.assertGreater((rho_t[:, 4].sum(0) - tau).min(), -1e-12)
        with self.subTest(req=6, check='Sigma <= 0 occurs here'):
            if expect_skip:
                self.assertGreater(nskip_before, 0)
            else:
                self.assertEqual(nskip_before, 0)
        # #3: without derivatives of zeta (sigma_zeta,zeta = tau_zeta = 0),
        # the slacks are shared out as in tMGGA, s_s = (1 +- zeta) Sigma / 2;
        # with Sigma > 0, the clamp and raise leave them alone
        v = self._random_slack_inputs(ot, seed=5)
        Sig = 0.01 + np.abs(v['sa'] + v['sb'])
        v['sa'], v['sb'] = (1 + v['zeta']) * Sig / 2, (1 - v['zeta']) * Sig / 2
        for rw in (None, 0.0, 1.0, np.inf):
            sa1, sb1, skipped = tfnal_derivs._vw_clamp_slacks(*(v[k] for k in
                tfnal_derivs._VW_SLACK_VARS), **dict(ot._vw_clamp_params(),
                                                       rw=rw))
            with self.subTest(req=3, rw=rw):
                self.assertLess(np.abs(sa1 - v['sa']).max(), 1e-14)
                self.assertLess(np.abs(sb1 - v['sb']).max(), 1e-14)
        ot.vw_clamp, ot.vw_rw = False, None

    def test_eff_2body_symmetry(self):
        for fnal, asym, rw in (('tM06L', False, None), ('ftM06L', True, None),
                               ('ftM06L', True, 1.0)):
            mc = mcpdft.CASSCF(lih, fnal, 2, 2, grids_level=1)
            if rw is not None:
                mc.otfnal.vw_clamp, mc.otfnal.vw_rw = True, rw
            mc.run()
            veff2 = mc.get_pdft_veff(jk_pc=True)[1]
            ncore, ncas = mc.ncore, mc.ncas
            nocc = ncore + ncas
            papa = veff2.papa
            ppaa = veff2.ppaa
            aaaa = papa[ncore:nocc, :, ncore:nocc, :]
            # 8-fold symmetry always holds
            with self.subTest(fnal=fnal, rw=rw, sym='8-fold'):
                self.assertAlmostEqual(lib.fp(aaaa),
                    lib.fp(aaaa.transpose(1, 0, 2, 3)), 9)
                self.assertAlmostEqual(lib.fp(aaaa),
                    lib.fp(aaaa.transpose(2, 3, 0, 1)), 9)
            # (pq|rs) = (ps|rq) only for tMGGA
            d_aaaa = np.abs(aaaa - aaaa.transpose(0, 3, 2, 1)).max()
            d_ppaa = np.abs(ppaa - papa.transpose(0, 2, 1, 3)).max()
            d_k = np.abs(veff2.k_pc - veff2.j_pc).max()
            with self.subTest(fnal=fnal, rw=rw, sym='exchange'):
                if asym:
                    self.assertGreater(d_aaaa, 1e-3)
                    self.assertGreater(d_ppaa, 1e-3)
                    self.assertGreater(d_k, 1e-5)
                else:
                    self.assertLess(d_aaaa, 1e-10)
                    self.assertLess(d_ppaa, 1e-10)
                    self.assertLess(d_k, 1e-10)

    def test_no_laplacian(self):
        with self.assertRaises(NotImplementedError):
            mcpdft.otfnal.get_transfnal(lih.mol, 'ftMGGA_X_BR89,')

    def test_no_hessian(self):
        mc = mcpdft.CASSCF(lih, 'ftM06L', 2, 2, grids_level=1).run()
        rho, Pi = get_dens(mc)
        with self.assertRaises(NotImplementedError):
            mc.otfnal.eval_ot(rho, Pi, dderiv=2)


if __name__ == "__main__":
    print("Full Tests for fully-translated meta-GGA on-top functionals")
    unittest.main()
