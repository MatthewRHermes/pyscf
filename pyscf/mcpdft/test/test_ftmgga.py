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
        for clamp in (False, True):
            ot.vw_clamp = clamp
            rho_t = ot.get_rho_translated(Pi, rho)
            for row, lbl in enumerate(('rho', 'rho_x', 'rho_y', 'rho_z',
                                       'tau')):
                with self.subTest(vw_clamp=clamp, row=lbl):
                    err = np.abs(rho_t[:, row, idx] - rho[:, row, idx]).max()
                    self.assertLess(err, 1e-8)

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
        for clamp, min_frac, step_floor, abs_tol, loose_tol in (
                (False, 0.5, 1e-4, 1e-8, 1e-4),
                (True, 0.15, 1e-12, 1e-6, 1e-3)):
            ot.vw_clamp, ot.vw_eps_max, ot.vw_delta = clamp, 0.5, 0.1
            with self.subTest(vw_clamp=clamp):
                self._check_jT_op(ot, rho, Pi, min_frac, step_floor, abs_tol,
                                  loose_tol)
        ot.vw_clamp = False
        tau_free = ot.get_rho_translated(Pi, rho)[:, 4]
        ot.vw_clamp = True
        tau_clamp = ot.get_rho_translated(Pi, rho)[:, 4]
        self.assertGreater(np.count_nonzero(
            np.abs(tau_clamp - tau_free) > 1e-6 * np.abs(tau_free)), 1000)

    def _check_jT_op(self, ot, rho, Pi, min_frac, step_floor, abs_tol,
                     loose_tol):
        rho_tot = rho.sum(0)
        R = ot.get_ratio(Pi[:4], rho_tot[:4] / 2)[0]
        R_tight = ot.R0 + (ot.vw_delta if ot.vw_clamp else 0)
        tol = np.where(R >= R_tight, 1e-4, loose_tol)
        ngrid = rho.shape[-1]
        rng = np.random.default_rng(0)
        x = [rng.standard_normal(ngrid) for i in range(7)]
        vr, vP = tfnal_derivs._unpack_sigma_vector(ot.jT_op(x, rho, Pi),
            deriv1=rho_tot[1:4], deriv2=Pi[1:4])
        def xdot(rho_t):
            vals = [rho_t[0, 0], rho_t[1, 0],
                    (rho_t[0, 1:4] * rho_t[0, 1:4]).sum(0),
                    (rho_t[0, 1:4] * rho_t[1, 1:4]).sum(0),
                    (rho_t[1, 1:4] * rho_t[1, 1:4]).sum(0),
                    rho_t[0, 4], rho_t[1, 4]]
            return sum(xi * v for xi, v in zip(x, vals))
        # Only test value and kinetic rows; gradient rows have ~0 components
        # where finite differences are uninformative
        for kind, row in (('rho', 0), ('rho', 4), ('Pi', 0), ('Pi', 4)):
            base = rho_tot[row] if kind == 'rho' else Pi[row]
            num = []
            f0 = xdot(ot.get_rho_translated(Pi, rho))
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
            scale = np.maximum(np.abs(ana), np.abs(num[1])) + abs_tol
            kink_scale = np.maximum(np.abs(fwd), np.abs(bwd)) + abs_tol
            # Exclude points where the finite difference is not converged
            # (i.e., the step crosses R0, R1, or a 1e-15 density cutoff), or
            # where the step crosses a kink, at which the central difference
            # converges to the mean of the one-sided slopes (e.g., the hard
            # clip of the vW clamp at one-orbital spin densities)
            idx = ((rho_tot[0] > 1e-6)
                   & (np.abs(num[0] - num[1]) < 1e-4 * scale)
                   & (np.abs(fwd - bwd) < 1e-4 * kink_scale))
            rel = np.abs(num[1] - ana)[idx] / scale[idx] / tol[idx]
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
        rng = np.random.default_rng(1)
        n = 4000
        v = dict(rho=rng.uniform(0.05, 1, n), R=rng.uniform(0.6, 1.2, n),
                 srr=rng.uniform(0, 0.3, n), sRR=rng.uniform(0, 2, n),
                 tau=rng.uniform(0.2, 2, n), tau_Rt=rng.normal(0, 3, n))
        kw = dict(eps_max=0.5, delta=0.1, R0=ot.R0)
        def f(v, deriv=False):
            z = ot.get_zeta(v['R'], fn_deriv=3)
            return tfnal_derivs._vw_clamp_tau_zeta(v['rho'], v['R'],
                v['srr'], v['sRR'], v['tau'], v['tau_Rt'], z, deriv=deriv,
                **kw)
        tz, skipped, d = f(v, deriv=True)
        z = ot.get_zeta(v['R'], fn_deriv=3)
        tft = z[1] * v['tau_Rt'] + z[2] * v['sRR'] / 8
        self.assertGreater(np.count_nonzero(np.abs(tz - tft) > 1e-8), 1000)
        for key in tfnal_derivs._VW_CLAMP_VARS:
            num = []
            for h in (1e-5, 1e-6):
                p, m = dict(v), dict(v)
                p[key] = v[key] + h
                m[key] = v[key] - h
                num.append((f(p)[0] - f(m)[0]) / (2 * h))
            # exclude steps across a kink of the hard clip (R < R0)
            conv = (np.abs(num[0] - num[1]) < 1e-5 * (1 + np.abs(num[1])))
            conv &= ~skipped
            err = np.abs(num[1] - d[key])[conv] / (1 + np.abs(d[key][conv]))
            with self.subTest(var=key):
                self.assertGreater(np.count_nonzero(conv), 0.9 * n)
                self.assertLess(err.max(), 1e-6)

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

    def test_eff_2body_symmetry(self):
        for fnal, asym in (('tM06L', False), ('ftM06L', True)):
            mc = mcpdft.CASSCF(lih, fnal, 2, 2, grids_level=1).run()
            veff2 = mc.get_pdft_veff(jk_pc=True)[1]
            ncore, ncas = mc.ncore, mc.ncas
            nocc = ncore + ncas
            papa = veff2.papa
            ppaa = veff2.ppaa
            aaaa = papa[ncore:nocc, :, ncore:nocc, :]
            # 8-fold symmetry always holds
            with self.subTest(fnal=fnal, sym='8-fold'):
                self.assertAlmostEqual(lib.fp(aaaa),
                    lib.fp(aaaa.transpose(1, 0, 2, 3)), 9)
                self.assertAlmostEqual(lib.fp(aaaa),
                    lib.fp(aaaa.transpose(2, 3, 0, 1)), 9)
            # (pq|rs) = (ps|rq) only for tMGGA
            d_aaaa = np.abs(aaaa - aaaa.transpose(0, 3, 2, 1)).max()
            d_ppaa = np.abs(ppaa - papa.transpose(0, 2, 1, 3)).max()
            d_k = np.abs(veff2.k_pc - veff2.j_pc).max()
            with self.subTest(fnal=fnal, sym='exchange'):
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
