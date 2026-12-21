#!/usr/bin/env python
# Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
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
import functools
from math import comb
import numpy as np
from numpy.polynomial import polynomial as npoly
from scipy import linalg
from pyscf.lib import logger


def _reshape_vxc_sigma(vxc0, dens_deriv):
    # d/drho, d/dsigma -> d/drho, d/drho'
    vrho = vxc0[0]
    vxc1 = list(vrho.T)
    if dens_deriv:
        vsigma = vxc0[1]
        vxc1 = vxc1 + list(vsigma.T)
    else:
        vxc1 = [vxc1[0][None, :], vxc1[1][None, :]]
    return vxc1


def _unpack_vxc_sigma(vxc0, rho, dens_deriv):
    # d/drho, d/dsigma -> d/drho, d/drho'
    vrho = vxc0[0]
    vxc1 = list(vrho.T)
    if dens_deriv:
        vsigma = vxc0[1]
        vxc1 = vxc1 + list(vsigma.T)
        vxc1 = _unpack_sigma_vector(vxc1, rho[0][1:4], rho[1][1:4])
    else:
        vxc1 = [vxc1[0][None, :], vxc1[1][None, :]]
    return vxc1


def _pack_fxc_ltri(fxc0, dens_deriv):
    # d2/drho2, d2/drhodsigma, d2/dsigma2
    # -> lower-triangular Hessian matrix
    frho = fxc0[0].T
    fxc1 = [frho[0], ]
    fxc1 += [frho[1], frho[2], ]
    if dens_deriv:
        frhosigma, fsigma = fxc0[1].T, fxc0[2].T
        fxc1 += [frhosigma[0], frhosigma[3], fsigma[0], ]
        fxc1 += [frhosigma[1], frhosigma[4], fsigma[1], fsigma[3], ]
        fxc1 += [frhosigma[2], frhosigma[5], fsigma[2], fsigma[4], fsigma[5]]
    return fxc1


def eval_ot(otfnal, rho, Pi, dderiv=1, weights=None, _unpack_vot=True):
    r'''get the integrand of the on-top xc energy and its functional
    derivatives wrt rho and Pi

    Args:
        rho : ndarray of shape (2,*,ngrids)
            containing spin-density [and derivatives]
        Pi : ndarray with shape (*,ngrids)
            containing on-top pair density [and derivatives]

    Kwargs:
        dderiv : integer
            Order of derivatives to return
        weights : ndarray of shape (ngrids)
            used ONLY for debugging the total number of ``translated''
            electrons in the calculation of rho_t
            Not multiplied into anything!
        _unpack_vot : logical
            If True, derivatives with respect to density gradients are
            reported as de/drho' and de/dPi'; otherwise, they are
            reported as de/d|rho'|^2, de/d(rho'.Pi'), and de/d|Pi'|^2

    Returns:
        eot : ndarray of shape (ngrids)
            integrand of the on-top exchange-correlation energy
        vot : ndarrays of shape (*,ngrids) or None
            first functional derivative of Eot wrt (density, pair
            density) and their derivatives. If _unpack_vot = True, shape
            and format is ([a, ngrids], [b, ngrids]) : (vrho, vPi);
            otherwise, [c, ngrids] : [rho,Pi,|rho'|^2,tau,rho'.Pi',|Pi'|^2]
            ftGGA: a=4, b=4, c=5 (drop tau)
            tmGGA: a=5, b=1, c=4 (drop Pi')
            tGGA: a=4, b=1, c=3 (drop Pi', tau)
            *tLDA: a=1, b=1, c=2 (drop rho', tau)
        fot : ndarray of shape (*,ngrids) or None
            second functional derivative of Eot wrt density, pair
            density, and derivatives; first dimension is lower-
            triangular matrix elements corresponding to the basis
            (rho, Pi, |rho'|^2, rho'.Pi', |Pi'|^2)
            stopping at Pi (3 elements) for *tLDA and |rho'|^2 (6
            elements) for tGGA.
    '''
    if dderiv > 2:
        raise NotImplementedError("Translation of density derivatives of "
                                  "higher order than 2")
    if rho.ndim == 2: rho = rho[:, None, :]
    if Pi.ndim == 1: Pi = Pi[None, :]
    assert (rho.shape[0] == 2)
    assert (rho.shape[1] <= 6), "Undefined behavior for this function"

    nderiv = rho.shape[1]
    nderiv_Pi = Pi.shape[0]

    rho_t = otfnal.get_rho_translated(Pi, rho)
    # LDA in libxc has a special numerical problem with zero-valued densities
    # in one spin
    if nderiv == 0:
        idx = (rho_t[0, 0] > 1e-15) & (rho_t[1, 0] < 1e-15)
        rho_t[1, 0, idx] = 1e-15
        idx = (rho_t[0, 0] < 1e-15) & (rho_t[1, 0] > 1e-15)
        rho_t[0, 0, idx] = 1e-15

    # mGGA in libxc has special numerical problem with zero-valued densities in
    # one spin!
    tau_fixed = tau_floored = None
    if nderiv == 5 and getattr(otfnal, 'tau_floor', None) is not None:
        rho_t, tau_floored = _apply_tau_floor(rho_t, otfnal.tau_floor)
    if nderiv == 5:
        tau_fixed = np.zeros((2, rho_t.shape[-1]), dtype=bool)
        idx = (rho_t[0, 4] > 1e-15) & (rho_t[1, 4] < 1e-15)
        rho_t[1, 4, idx] = 1e-15
        tau_fixed[1] = idx
        idx = (rho_t[0, 4] < 1e-15) & (rho_t[1, 4] > 1e-15)
        rho_t[0, 4, idx] = 1e-15
        tau_fixed[0] = idx

    rho_tot = rho.sum(0)

    if nderiv > 4 and dderiv > 1:
        raise NotImplementedError("Meta-GGA functional Hessians")

    if 1 < nderiv <= 4:
        rho_deriv = rho_tot[1:4, :]
    elif 4 < nderiv <= 5:
        rho_deriv = rho_tot[1:5, :]
    else:
        rho_deriv = None

    Pi_deriv = Pi[1:4, :] if nderiv_Pi > 1 else None
    xc_grid = otfnal._numint.eval_xc(otfnal.otxc, (rho_t[0, :, :],
                                                   rho_t[1, :, :]), spin=1, relativity=0, deriv=dderiv,
                                     verbose=otfnal.verbose)[:dderiv + 1]
    eot = xc_grid[0] * rho_t[:, 0, :].sum(0)
    if (weights is not None) and otfnal.verbose >= logger.DEBUG:
        nelec = rho_t[0, 0].dot(weights) + rho_t[1, 0].dot(weights)
        logger.debug(otfnal, ('MC-PDFT: Total number of electrons in (this '
                              'chunk of) the total density = %s'), nelec)
        ms = (rho_t[0, 0].dot(weights) - rho_t[1, 0].dot(weights)) / 2.0
        logger.debug(otfnal, ('MC-PDFT: Total ms = (neleca - nelecb) / 2 in '
                              '(this chunk of) the translated density = %s'), ms)
    vot = fot = None
    if dderiv > 0:
        # vrho, vsigma = xc_grid[1][:2]
        vxc = list(xc_grid[1][0].T)
        if otfnal.dens_deriv > 0:
            vxc = vxc + list(xc_grid[1][1].T)

        # vrho, vsigma, vlapl, vtau = xc_grid[1][:4]
        if otfnal.dens_deriv > 1:
            # we might get a None for one of the derivatives..
            # we get None for the laplacian derivative
            if xc_grid[1][2] is not None:
                raise NotImplementedError("laplacian translated meta-GGA functionals")

            # Here is the tau term
            vxc = vxc + list(xc_grid[1][3].T)

            if getattr(otfnal, '_libxc_mgga_chain_rule', False):
                vxc, ncap = _libxc_mgga_chain_rule(rho_t, vxc,
                                                    tau_fixed=tau_fixed)
                if ncap:
                    logger.debug(otfnal, 'MC-PDFT: libxc capped sigma_ss at '
                                 '%d of %d (grid point, spin) pairs', ncap,
                                 2 * rho_t.shape[-1])
            if tau_floored is not None:
                vxc = _tau_floor_chain_rule(rho_t, vxc, tau_floored)

        vot = otfnal.jT_op(vxc, rho, Pi)
        if _unpack_vot: vot = _unpack_sigma_vector(vot,
                                                   deriv1=rho_deriv, deriv2=Pi_deriv)
    if dderiv > 1:
        # I should implement this entirely in terms of the gradient norm, since
        # that reduces the number of grid columns from 25 to 9 for t-GGA and
        # from 64 to 25 for ft-GGA (and steps around the need to "unpack"
        # fsigma and frhosigma entirely).
        fxc = _pack_fxc_ltri(xc_grid[2], otfnal.dens_deriv)
        # First pass: fxc
        fot = _jT_f_j(fxc, otfnal.jT_op, rho, Pi, rec=otfnal)
        # Second pass: translation derivatives
        fot_d_jT = otfnal.d_jT_op(vxc, rho, Pi)
        fot[:fot_d_jT.shape[0]] += fot_d_jT
    return eot, vot, fot


def unpack_vot(packed, rho, Pi):
    if rho.ndim == 2: rho = rho[:, None, :]
    if Pi.ndim == 1: Pi = Pi[None, :]
    assert (rho.shape[0] == 2)

    nderiv = rho.shape[1]
    nderiv_Pi = Pi.shape[0]

    rho_tot = rho.sum(0)
    rho_deriv = rho_tot[1:4, :] if nderiv > 1 else None
    Pi_deriv = Pi[1:4, :] if nderiv_Pi > 1 else None
    return _unpack_sigma_vector(packed, deriv1=rho_deriv, deriv2=Pi_deriv)


def _unpack_sigma_vector(packed, deriv1=None, deriv2=None):
    # For GGAs, libxc differentiates with respect to
    #   sigma[0] = nabla^2 rhoa
    #   sigma[1] = nabla rhoa . nabla rhob
    #   sigma[2] = nabla^2 rhob
    # So we have to multiply the Jacobian to obtain the requested derivatives:
    #   J[0,nabla rhoa] = 2 * nabla rhoa
    #   J[0,nabla rhob] = 0
    #   J[1,nabla rhoa] = nabla rhob
    #   J[1,nabla rhob] = nabla rhoa
    #   J[2,nabla rhoa] = 0
    #   J[2,nabla rhob] = 2 * nabla rhob
    if len(packed) == 7:
        # ftMGGA: (rho, Pi, |rho'|^2, rho'.Pi', |Pi'|^2, tau, tau_Pi)
        assert (deriv1 is not None) and (deriv2 is not None)
        unp1, unp2 = _unpack_sigma_vector(packed[:5], deriv1=deriv1[:3],
                                          deriv2=deriv2[:3])
        unp1 = np.append(unp1, np.asarray(packed[5])[None, :], axis=0)
        unp2 = np.append(unp2, np.asarray(packed[6])[None, :], axis=0)
        return unp1, unp2
    if len(packed) > 5:
        raise RuntimeError(f"{len(packed)} {[p.shape for p in packed[:5]]}")
    ncol1 = 1
    if deriv1 is not None and len(packed) > 2:
        ncol1 += deriv1.shape[0]
    ncol2 = 1 + 3 * int((deriv2 is not None) and len(packed) > 3)
    ngrid = packed[0].shape[-1]  # Don't assume it's an ndarray
    unp1 = np.empty((ncol1, ngrid), dtype=packed[0].dtype)
    unp2 = np.empty((ncol2, ngrid), dtype=packed[0].dtype)
    unp1[0] = packed[0]
    unp2[0] = packed[1]
    if ncol1 > 1:
        unp1[1:4] = 2 * deriv1[:3] * packed[2]
        if ncol1 > 4:
            # Deal with the tau term
            unp1[4:5] = packed[3:4]
        if ncol2 > 1:
            unp1[1:4] += deriv2 * packed[-2]
            unp2[1:4] = (2 * deriv2 * packed[-1]) + (deriv1[:3] * packed[-2])
    return unp1, unp2


def contract_vot(vot, rho, Pi):
    '''Evalute the product of unpacked vot with perturbed density, pair density, and derivatives.

        Args:
            vot : (ndarray of shape (*,ngrids), ndarray of shape (*, ngrids))
                format is ([a, ngrids], [b, ngrids]) : (vrho, vPi)
                ftGGA: a=4, b=4
                tGGA: a=4, b=1
                *tLDA: a=1, b=1
            rho : ndarray of shape (*,ngrids)
                containing density [and derivatives]
                the density contracted with vot
            Pi : ndarray with shape (*,ngrids)
                containing on-top pair density [and derivatives]
                the density contracted with vot

        Returns:
            cvot : ndarray of shape (ngrids)
                product of vot wrt (density, pair density) and their derivatives
        '''
    vrho, vPi = vot
    if rho.shape[0] == 2: rho = rho.sum(0)
    if rho.ndim == 1: rho = rho[None, :]
    if Pi.ndim == 1: Pi = Pi[None, :]

    cvot = vrho[0] * rho[0] + vPi[0] * Pi[0]
    if len(vrho) > 1:
        cvot += (vrho[1:4,:] * rho[1:4, :]).sum(0)

    if len(vPi) > 1:
        cvot += (vPi[1:4, :] * Pi[1:4, :]).sum(0)

    return cvot


def contract_fot(otfnal, fot, rho0, Pi0, rho1, Pi1, unpack=True,
                 vot_packed=None):
    r''' Evaluate the product of a packed lower-triangular matrix
    with perturbed density, pair density, and derivatives.

    Args:
        fot : ndarray of shape (*,ngrids)
            Lower-triangular matrix elements corresponding to the basis
            (rho, Pi, |drho|^2, drho'.dPi, |dPi|^2) stopping at Pi (3
            elements) for *tLDA and |drho|^2 (6 elements) for tGGA.
        rho0 : ndarray of shape (2,*,ngrids)
            containing density [and derivatives]
            the density at which fot was evaluated
        Pi0 : ndarray with shape (*,ngrids)
            containing on-top pair density [and derivatives]
            the density at which fot was evaluated
        rho1 : ndarray of shape (2,*,ngrids)
            containing density [and derivatives]
            the density contracted with fot
        Pi1 : ndarray with shape (*,ngrids)
            containing on-top pair density [and derivatives]
            the density contracted with fot

    Kwargs:
        unpack : logical
            If True, returns vot1 in unpacked shape:
                (ndarray of shape (*,ngrids),
                 ndarray of shape (*,ngrids))
            corresponding to (density, pair density) and their
            derivatives. This requires vot_packed for *tGGA functionals
            Otherwise, returns vot1 in packed shape:
                (rho, Pi, |rho'|^2, rho'.Pi', |Pi'|^2)
            stopping at Pi (3 elements) for *tLDA and |rho'|^2 (6
            elements) for tGGA.
        vot_packed : ndarray of shape (*,ngrids)
            Vector elements corresponding to the basis
            (rho, Pi, |drho|^2, drho'.dPi, |dPi|^2) stopping at Pi (2
            elements) for *tLDA and |drho|^2 (3 elements) for tGGA.
            Required if unpack == True for *tGGA functionals
            (because vot_|drho|^2 contributes to fot_rho',rho', etc.)

    Returns:
        vot1 : (ndarray of shape (*,ngrids),
                ndarray of shape (*,ngrids))
            product of fot wrt (density, pair density)
            and their derivatives
    '''
    if rho0.shape[0] == 2: rho0 = rho0.sum(0)  # Never has exactly 1 derivative
    if rho0.ndim == 1: rho0 = rho0[None, :]
    if Pi0.ndim == 1: Pi0 = Pi0[None, :]
    if rho1.shape[0] == 2: rho1 = rho1.sum(0)  # Never has exactly 1 derivative
    if rho1.ndim == 1: rho1 = rho1[None, :]
    if Pi1.ndim == 1: Pi1 = Pi1[None, :]

    ngrids = fot[0].shape[-1]
    vrho1 = np.zeros(ngrids, dtype=fot[0].dtype)
    vPi1 = np.zeros(ngrids, dtype=fot[2].dtype)
    vrho1, vPi1 = np.zeros_like(rho1), np.zeros_like(Pi1)

    # TODO: dspmv implementation
    vrho1 = fot[0] * rho1[0] + fot[1] * Pi1[0]
    vPi1 = fot[2] * Pi1[0] + fot[1] * rho1[0]

    rho0p = Pi0p = rho1p = Pi1p = None
    v1 = [vrho1, vPi1]
    if len(fot) > 3:
        srr = 2 * (rho0[1:4, :] * rho1[1:4, :]).sum(0)
        vrho1 += fot[3] * srr
        vPi1 += fot[4] * srr
        vrr = fot[3] * rho1[0] + fot[4] * Pi1[0] + fot[5] * srr
        rho0p = rho0[1:4]
        rho1p = rho1[1:4]
        v1 = [vrho1, vPi1, vrr]
    if len(fot) > 6:
        srP = ((rho0[1:4, :] * Pi1[1:4, :]).sum(0)
               + (rho1[1:4, :] * Pi0[1:4, :]).sum(0))
        sPP = 2 * (Pi0[1:4, :] * Pi1[1:4, :]).sum(0)
        vrho1 += fot[6] * srP + fot[10] * sPP
        vPi1 += fot[7] * srP + fot[11] * sPP
        vrr += fot[8] * srP + fot[12] * sPP
        vrP = (fot[6] * rho1[0] + fot[7] * Pi1[0]
               + fot[8] * srr + fot[9] * srP + fot[13] * sPP)
        vPP = (fot[10] * rho1[0] + fot[11] * Pi1[0]
               + fot[12] * srr + fot[13] * srP + fot[14] * sPP)
        Pi0p = Pi0[1:4]
        Pi1p = Pi1[1:4]
        v1 = [vrho1, vPi1, vrr, vrP, vPP]

    ggrad = (rho0p is not None) or (Pi0p is not None)
    if unpack:
        vrho1, vPi1 = _unpack_sigma_vector(v1, rho0p, Pi0p)
        if ggrad:
            if vot_packed is None:
                raise RuntimeError("Cannot evaluate fot.x in terms of "
                                    "unpacked density gradients without vot_packed")
            vrho2, vPi2 = _unpack_sigma_vector(vot_packed, rho1p, Pi1p)
            if vrho1.shape[0] > 1: vrho1[1:4, :] += vrho2[1:4, :]
            if vPi1.shape[0] > 1:  vPi1[1:4, :] += vPi2[1:4, :]
        v1 = (vrho1, vPi1)

    return v1


def _jT_f_j(frr, jT_op, *args, **kwargs):
    r''' Apply a jacobian function taking *args to the lower-triangular
    second-derivative array frr'''
    nel = len(frr)
    nr = round(np.sqrt(1 + 8 * nel) - 1) // 2
    rec = kwargs.get('rec', None)
    ngrids = frr[0].shape[-1]

    # build square-matrix index array to address packed matrix frr w/o copying
    ltri_ix = np.tril_indices(nr)
    idx_arr = np.zeros((nr, nr), dtype=np.int32)
    idx_arr[ltri_ix] = range(nel)
    idx_arr += idx_arr.T
    diag_ix = np.diag_indices(nr)
    idx_arr[diag_ix] = idx_arr[diag_ix] // 2

    # first pass: jT . frr -> fcr
    fcr = np.stack([jT_op([frr[i] for i in ix_row], *args)
                    for ix_row in idx_arr], axis=1)

    # second pass. fcr is a rectangular matrix (unavoidably)
    nc = fcr.shape[0]
    if getattr(rec, 'verbose', 0) < logger.DEBUG:
        fcc = np.empty((nc * (nc + 1) // 2, ngrids), dtype=fcr.dtype)
        i = 0
        for ix_row, fc_row in enumerate(fcr):
            di = ix_row + 1
            j = i + di
            fcc[i:j] = jT_op(fc_row, *args)[:di]
            i = j
    else:
        fcc = np.empty((nc, nc, ngrids), dtype=fcr.dtype)
        for fcc_row, fcr_row in zip(fcc, fcr):
            fcc_row[:] = jT_op(fcr_row, *args)
        for i in range(1, nc):
            for j in range(i):
                scale = (fcc[i, j] + fcc[j, i]) / 2
                scale[scale == 0] = 1
                logger.debug(rec, 'MC-PDFT jT_f_j symmetry check %d,%d: %e',
                             i, j, linalg.norm((fcc[i, j] - fcc[j, i]) / scale))
        ltri_ix = np.tril_indices(nc)
        fcc = fcc[ltri_ix]

    return fcc


def _gentLDA_jT_op(x, rho, Pi, R, zeta):
    # On a grid, multiply the transpose of the Jacobian
    #     d(trhoa,trhob) [fictitous densities]
    # J = ______________
    #     d(rho,Pi)      [real densities]
    # by a vector x_(trhoa,trhob)
    ngrid = rho.shape[-1]
    if R.ndim > 1: R = R[0]

    # ab -> cs coordinate transformation
    xc = (x[0] + x[1]) / 2.0
    xm = (x[0] - x[1]) / 2.0

    # Charge sector has no explicit rho denominator
    # and so does not require indexing to avoid
    # division by zero
    jTx = np.zeros((2, ngrid), dtype=x[0].dtype)
    jTx[0] = xc + xm * (zeta[0] - (2 * R * zeta[1]))

    # Spin sector has a rho denominator
    idx = (rho[0] > 1e-15)
    zeta = zeta[1, idx]
    rho = rho[0, idx]
    xm = xm[idx]
    jTx[1, idx] = 4 * xm * zeta / rho

    return jTx


def _tGGA_jT_op(x, rho, Pi, R, zeta):
    # On a grid, multiply the transpose of the Jacobian
    #     d(trho?'.trho?') [fictitous density gradients]
    # J = ______________
    #     d(rho,Pi,|rho'|) [real densities and gradients]
    # by a vector x_(|trho*'|^2) in the context of tGGAs
    ngrid = rho.shape[-1]
    jTx = np.zeros((3, ngrid), dtype=x[0].dtype)
    if R.ndim > 1: R = R[0]

    # ab -> cs coordinate transformation
    xcc = (x[2] + x[4] + x[3]) / 4.0
    xcm = (x[2] - x[4]) / 2.0
    xmm = (x[2] + x[4] - x[3]) / 4.0

    # Gradient-gradient sector
    idx = (zeta[0]!=1)
    jTx[2] = x[2]
    jTx[2,idx] = (xcc + xcm * zeta[0] + xmm * zeta[0] * zeta[0])[idx]

    # Finite-precision safety

    # Density-gradient sector
    idx = (rho[0] > 1e-15)
    sigma_fac = ((rho[1:4].conj() * rho[1:4]).sum(0) * zeta[1])
    sigma_fac = ((xcm + 2 * zeta[0] * xmm) * sigma_fac)[idx]
    rho = rho[0, idx]
    R = R[idx]
    sigma_fac = -2 * sigma_fac / rho
    jTx[0, idx] = R * sigma_fac
    jTx[1, idx] = -2 * sigma_fac / rho

    return jTx


def _tmetaGGA_jT_op(x, rho, Pi, R, zeta):
    # output ordering is
    # ordering: rho, Pi, |rho'|^2, tau
    ngrid = rho.shape[-1]
    jTx = np.zeros((4, ngrid), dtype=x[0].dtype)
    if R.ndim > 1:
        R = R[0]

    # ab -> cs coordinate transformation
    xc = (x[5] + x[6]) / 2.0
    xm = (x[5] - x[6]) / 2.0

    # easy part
    jTx[3] = xc + zeta[0] * xm

    tau_lapl_factor = zeta[1] * rho[4] * xm
    idx = rho[0] > 1e-15
    rho = rho[0, idx]
    R = R[idx]

    tau_lapl_factor = 2 * tau_lapl_factor[idx] / rho

    jTx[0, idx] = -R * tau_lapl_factor
    jTx[1, idx] = 2 * tau_lapl_factor / rho

    return jTx


def _tGGA_jT_op_m2z(x, rho, zeta, srr):
    # cs -> rho,zeta step of _tGGA_jT_op above
    # unused; for contemplative purposes only
    jTx = np.empty_like(x)
    jTx[0] = x[0] + zeta[0] * x[1]
    jTx[1] = x[1] * rho + (x[3] + 2 * zeta[0] * x[4]) * srr
    jTx[2] = x[2] + x[3] * zeta[0] + x[4] * zeta[0] * zeta[0]
    jTx[3] = 0
    jTx[4] = 0
    return jTx


def _ftGGA_jT_op_m2z(x, rho, zeta, srz, szz):
    # cs -> rho,zeta step of _ftGGA_jT_op below
    jTx = np.empty_like(x)
    jTx[0] = 2 * x[4] * (zeta[0] * srz + rho * szz) + x[3] * srz
    jTx[1] = 2 * x[4] * rho * srz
    jTx[2] = 0
    jTx[3] = (x[3] + 2 * x[4] * zeta[0]) * rho
    jTx[4] = x[4] * rho * rho
    return jTx


def _ftGGA_jT_op_z2R(x, zeta, srP, sPP):
    # rho,zeta -> rho,R step of _ftGGA_jT_op below
    jTx = np.empty_like(x)
    jTx[0] = x[0]
    jTx[1] = (x[1] * zeta[1] + x[3] * srP * zeta[2] +
              2 * x[4] * sPP * zeta[1] * zeta[2])
    jTx[2] = x[2]
    jTx[3] = x[3] * zeta[1]
    jTx[4] = x[4] * zeta[1] * zeta[1]
    return jTx


def _ftGGA_jT_op_R2Pi(x, rho, R, srr, srP, sPP):
    # rho,R -> rho,Pi step of _ftGGA_jT_op below
    if rho.ndim > 1: rho = rho[0]
    if R.ndim > 1: R = R[0]
    jTx = np.empty_like(x)
    ri = np.empty_like(x)
    ri[0, :] = 0.0
    idx = rho > 1e-15
    ri[0, idx] = 1.0 / rho[idx]
    for i in range(4):
        ri[i + 1] = ri[i] * ri[0]

    jTx[0] = (x[0] - 2 * R * x[1] * ri[0]
              + x[3] * (6 * R * ri[1] * srr - 8 * srP * ri[2])
              + x[4] * (-24 * R * R * ri[2] * srr + 80 * R * ri[3] * srP
                        - 64 * ri[4] * sPP))
    jTx[1] = (4 * x[1] * ri[1] - 8 * x[3] * ri[2] * srr
              + x[4] * (32 * R * ri[3] * srr - 64 * ri[4] * srP))
    jTx[2] = x[2] - 2 * R * x[3] * ri[0] + 4 * x[4] * R * R * ri[1]
    jTx[3] = 4 * x[3] * ri[1] - 16 * x[4] * R * ri[2]
    jTx[4] = 16 * x[4] * ri[3]
    return jTx


def _ftGGA_jT_op(x, rho, Pi, R, zeta):
    # On a grid, evaluate the contribution to the matrix-vector product
    # of the transpose of the Jacobian
    #     d(trho?'.trho?') [fictitous density gradients]
    # J = ______________
    #     d(rho,Pi,|rho'|) [real densities and gradients]
    # with a vector x_(|trho*'|^2), which is present in ftGGAs and
    # missing in tGGAs
    ngrid = rho.shape[-1]
    jTx = np.zeros((5, ngrid), dtype=x[0].dtype)

    # ab -> cs step
    jTx[2] = (x[2] + x[4] + x[3]) / 4.0
    jTx[3] = (x[2] - x[4]) / 2.0
    jTx[4] = (x[2] + x[4] - x[3]) / 4.0
    x = jTx

    # Intermediates
    srr = (rho[1:4, :] * rho[1:4, :]).sum(0)
    srP = (rho[1:4, :] * R[1:4, :]).sum(0)
    sPP = (R[1:4, :] * R[1:4, :]).sum(0)
    srz = srP * zeta[1]
    szz = sPP * zeta[1] * zeta[1]

    # cs -> rho,zeta step
    x = _ftGGA_jT_op_m2z(x, rho[0], zeta, srz, szz)

    # rho,zeta -> rho,R step
    x = _ftGGA_jT_op_z2R(x, zeta, srP, sPP)

    # rho,R -> rho,Pi step
    srP = (rho[1:4, :] * Pi[1:4, :]).sum(0)
    sPP = (Pi[1:4, :] * Pi[1:4, :]).sum(0)
    jTx = _ftGGA_jT_op_R2Pi(x, rho, R, srr, srP, sPP)

    return jTx


def _get_tau_Rt(rho, Pi, R, srr=None, srP=None):
    r''' tau_R~, where R~(r,s) = R(r,s) + 2[1 - K(r,s)] is the two-variable
    on-top ratio whose 1-variable smoothing defines zeta(r,s) in ftMGGAs
    and tau_a = 1/8 (nabla_r^2 - nabla_s^2) a(r+s;r-s)|(s=0):

    tau_R~ = 4 tau_Pi / rho^2 - 2 sigma_rho,Pi / rho^3
             + (3R-2) sigma_rho,rho / (4 rho^2) + 2 (2-R) tau_rho / rho

    Args:
        rho : ndarray of shape (5,ngrids)
            total density, its gradient, and tau
        Pi : ndarray of shape (5,ngrids)
            on-top pair density, its gradient, and tau_Pi
        R : ndarray of shape (*,ngrids)
            on-top ratio (only R[0] is used)

    Returns:
        tau_Rt : ndarray of shape (ngrids)
            zero wherever rho < 1e-15
    '''
    if srr is None: srr = (rho[1:4] * rho[1:4]).sum(0)
    if srP is None: srP = (rho[1:4] * Pi[1:4]).sum(0)
    if R.ndim > 1: R = R[0]
    tau_Rt = np.zeros_like(rho[0])
    idx = rho[0] > 1e-15
    r = rho[0, idx]
    R = R[idx]
    t = 4 * Pi[4, idx] / r
    t -= 2 * srP[idx] / (r * r)
    t += (3 * R - 2) * srr[idx] / (4 * r)
    t += 2 * (2 - R) * rho[4, idx]
    tau_Rt[idx] = t / r
    return tau_Rt


def _ftMGGA_jT_op_m2z(x, rho, zeta, tau_zeta):
    # cs -> rho,zeta step of _ftMGGA_jT_op below, for the kinetic rows only
    # x : (tau_rho, tau_m) in (rho, m) basis
    # tau_m = zeta tau_rho + rho tau_zeta + sigma_rho,zeta / 4
    # returns: (rho, zeta, srr, srz, szz, tau_rho, tau_zeta)
    xc, xm = x
    ngrid = xc.shape[-1]
    jTx = np.zeros((7, ngrid), dtype=xc.dtype)
    jTx[0] = xm * tau_zeta
    jTx[1] = xm * rho[4]
    jTx[3] = xm / 4
    jTx[5] = xc + zeta[0] * xm
    jTx[6] = xm * rho[0]
    return jTx


def _ftMGGA_jT_op_z2R(x, zeta, srR, sRR, tau_Rt, dtau_zeta=None,
                      dtau_t=None):
    # rho,zeta -> rho,R~ step of _ftMGGA_jT_op below. Only the terms which
    # are not already in _ftGGA_jT_op_z2R; i.e., x[2] = x[4] = 0
    # zeta = Z(R), srz = Z' srR, tau_zeta = Z' tau_R~ + Z'' sRR / 8
    # If dtau_zeta is given (vW clamp; see _vw_clamp_tau_zeta), it holds the
    # partial derivatives of tau_zeta wrt (rho, R, srr, sRR, tau, tau_R~)
    # instead.
    jTx = np.zeros_like(x)
    jTx[0] = x[0]
    jTx[1] = x[1] * zeta[1] + x[3] * srR * zeta[2]
    jTx[3] = x[3] * zeta[1]
    jTx[5] = x[5]
    if dtau_zeta is None:
        jTx[1] += x[6] * (zeta[2] * tau_Rt + zeta[3] * sRR / 8)
        jTx[4] = x[6] * zeta[2] / 8
        jTx[6] = x[6] * zeta[1]
    else:
        jTx[0] += x[6] * dtau_zeta['rho']
        jTx[1] += x[6] * dtau_zeta['R']
        jTx[2] = x[6] * dtau_zeta['srr']
        jTx[4] = x[6] * dtau_zeta['sRR']
        jTx[5] += x[6] * dtau_zeta['tau']
        jTx[6] = x[6] * dtau_zeta['tau_Rt']
    if dtau_t is not None:
        # vW raise: the tau row of the (rho, zeta, ...) list is tau~, a
        # function of (rho, R, srr, sRR, tau, tau_R~); see _vw_raise_tau
        jTx[5] -= x[5]
        for row, key in ((0, 'rho'), (1, 'R'), (2, 'srr'), (4, 'sRR'),
                         (5, 'tau'), (6, 'tau_Rt')):
            jTx[row] += x[5] * dtau_t[key]
    return jTx


def _ftMGGA_jT_op_R2Pi(x, rho, Pi, R, srr, srP, sPP):
    # rho,R~ -> rho,Pi step of _ftMGGA_jT_op below
    # The first five rows are the same as in ftGGAs
    if R.ndim > 1: R = R[0]
    jTx = np.zeros_like(x)
    jTx[:5] = _ftGGA_jT_op_R2Pi(x[:5], rho[0], R, srr, srP, sPP)
    jTx[5] = x[5]
    idx = rho[0] > 1e-15
    r = rho[0, idx]
    R = R[idx]
    t = x[6, idx]
    ri = 1 / r
    jTx[0, idx] += t * ri * ri * (-8 * Pi[4, idx] * ri + 6 * srP[idx] * ri * ri
                                  + (1 - 3 * R) * srr[idx] * ri
                                  + (6 * R - 4) * rho[4, idx])
    jTx[1, idx] += t * ri * ri * ri * (3 * srr[idx] * ri - 8 * rho[4, idx])
    jTx[2, idx] += t * ri * ri * (0.75 * R - 0.5)
    jTx[3, idx] -= 2 * t * ri * ri * ri
    jTx[5, idx] += t * (4 - 2 * R) * ri
    jTx[6, idx] = 4 * t * ri * ri
    return jTx


def _ftMGGA_jT_op(x, rho, Pi, R, zeta, vw_clamp=None):
    # On a grid, evaluate the contribution to the matrix-vector product
    # of the transpose of the Jacobian
    #     d(ttau?)                         [fictitious kinetic densities]
    # J = __________________________________
    #     d(rho,Pi,|rho'|^2,rho'.Pi',|Pi'|^2,tau,tau_Pi) [real densities]
    # with a vector x_(ttau?), for fully-translated meta-GGAs, where
    #   ttau? = (tau +- tau_m~) / 2
    #   tau_m~ = zeta tau + rho tau_zeta + sigma_rho,zeta / 4
    # (see ftransfnal.get_rho_translated). The variable lists of the
    # intermediate steps are
    #   (rho, m, srr, srm, smm, tau, tau_m) ->
    #   (rho, zeta, srr, srz, szz, tau, tau_zeta) ->
    #   (rho, R~, srr, srR~, sR~R~, tau, tau_R~) ->
    #   (rho, Pi, srr, srP, sPP, tau, tau_Pi)
    # Args:
    #   x : sequence of 7 ndarrays of shape (ngrids)
    #       (vrho_a, vrho_b, vsigma_aa, vsigma_ab, vsigma_bb, vtau_a, vtau_b)
    #       only the last two are used
    #   rho : ndarray of shape (5, ngrids): rho, rho', tau
    #   Pi : ndarray of shape (5, ngrids): Pi, Pi', tau_Pi
    #   R : ndarray of shape (4, ngrids): R and R'
    #   zeta : ndarray of shape (4, ngrids): zeta, dzeta/dR, ...
    #   vw_clamp : None, or dict of keyword arguments of _vw_enforce: apply
    #       the vW clamp of tau_zeta, and the vW raise of tau if its 'rw' is
    #       not None (see _vw_clamp_tau_zeta and _vw_raise_tau)
    # Returns: ndarray of shape (7, ngrids)

    # ab -> cs step
    xc = (x[5] + x[6]) / 2.0
    xm = (x[5] - x[6]) / 2.0

    # Intermediates
    srr = (rho[1:4] * rho[1:4]).sum(0)
    srP = (rho[1:4] * Pi[1:4]).sum(0)
    sPP = (Pi[1:4] * Pi[1:4]).sum(0)
    srR = (rho[1:4] * R[1:4]).sum(0)
    sRR = (R[1:4] * R[1:4]).sum(0)
    tau_Rt = _get_tau_Rt(rho, Pi, R, srr=srr, srP=srP)
    tau_zeta = zeta[1] * tau_Rt + zeta[2] * sRR / 8
    dtau_zeta = dtau_t = None
    rho_m2z = rho
    if vw_clamp is not None:
        dtau_zeta = {'rho': np.zeros_like(tau_zeta),
                     'R': zeta[2] * tau_Rt + zeta[3] * sRR / 8,
                     'srr': np.zeros_like(tau_zeta),
                     'sRR': zeta[2] / 8,
                     'tau': np.zeros_like(tau_zeta),
                     'tau_Rt': zeta[1].copy()}
        raising = vw_clamp.get('rw', None) is not None
        if raising:
            dtau_t = {key: np.zeros_like(tau_zeta) for key in _VW_CLAMP_VARS}
            dtau_t['tau'][:] = 1
            rho_m2z = rho.copy()
        idx = rho[0] > 1e-15
        tz, tt, skipped, dtz, dtt = _vw_enforce(rho[0, idx], R[0, idx],
            srr[idx], sRR[idx], rho[4, idx], tau_Rt[idx], zeta[:, idx],
            deriv=True, **vw_clamp)
        tau_zeta[idx] = tz
        for key in _VW_CLAMP_VARS:
            dtau_zeta[key][idx] = dtz[key]
        if raising:
            rho_m2z[4, idx] = tt
            for key in _VW_CLAMP_VARS:
                dtau_t[key][idx] = dtt[key]

    # cs -> rho,zeta step (with tau~ in place of tau if raising)
    jTx = _ftMGGA_jT_op_m2z((xc, xm), rho_m2z, zeta, tau_zeta)

    # rho,zeta -> rho,R~ step
    jTx = _ftMGGA_jT_op_z2R(jTx, zeta, srR, sRR, tau_Rt, dtau_zeta=dtau_zeta,
                            dtau_t=dtau_t)

    # rho,R~ -> rho,Pi step
    jTx = _ftMGGA_jT_op_R2Pi(jTx, rho, Pi, R, srr, srP, sPP)

    return jTx


# --------------------------------------------------------------------------
# Smooth switching functions of the vW enforcement
# --------------------------------------------------------------------------
# TODO(ftMGGA): prototype. Every smoothed switch in the vW clamp and raise
# below is built from one primitive, the smoothstep of order n,
#
#   S_n(x) = 0 for x <= 0, 1 for x >= 1, and in between
#   S_n(x) = x^(n+1) sum_{k=0}^{n} C(n+k, k) C(2n+1, n-k) (-x)^k,
#
# the polynomial of degree 2n+1 whose derivatives through order n are
# continuous at both ends (S_1 = 3 x^2 - 2 x^3, S_2 = 6 x^5 - 15 x^4 +
# 10 x^3), and its antiderivative I_n(x) = int_0^x S_n, which is 0 for
# x <= 0 and x - 1/2 for x >= 1. A single integer n >= 1 (the TUNABLE
# FT_VW_SMOOTH_ORDER in otfnal.py) makes every switch C^n:
#
#   ramp of the clamp's shoulder width in R:  S_n((R - R0) / delta)
#   smooth maximum:  smax(a, b; e) = b + 2 e I_{n-1}((a - b + e) / (2 e)),
#     which is >= max(a, b), equal to it where |a - b| >= e, and C^n
#   smooth ramp of the raise:  g(y; e) = e I_{n-1}(y / e)
#     = smax(y - e/2, 0; e/2)
#   clamp:  c(w; a, b) = smin(smax(w, 0; a), 1; b)
#
# Larger n gives smoother switches (more continuous derivatives) with
# steeper slopes in the middle of each switching interval (|S_n'| peaks at
# ~ sqrt(n)). n = 2 reproduces the C^2 functions this code was first written
# with, except for the shoulders of the clamp, which were 1 / (1 + y + y^2)
# and never quite reached the bound (see _vw_clamp_c).


@functools.lru_cache(maxsize=None)
def _smoothstep_coeffs(n):
    r''' Power-series coefficients (constant term first) of the smoothstep
    S_n on [0, 1], of its derivative, and of its antiderivative I_n with
    I_n(0) = 0. '''
    if int(n) != n or n < 0:
        raise ValueError('smoothstep order must be a nonnegative integer; '
                         'got {}'.format(n))
    n = int(n)
    c = np.zeros(2 * n + 2)
    for k in range(n + 1):
        c[n + 1 + k] = (-1) ** k * comb(n + k, k) * comb(2 * n + 1, n - k)
    return c, npoly.polyder(c), npoly.polyint(c)


def _smoothstep(x, n, antideriv=False):
    r''' The smoothstep S_n(x) of order n (see the comment block above).
    The polynomial is only evaluated on [0, 1/2], using
    S_n(x) = 1 - S_n(1 - x) and I_n(x) = x - 1/2 + I_n(1 - x), so that
    S_n = 1 and I_n = x - 1/2 exactly for x >= 1, and roundoff stays small
    for large n.

    Args:
        x : ndarray
        n : nonnegative integer

    Kwargs:
        antideriv : bool
            if True, return the antiderivative and S_n instead

    Returns:
        S_n(x), dS_n/dx : ndarrays of the same shape as x
        or, if antideriv,
        I_n(x), S_n(x) : ndarrays of the same shape as x
    '''
    x = np.asarray(x, dtype=float)
    c, dc, ic = _smoothstep_coeffs(n)
    hi = x > 0.5
    y = np.clip(np.where(hi, 1 - x, x), 0, 0.5)
    S = npoly.polyval(y, c)
    S = np.where(hi, 1 - S, S)
    if not antideriv:
        dS = npoly.polyval(y, dc)
        dS = np.where((x <= 0) | (x >= 1), 0.0, dS)
        return S, dS
    I = npoly.polyval(y, ic)
    I = np.where(hi, x - 0.5 + I, I)
    return I, S


def _vw_smax(a, b, e, n):
    r''' C^n maximum of a and b with smoothing width e > 0,
    smax(a, b; e) = b + 2 e I_{n-1}((a - b + e) / (2 e)) >= max(a, b),
    exactly equal to max(a, b) where |a - b| >= e.

    Returns:
        m, dm/da, dm/db, dm/de : ndarrays of the same shape as a
    '''
    a, b, e = np.broadcast_arrays(a, b, e)
    t = (a - b + e) / (2 * e)
    I, S = _smoothstep(t, n - 1, antideriv=True)
    m = np.where(t >= 1, a, np.where(t <= 0, b, b + 2 * e * I))
    return m, S, 1 - S, S + 2 * (I - t * S)


def _vw_ramp_g(y, e, n):
    r''' C^n ramp g(y; e) = e I_{n-1}(y / e) = smax(y - e/2, 0; e/2): 0 for
    y <= 0, y - e/2 for y >= e.

    Returns:
        g, dg/dy, dg/de : ndarrays of the same shape as y
    '''
    t = y / e
    I, S = _smoothstep(t, n - 1, antideriv=True)
    return e * I, S, I - t * S


# --------------------------------------------------------------------------
# vW clamp of tau_zeta
# --------------------------------------------------------------------------
# TODO(ftMGGA): prototype. The clamp is applied as part of the
# L_rhoR~ -> L_rhozeta step.
#
# The translated spin kinetic energy densities sum to the real one,
# tau_a^t + tau_b^t = tau, and can be written
#
#   tau_s^t = sigma_ss^t / (8 rho_s^t) + s_s,     s_a + s_b = Sigma,
#   Sigma = tau - sigma_rho,rho / (8 rho) - rho sigma_zeta,zeta / (8 (1-zeta^2))
#
# so the vW bound for both spins is 0 <= w <= 1, where w = s_a / Sigma is
# the share of the total vW slack given to spin alpha. In terms of w,
#
#   rho tau_zeta = rho tau_zeta^ref + Sigma (2 w - 1 - zeta),
#   tau_zeta^ref = -zeta sigma_zeta,zeta / (4 (1 - zeta^2)),
#
# where tau_zeta^ref is the value for which the slack is shared out as in
# tMGGAs, w = (1 + zeta) / 2. The fully-translated tau_zeta^ft (see
# _get_tau_Rt) gives some w^ft, which can lie outside [0,1]. The clamp
# replaces it by w = c(w^ft), where c maps into [0,1], is the identity on
# [a, 1-b], and bends over smoothly into "shoulders" which reach the bounds
# exactly at w = -a and w = 1 + b:
#
#   c(w; a, b) = smin(smax(w, 0; a), 1; b),
#   a = eps(R) (1 + zeta) / 2,    b = eps(R) (1 - zeta) / 2,
#   eps(R) = eps_min + (eps_max - eps_min) S_n((R - R0) / delta),
#
# with smax, smin and S_n as in the section "Smooth switching functions"
# above. With eps_min = 0, S_n = 0 below R0, and c is the hard clip
# min(max(w,0),1) for R <= R0. That keeps single determinants exact there:
# they always have 0 <= w <= 1, and one-orbital spin densities sit exactly
# on w = 0 or 1, so no smooth c could be exact for them. Inside the
# smoothing window, single-determinant exactness is already given up, so c
# is smooth (C^n) there. For R >= R1, zeta = 0 and w^ft = 1/2, so the clamp
# never acts.
#
# The tunable numbers (eps_max, delta, eps_min, and the order n of the
# switching functions) are attributes of ftransfnal; see FT_VW_EPS_MAX,
# FT_VW_DELTA, FT_VW_EPS_MIN and FT_VW_SMOOTH_ORDER in otfnal.py. A further
# choice is how the
# shoulder widths a and b scale with zeta: in proportion to the tMGGA share
# of each spin's slack, (1 +- zeta) / 2, which keeps the tMGGA point
# w = (1 + zeta) / 2 inside [a, 1-b] even as zeta -> 1. Constant widths
# a = b = eps would also work except as zeta -> 1. That choice is made in
# _vw_clamp_tau_zeta.
#
# The hard clip below R0 is not idle: in the LiH test (test_ftmgga.py) the
# unclamped translation violates the beta vW bound at thousands of grid
# points below R0, almost all nearly fully polarized (zeta ~ 1, small
# rho_b^t). One-orbital beta densities there sit at w = 1 within roundoff,
# so the clip's kink matters; see clip_tol in _vw_clamp_c.
#
# Where the clamp saturates (c' = 0), tau_zeta no longer depends on
# tau_R~, and so not on tau_Pi either: the off-top information is switched
# off exactly where it would give unphysical kinetic energy densities.
#
# Not handled: Sigma <= 0 (no tau_zeta satisfies both vW bounds; this never
# happened in the LiF tests) or 1 - zeta^2 ~ 0. At such points the
# unclamped tau_zeta^ft is kept, and _vw_clamp_tau_zeta reports them.


def _vw_clamp_side(w, a, n, clip_tol):
    r''' One side of the vW clamp: smax(w, 0; a) where a > 0, and the hard
    clip max(w, 0) where a <= 0, the latter applied only for w < -clip_tol
    (see _vw_clamp_c).

    Returns:
        c, dc/dw, dc/da : ndarrays of the same shape as w
    '''
    c = w.copy()
    cw = np.ones_like(w)
    ca = np.zeros_like(w)
    soft = (a > 0) & (w < a)
    if np.any(soft):
        ws = w[soft]
        m, mw, _, me = _vw_smax(ws, np.zeros_like(ws), a[soft], n)
        c[soft], cw[soft], ca[soft] = m, mw, me
    hard = (a <= 0) & (w < -clip_tol)
    c[hard] = 0
    cw[hard] = 0
    return c, cw, ca


def _vw_clamp_c(w, a, b, n=2, clip_tol=1e-8):
    r''' The clamp c(w; a, b) = smin(smax(w, 0; a), 1; b) of the vW slack
    share w into [0,1] (see the comment block above): identity on [a, 1-b]
    (inclusive), C^n shoulders which reach 0 exactly at w = -a and 1
    exactly at w = 1 + b, and constant beyond. Where a = 0 (b = 0), the
    lower (upper) side is a hard clip, with zero derivatives outside [0,1].
    One-orbital spin densities sit exactly on w = 0 or 1, so which side of
    the kink they land on is decided by roundoff error. To keep the
    derivative from depending on that, the hard clip is applied only beyond
    [-clip_tol, 1+clip_tol]; within that margin c(w) = w, which violates the
    vW bound by at most clip_tol times the total slack.

    Returns:
        c, dc/dw, dc/da, dc/db : ndarrays of the same shape as w
    '''
    c, cw, ca = _vw_clamp_side(w, a, n, clip_tol)
    cb = np.zeros_like(w)
    # upper side, smin(x, 1; b) = 1 - smax(1 - x, 0; b), only where it acts
    # (so that c = w exactly in the identity region)
    up = ((b > 0) & (1 - c < b)) | ((b <= 0) & (c > 1 + clip_tol))
    if np.any(up):
        u, uy, ub = _vw_clamp_side(1 - c[up], b[up], n, clip_tol)
        c[up] = 1 - u
        cw[up] *= uy
        ca[up] *= uy
        cb[up] = -ub
    return c, cw, ca, cb


_VW_CLAMP_VARS = ('rho', 'R', 'srr', 'sRR', 'tau', 'tau_Rt')

def _vw_clamp_tau_zeta(rho, R, srr, sRR, tau, tau_Rt, zeta, eps_max, delta,
                       R0, deriv=False, tol=1e-12, eps_min=0.0, order=2):
    r''' Clamp tau_zeta so that both translated spin kinetic energy
    densities satisfy the von Weizsaecker bound (see the comment block
    above). Everything is evaluated pointwise at s = 0, from variables of
    the list (rho, R~, srr, srR~, sR~R~, tau, tau_R~), with R~ = R there.

    Args:
        rho : ndarray of shape (ngrids)
            total density
        R : ndarray of shape (ngrids)
            on-top ratio
        srr : ndarray of shape (ngrids)
            |rho'|^2
        sRR : ndarray of shape (ngrids)
            |R'|^2
        tau : ndarray of shape (ngrids)
            total kinetic energy density
        tau_Rt : ndarray of shape (ngrids)
            tau_R~ (see _get_tau_Rt)
        zeta : ndarray of shape (3 or 4, ngrids)
            zeta and its derivatives wrt R up to third order (third order
            only needed if deriv)
        eps_max, delta, R0 : floats
            see FT_VW_EPS_MAX and FT_VW_DELTA in otfnal.py

    Kwargs:
        deriv : bool
            if True, also return the partial derivatives of tau_zeta
        tol : float
            points with Sigma / rho <= tol * tau / rho or 1 - zeta^2 <= tol
            are left unclamped
        eps_min : float
            floor of the shoulder width, eps = eps_min + (eps_max - eps_min)
            S((R - R0) / delta). The default 0 gives the hard clip below R0;
            any eps_min > 0 makes the clamp formally C^n everywhere at the
            cost of an O(eps_min) error for single determinants that sit on
            the bound (see FT_VW_EPS_MIN in otfnal.py)
        order : integer >= 1
            order n of the smooth switching functions (see
            FT_VW_SMOOTH_ORDER in otfnal.py)

    Returns:
        tau_zeta : ndarray of shape (ngrids)
        skipped : ndarray of shape (ngrids) and dtype bool
            where tau_zeta was left unclamped because Sigma <= 0 or
            1 - zeta^2 ~ 0
        dtau_zeta : dict of ndarrays of shape (ngrids)
            only if deriv; keys are _VW_CLAMP_VARS
    '''
    z, z1, z2 = zeta[0], zeta[1], zeta[2]
    tft = z1 * tau_Rt + z2 * sRR / 8
    if deriv:
        z3 = zeta[3]
        dtz = {'rho': np.zeros_like(rho),
               'R': z2 * tau_Rt + z3 * sRR / 8,
               'srr': np.zeros_like(rho),
               'sRR': z2 / 8,
               'tau': np.zeros_like(rho),
               'tau_Rt': z1.copy()}
    tz = tft.copy()
    omz2 = 1 - z * z
    ok = omz2 > tol
    q = np.zeros_like(rho)
    q[ok] = z1[ok] * z1[ok] * sRR[ok] / omz2[ok]  # sigma_zeta,zeta/(1-zeta^2)
    X = tau / rho - srr / (8 * rho * rho) - q / 8   # X = Sigma / rho
    ok &= X > tol * np.abs(tau / rho)
    skipped = ~ok
    if not np.any(ok):
        return (tz, skipped, dtz) if deriv else (tz, skipped)

    # restrict to points where the clamp is defined
    r, R_, srr_, sRR_, tau_, X_, q_ = (v[ok] for v in (rho, R, srr, sRR, tau,
                                                        X, q))
    z_, z1_, z2_, omz2_, tft_ = (v[ok] for v in (z, z1, z2, omz2, tft))
    tref = -z_ * q_ / 4
    w = (1 + z_) / 2 + (tft_ - tref) / (2 * X_)
    S, dS = _smoothstep((R_ - R0) / delta, order)
    eps = eps_min + (eps_max - eps_min) * S
    # Shoulder widths in proportion to each spin's tMGGA share (TUNABLE
    # CHOICE; see the comment block above)
    a = eps * (1 + z_) / 2
    b = eps * (1 - z_) / 2
    c, cw, ca, cb = _vw_clamp_c(w, a, b, n=order)
    G = 2 * c - 1 - z_
    tz[ok] = tref + X_ * G
    if not deriv:
        return tz, skipped

    # Partial derivatives. Write d(.)/dv for each v in _VW_CLAMP_VARS:
    #   tau_zeta = tref + X G,  G = 2 c(w, a, b) - 1 - zeta,
    #   w = (1+zeta)/2 + (tft - tref) / (2 X)
    tau_Rt_ = tau_Rt[ok]
    z3_ = z3[ok]
    deps = (eps_max - eps_min) * dS / delta
    zero = np.zeros_like(r)
    one = np.ones_like(r)
    # primitive partials (zeta, tft, q, X, eps)
    d_z = {'R': z1_}
    d_tft = {'R': z2_ * tau_Rt_ + z3_ * sRR_ / 8, 'sRR': z2_ / 8,
             'tau_Rt': z1_}
    d_q = {'sRR': z1_ * z1_ / omz2_,
           'R': sRR_ * (2 * z1_ * z2_ / omz2_
                        + 2 * z_ * z1_ * z1_ * z1_ / (omz2_ * omz2_))}
    d_X = {'rho': -tau_ / (r * r) + srr_ / (4 * r * r * r),
           'srr': -one / (8 * r * r), 'tau': one / r}
    d_eps = {'R': deps}
    for v in _VW_CLAMP_VARS:
        dz = d_z.get(v, zero)
        dq = d_q.get(v, zero)
        dX = d_X.get(v, zero) - dq / 8
        dtref = -(dz * q_ + z_ * dq) / 4
        dw = dz / 2 + (d_tft.get(v, zero) - dtref) / (2 * X_)
        dw -= (tft_ - tref) * dX / (2 * X_ * X_)
        de = d_eps.get(v, zero)
        da = de * (1 + z_) / 2 + eps * dz / 2
        db = de * (1 - z_) / 2 - eps * dz / 2
        dG = 2 * (cw * dw + ca * da + cb * db) - dz
        dtz[v][ok] = dtref + G * dX + X_ * dG
    return tz, skipped, dtz


# --------------------------------------------------------------------------
# vW raise of the translated tau_rho
# --------------------------------------------------------------------------
# TODO(ftMGGA): prototype.
#
# The tau_zeta clamp above cannot help where Sigma <= 0, and wherever it
# saturates it switches off tau_Pi (the off-top Laplacian). The raise
# translates the off-diagonal of the spin-summed 1-RDM as well,
#
#   rho~(r+s, r-s) = rho(r+s, r-s) kappa(r, s),   kappa(r, 0) = 1,
#
# with kappa even in s, which leaves rho, its gradient, zeta, grad zeta, and
# (since zeta is still built from the REAL rho(r1,r2) and Pi) tau_zeta^ft
# unchanged, and changes only the spin-summed kinetic energy density,
#
#   tau~ = tau - rho nabla_s^2 kappa / 8 = tau + dT,
#
# so that tau_a^t + tau_b^t = tau~ instead of tau. With T = tau - tau_W, the
# unclamped vW slacks rise linearly with dT,
#
#   s_a(dT) = s_a + (1 + zeta) dT / 2,   s_b(dT) = s_b + (1 - zeta) dT / 2.
#
# In the plane of x = rho tau_zeta and T, the vW-feasible set is a wedge.
# Moving to the nearest feasible point in the metric a_x dx^2 + a_T dT^2
# raises T by the share k_s (-s_s) of the violation of the bound of spin s
# that lands on T, or, if that is not enough to make the wedge non-empty,
# by -Sigma (the apex), where
#
#   k_a = 2 (1 + zeta) / (1/rw + (1 + zeta)^2),
#   k_b = 2 (1 - zeta) / (1/rw + (1 - zeta)^2),     rw = a_x / a_T.
#
# The raise implemented here is
#
#   dT = smax(k_a g(-s_a) + k_b g(-s_b), eta tau - Sigma)
#
# where g(y) is a C^n ramp, 0 for y <= 0 and y - e/2 for y >= e (e = eta
# tau), and smax is a C^n maximum that differs from max only where its
# arguments are within e of each other (see the section "Smooth switching
# functions" above). Feasible points with Sigma >= 2 e
# are therefore not raised at all. As eta -> 0 this is the T component of
# the weighted projection wherever at most one bound is violated; where
# both are (which needs Sigma < 0), it raises T by the sum of the two face
# shares, i.e., at least as far as the projection. The
# tau_zeta clamp (_vw_clamp_tau_zeta) is then applied with tau~ in place of
# tau; it moves x onto the nearest edge of the wedge at the raised T, which
# is the x component of the projection.
#   rw = 0   : dT = max(0, -Sigma) (+ eta), the smallest raise that makes the
#              clamp possible; the clamp does the rest ("minimal raise").
#   rw = inf : dT raises T until neither bound is violated, keeping
#              tau_zeta^ft and so tau_Pi everywhere ("full raise"); dT
#              diverges as zeta -> 1, because k_b (-s_b) does.
# In between, the fraction of tau_Pi kept at a point on the b edge is
# rw (1 - zeta)^2 / (1 + rw (1 - zeta)^2), which -> 0 as zeta -> 1, so the
# raise stays finite and the clamp takes over near full polarization.
#
# TUNABLE: rw, and eta (the width of smax, and the margin by which the raised
# Sigma stays positive, as a fraction of tau). See FT_VW_RW and FT_VW_ETA in
# otfnal.py.


def _vw_raise_tau(rho, R, srr, sRR, tau, tau_Rt, zeta, rw, eta, deriv=False,
                  tol=1e-12, order=2):
    r''' The raise dT = tau~ - tau of the spin-summed kinetic energy density
    (see the comment block above), from the variables of the list
    (rho, R~, srr, srR~, sR~R~, tau, tau_R~) at s = 0.

    Args:
        rho, R, srr, sRR, tau, tau_Rt, zeta : as in _vw_clamp_tau_zeta
        rw : float or np.inf
            a_x / a_T, the cost of changing tau_zeta relative to tau~
        eta : float
            smoothing width and margin as a fraction of tau

    Kwargs:
        deriv : bool
            if True, also return the partial derivatives of dT
        tol : float
            no raise where 1 - zeta^2 <= tol or tau <= 0
        order : integer >= 1
            order n of the smooth switching functions (see
            FT_VW_SMOOTH_ORDER in otfnal.py)

    Returns:
        dT : ndarray of shape (ngrids)
        ddT : dict of ndarrays of shape (ngrids); only if deriv; keys are
            _VW_CLAMP_VARS
    '''
    dT = np.zeros_like(rho)
    ddT = {v: np.zeros_like(rho) for v in _VW_CLAMP_VARS}
    ok = (1 - zeta[0] * zeta[0] > tol) & (tau > 0) & (rho > 0)
    if not np.any(ok):
        return (dT, ddT) if deriv else dT
    r, Rr, s_rr, s_RR, t, tRt = (v[ok] for v in (rho, R, srr, sRR, tau,
                                                  tau_Rt))
    z, z1, z2 = (zeta[i][ok] for i in range(3))
    z3 = zeta[3][ok] if deriv else None
    nv = len(_VW_CLAMP_VARS)
    iv = {v: i for i, v in enumerate(_VW_CLAMP_VARS)}
    zero = np.zeros((nv, len(r)))
    # primitives and their gradients wrt _VW_CLAMP_VARS (rows)
    dz = zero.copy(); dz[iv['R']] = z1
    tft = z1 * tRt + z2 * s_RR / 8
    x0 = r * tft
    dx0 = zero.copy()
    if deriv:
        dx0[iv['rho']] = tft
        dx0[iv['R']] = r * (z2 * tRt + z3 * s_RR / 8)
        dx0[iv['sRR']] = r * z2 / 8
        dx0[iv['tau_Rt']] = r * z1
    T = t - s_rr / (8 * r)
    dTT = zero.copy()
    dTT[iv['rho']] = s_rr / (8 * r * r)
    dTT[iv['srr']] = -1 / (8 * r)
    dTT[iv['tau']] = 1
    qh = r * z1 * z1 * s_RR / 8   # rho sigma_zeta,zeta / 8
    dqh = zero.copy()
    dqh[iv['rho']] = z1 * z1 * s_RR / 8
    dqh[iv['R']] = r * 2 * z1 * z2 * s_RR / 8
    dqh[iv['sRR']] = r * z1 * z1 / 8
    zp, zm = 1 + z, 1 - z
    su = (x0 + zp * T - qh / zp) / 2
    sd = (-x0 + zm * T - qh / zm) / 2
    dsu = (dx0 + T * dz + zp * dTT - dqh / zp + qh * dz / (zp * zp)) / 2
    dsd = (-dx0 - T * dz + zm * dTT - dqh / zm - qh * dz / (zm * zm)) / 2
    u = 0.0 if np.isinf(rw) else (np.inf if rw == 0 else 1.0 / rw)
    if np.isinf(u):
        ku = kd = np.zeros_like(z)
        dku = dkd = np.zeros_like(z)
    else:
        Du, Dd = u + zp * zp, u + zm * zm
        ku, kd = 2 * zp / Du, 2 * zm / Dd
        dku = 2 * (u - zp * zp) / (Du * Du)       # d ku / d zeta
        dkd = -2 * (u - zm * zm) / (Dd * Dd)      # d kd / d zeta
    e = eta * t
    de = zero.copy(); de[iv['tau']] = eta
    cA = e - su - sd
    dcA = de - dsu - dsd
    if eta > 0:
        gu, gu_y, gu_e = _vw_ramp_g(-su, e, order)
        gd, gd_y, gd_e = _vw_ramp_g(-sd, e, order)
        cF = ku * gu + kd * gd
        dcF = (-ku * gu_y * dsu + gu * dku * dz + ku * gu_e * de
               - kd * gd_y * dsd + gd * dkd * dz + kd * gd_e * de)
        m3, aF, bA, eM = _vw_smax(cF, cA, e, order)
        dm3 = aF * dcF + bA * dcA + eM * de
    else:
        gu, gd = np.maximum(-su, 0), np.maximum(-sd, 0)
        cF = ku * gu + kd * gd
        dcF = (-ku * (gu > 0) * dsu + gu * dku * dz
               - kd * (gd > 0) * dsd + gd * dkd * dz)
        m3 = np.maximum(cF, cA)
        dm3 = np.where(cF >= cA, dcF, dcA)
    dT[ok] = m3
    if not deriv:
        return dT
    for v, i in iv.items():
        ddT[v][ok] = dm3[i]
    return dT, ddT


def _vw_enforce(rho, R, srr, sRR, tau, tau_Rt, zeta, eps_max, delta, R0,
                rw=None, eta=0.0, eps_min=0.0, order=2, deriv=False):
    r''' Enforce both vW bounds on the fully-translated spin kinetic energy
    densities: raise tau (if rw is not None; see _vw_raise_tau), then clamp
    tau_zeta at the raised tau (see _vw_clamp_tau_zeta). All smooth
    switching functions are of order n = order >= 1 (see FT_VW_SMOOTH_ORDER
    in otfnal.py).

    Returns:
        tau_zeta, tau_t : ndarrays of shape (ngrids)
            the clamped tau_zeta and the raised spin-summed tau~
        skipped : ndarray of shape (ngrids) and dtype bool
        dtau_zeta, dtau_t : dicts of ndarrays of shape (ngrids); only if
            deriv; total partial derivatives wrt _VW_CLAMP_VARS
    '''
    if int(order) != order or order < 1:
        raise ValueError('vW smoothing order must be an integer >= 1; got '
                         '{}'.format(order))
    ddT = {v: np.zeros_like(tau) for v in _VW_CLAMP_VARS}
    if rw is None:
        dT = np.zeros_like(tau)
    else:
        if deriv:
            dT, ddT = _vw_raise_tau(rho, R, srr, sRR, tau, tau_Rt, zeta, rw,
                                    eta, deriv=True, order=order)
        else:
            dT = _vw_raise_tau(rho, R, srr, sRR, tau, tau_Rt, zeta, rw, eta,
                               order=order)
    tau_t = tau + dT
    out = _vw_clamp_tau_zeta(rho, R, srr, sRR, tau_t, tau_Rt, zeta, eps_max,
                             delta, R0, deriv=deriv, eps_min=eps_min,
                             order=order)
    if not deriv:
        return out[0], tau_t, out[1]
    tz, skipped, dtz = out
    dtt = {v: ddT[v].copy() for v in _VW_CLAMP_VARS}
    dtt['tau'] += 1
    dtz_tot = {v: dtz[v] + dtz['tau'] * ddT[v] for v in _VW_CLAMP_VARS}
    dtz_tot['tau'] = dtz['tau'] * dtt['tau']
    return tz, tau_t, skipped, dtz_tot, dtt


def _libxc_mgga_chain_rule(rho_t, vxc, tau_thresh=1e-20, tau_fixed=None,
                           cap_tol=1e-6):
    r''' Make the first derivatives of a spin-polarized meta-GGA returned by
    libxc consistent with the energy that libxc actually returns.

    Before evaluating a meta-GGA, libxc (>= 5) replaces its inputs by
        tau_s -> max (tau_s, tau_threshold)
        sigma_ss -> min (sigma_ss, 8 rho_s tau_s)
        sigma_ab -> clip (sigma_ab, -(sigma_aa+sigma_bb)/2, (sigma_aa+sigma_bb)/2)
    but the derivatives it returns are those of the functional with respect
    to the replaced variables, evaluated at the replaced point. Wherever a
    replacement was active, these are not the derivatives of the returned
    energy with respect to the variables we actually passed in, which also
    need the Jacobian of the replacement. This never happens for physical
    densities, but it does for fully-translated ones. This function applies
    that chain rule, in place.

    Spin densities built from one orbital lie exactly on the boundary
    sigma_ss = 8 rho_s tau_s, where the replaced function has a kink, and
    whether libxc applies the cap there is decided by roundoff error. To
    keep the potential continuous in that case, the chain rule is only
    applied if sigma_ss > (1 + cap_tol) 8 rho_s tau_s; otherwise the libxc
    derivative (i.e., the one-sided derivative from the uncapped side) is
    kept.

    Args:
        rho_t : ndarray of shape (2,5,ngrids)
            the (translated) spin densities passed to libxc
        vxc : list of 7 ndarrays of shape (ngrids)
            (vrho_a, vrho_b, vsigma_aa, vsigma_ab, vsigma_bb, vtau_a,
            vtau_b) from libxc; modified in place

    Kwargs:
        tau_fixed : ndarray of shape (2,ngrids) and dtype bool
            where rho_t[s,4] was replaced by a constant before calling
            libxc (see eval_ot), so that its derivative is zero

    Returns:
        vxc : list of 7 ndarrays of shape (ngrids)
        ncap : integer
            number of (grid point, spin) pairs at which sigma_ss was capped
    '''
    rho_s = rho_t[:, 0]
    sigma = [(rho_t[0, 1:4] * rho_t[0, 1:4]).sum(0),
             (rho_t[0, 1:4] * rho_t[1, 1:4]).sum(0),
             (rho_t[1, 1:4] * rho_t[1, 1:4]).sum(0)]
    tau_s = np.maximum(rho_t[:, 4], tau_thresh)
    sigma_t = [None, None, None]
    sigma_t[0] = np.minimum(sigma[0], 8 * rho_s[0] * tau_s[0])
    sigma_t[2] = np.minimum(sigma[2], 8 * rho_s[1] * tau_s[1])
    vsig = [vxc[2].copy(), vxc[3].copy(), vxc[4].copy()]
    # sigma_ab clip
    s_ave = (sigma_t[0] + sigma_t[2]) / 2
    idx = np.abs(sigma[1]) > s_ave
    sgn = np.sign(sigma[1][idx])
    vsig[0][idx] += sgn * vsig[1][idx] / 2
    vsig[2][idx] += sgn * vsig[1][idx] / 2
    vsig[1][idx] = 0
    vxc[3] = vsig[1]
    # sigma_ss caps and tau floors
    ncap = 0
    for s in range(2):
        v = vsig[2 * s]
        vtau = vxc[5 + s].copy()
        vrho = vxc[s].copy()
        idx = sigma[2 * s] > (1 + cap_tol) * 8 * rho_s[s] * tau_s[s]
        ncap += np.count_nonzero(idx)
        vrho[idx] += 8 * tau_s[s, idx] * v[idx]
        vtau[idx] += 8 * rho_s[s, idx] * v[idx]
        v[idx] = 0
        vtau[rho_t[s, 4] < tau_thresh] = 0
        if tau_fixed is not None: vtau[tau_fixed[s]] = 0
        vxc[s] = vrho
        vxc[2 * (s + 1)] = v
        vxc[5 + s] = vtau
    return vxc, ncap


def _apply_tau_floor(rho_t, tau_floor, tol=1e-6):
    r''' Raise the translated kinetic energy densities to a lower bound.
    Currently the only option is tau_floor = 'vW', the von Weizsaecker
    bound

    tau_s >= sigma_ss / (8 rho_s),

    which is exact for real spin densities but is violated, sometimes by
    orders of magnitude, by fully-translated ones. Spin densities built
    from one orbital sit exactly on the bound, so to keep the potential
    from depending on roundoff error there, the floor is applied only if
    tau_s < (1 - tol) sigma_ss / (8 rho_s).

    Returns:
        rho_t : ndarray of shape (2,5,ngrids)
            copy of input with tau rows raised
        floored : ndarray of shape (2,ngrids) and dtype bool
            where the floor was applied
    '''
    if tau_floor.lower() != 'vw':
        raise NotImplementedError(f"tau_floor = {tau_floor}")
    rho_t = rho_t.copy()
    floored = np.zeros((2, rho_t.shape[-1]), dtype=bool)
    for s in range(2):
        idx = rho_t[s, 0] > 1e-15
        sigma = (rho_t[s, 1:4][:, idx] * rho_t[s, 1:4][:, idx]).sum(0)
        tau_w = sigma / (8 * rho_t[s, 0, idx])
        fl = rho_t[s, 4, idx] < (1 - tol) * tau_w
        floored[s, idx] = fl
        tau = rho_t[s, 4, idx]
        tau[fl] = tau_w[fl]
        rho_t[s, 4, idx] = tau
    return rho_t, floored


def _tau_floor_chain_rule(rho_t, vxc, floored):
    ''' Chain rule through _apply_tau_floor (vW): where tau_s was replaced
    by sigma_ss / (8 rho_s), move vtau_s onto vrho_s and vsigma_ss. Modifies
    vxc in place and returns it. '''
    for s in range(2):
        idx = floored[s]
        vtau = vxc[5 + s].copy()
        vrho = vxc[s].copy()
        vsig = vxc[2 * (s + 1)].copy()
        r = rho_t[s, 0, idx]
        sigma = (rho_t[s, 1:4][:, idx] * rho_t[s, 1:4][:, idx]).sum(0)
        vsig[idx] += vtau[idx] / (8 * r)
        vrho[idx] -= vtau[idx] * sigma / (8 * r * r)
        vtau[idx] = 0
        vxc[s], vxc[2 * (s + 1)], vxc[5 + s] = vrho, vsig, vtau
    return vxc


def _gentLDA_d_jT_op(x, rho, Pi, R, zeta):
    # On a grid, differentiate once the Jacobian
    #     d(trhoa,trhob) [fictitous densities]
    # J = ______________
    #     d(rho,Pi)      [real densities]
    # and multiply by x_(trhoa,trhob) so as to compute the nonlinear-
    # translation contribution to the second functional derivatives of
    # the on-top energy in tLDA and ftLDA.
    rho = rho[0]
    Pi = Pi[0]
    R = R[0]
    ngrid = rho.shape[-1]
    f = np.zeros((3, ngrid), dtype=x[0].dtype)

    # ab -> cs
    xm = (x[0] - x[1]) / 2.0

    # Indexing
    idx = rho > 1e-15
    rho = rho[idx]
    Pi = Pi[idx]
    xm = xm[idx]
    R = R[idx]
    zeta = zeta[:, idx]

    # Intermediates
    # R = otfnal.get_ratio (Pi, rho/2)
    # zeta = otfnal.get_zeta (R, fn_deriv=2)[1:]
    xmw = 2 * xm / rho
    z1 = xmw * (zeta[1] + 2 * R * zeta[2])

    # without further ceremony
    f[0, idx] = R * z1
    f[1, idx] = -2 * z1 / rho
    f[2, idx] = xmw * 8 * zeta[2] / rho / rho

    return f


def _tGGA_d_jT_op(x, rho, Pi, R, zeta):
    # On a grid, differentiate once the Jacobian
    #     d(trho?'.trho?') [fictitous density gradients]
    # J = ______________
    #     d(rho,Pi,|rho'|) [real densities and gradients]
    # and multiply by x_(trho?'.trho?') so as to compute the nonlinear-
    # translation contribution to the second functional derivatives of
    # the on-top energy in tGGAs.

    # Generates contributions to the first five elements
    # of the lower-triangular packed Hessian
    ngrid = rho.shape[-1]
    f = np.zeros((5, ngrid), dtype=x[0].dtype)

    # Indexing
    idx = rho[0] > 1e-15
    rho = rho[0:4, idx]
    Pi = Pi[0:1, idx]
    x = [xi[idx] for xi in x]
    R = R[0, idx]
    zeta = zeta[:, idx]

    # ab -> cs
    xcm = (x[2] - x[4]) / 2.0
    xmm = (x[2] + x[4] - x[3]) / 4.0

    # Intermediates
    sigma = (rho[1:4] * rho[1:4]).sum(0)
    rho = rho[0]
    rho2 = rho * rho
    rho3 = rho2 * rho
    rho4 = rho3 * rho

    # coefficient of dsigma dz
    xcm += 2 * zeta[0] * xmm
    f[3, idx] = -2 * xcm * R * zeta[1] / rho
    f[4, idx] = 4 * xcm * zeta[1] / rho2

    # coefficient of d^2 z
    xcm *= sigma
    f[0, idx] = 2 * xcm * R * (3 * zeta[1] + 2 * R * zeta[2]) / rho2
    f[1, idx] = -8 * xcm * (zeta[1] + R * zeta[2]) / rho3
    f[2, idx] = 16 * xcm * zeta[2] / rho4

    # coefficient of dz dz
    xmm *= 8 * sigma * zeta[1] * zeta[1] / rho2
    f[0, idx] += xmm * R * R
    f[1, idx] -= 2 * xmm * R / rho
    f[2, idx] += 4 * xmm / rho2

    return f


#   r,r
#   1,r   1,1
#   srr,r srr,1 srr,srr
#   sr1,r sr1,1 sr1,srr sr1,sr1
#   s11,r s11,1 s11,srr s11,sr1 s11,s11

def _ftGGA_d_jT_op_m2z(v, rho, zeta, srz, szz):
    # srm += srz*r
    # smm += 2srz*r*z + szz*r*r
    # 0  : r, r
    # 1  : r, z
    # 6  : srz, r
    # 7  : srz, z
    # 10 : szz, r
    ngrids = v.shape[1]
    f = np.zeros((15, ngrids), dtype=v.dtype)
    f[0] = 2 * v[4] * szz
    f[1] = 2 * v[4] * srz
    f[6] = v[3] + 2 * v[4] * zeta[0]
    f[7] = 2 * v[4] * rho
    f[10] = 2 * v[4] * rho
    assert (tuple(f[0].shape) == tuple(f[1].shape))
    assert (tuple(f[0].shape) == tuple(f[6].shape))
    assert (tuple(f[0].shape) == tuple(f[10].shape))
    return f


def _ftGGA_d_jT_op_z2R(v, zeta, srP, sPP):
    # z = z[0]
    # srz = srP*z[1]
    # szz = sPP*z[1]**2
    # 2  : P, P
    # 7  : srP, P
    # 11 : sPP, P
    ngrids = v.shape[1]
    f = np.zeros((15, ngrids), dtype=v.dtype)
    f[2] = 2 * v[4] * sPP * (zeta[3] * zeta[1] + zeta[2] * zeta[2])
    f[2] += v[1] * zeta[2] + v[3] * srP * zeta[3]
    f[7] = v[3] * zeta[2]
    f[11] = 2 * v[4] * zeta[1] * zeta[2]
    assert (tuple(f[2].shape) == tuple(f[7].shape))
    assert (tuple(f[2].shape) == tuple(f[11].shape))
    return f


def _ftGGA_d_jT_op_R2Pi(v, rho, Pi, srr, srP, sPP):
    # R = 4Pi/(r**2) = Pi*d[0]
    # srR = srP*d[0] + srr*Pi*d[1]
    # sRR = sPP*d[0]**2 + 2*Pi*d[1]*srP*d[0] + srr*(Pi*d[1])**2
    #        d^n(d[0])
    # d[n] = ---------
    #          dr^n
    ngrids = v.shape[-1]
    f = np.zeros((15, ngrids), dtype=v.dtype)
    d = np.zeros((4, ngrids), dtype=v.dtype)
    idx = np.abs(rho) > 1e-15
    d[0, idx] = 4 / rho[idx] / rho[idx]
    d[1, idx] = -2 * d[0, idx] / rho[idx]
    d[2, idx] = -3 * d[1, idx] / rho[idx]
    d[3, idx] = -4 * d[2, idx] / rho[idx]
    # rho, rho
    f[0] = v[1] * Pi * d[2]
    f[0] += v[3] * (srP * d[2] + srr * Pi * d[3])
    f[0] += 2 * v[4] * sPP * (d[2] * d[0] + d[1] * d[1])
    f[0] += 2 * v[4] * srP * Pi * (3 * d[2] * d[1] + d[3] * d[0])
    f[0] += 2 * v[4] * srr * Pi * Pi * (d[3] * d[1] + d[2] * d[2])
    # rho, Pi
    f[1] = v[1] * d[1] + v[3] * srr * d[2]
    f[1] += 2 * v[4] * srP * (d[2] * d[0] + d[1] * d[1])
    f[1] += 4 * v[4] * srr * Pi * d[2] * d[1]
    # Pi, Pi
    f[2] = 2 * v[4] * srr * d[1] * d[1]
    # rho, rr
    f[3] = v[3] * Pi * d[2] + 2 * v[4] * Pi * Pi * d[2] * d[1]
    # Pi, rr
    f[4] = v[3] * d[1] + 2 * v[4] * Pi * d[1] * d[1]
    # rho, rP
    f[6] = v[3] * d[1] + 2 * v[4] * Pi * (d[2] * d[0] + d[1] * d[1])
    # Pi, rP
    f[7] = 2 * v[4] * d[0] * d[1]
    # rho, PP
    f[10] = 2 * v[4] * d[0] * d[1]
    for row in f[1:]:
        if hasattr(row, 'shape'):
            assert (tuple(row.shape) == tuple(f[0].shape))
    return f


def _ftGGA_d_jT_op(v, rho, Pi, R, zeta):
    # raise NotImplementedError ("Second density derivatives for fully-"
    #    "translated GGA functionals")
    # Generates contributions to the first five elements,
    # then 6,7, then 10,11
    # of the lower-triangular packed Hessian
    # (I.E., no double gradient derivatives)
    # for the terms added in the fully-translated extension of tGGA

    # ab -> cs
    vcm = (v[2] - v[4]) / 2.0
    vmm = (v[2] + v[4] - v[3]) / 4.0
    v[3] = vcm
    v[4] = vmm
    v = np.asarray(v)

    # Intermediates
    srr = (rho[1:4, :] * rho[1:4, :]).sum(0)
    srP = (rho[1:4, :] * R[1:4, :]).sum(0)
    sPP = (R[1:4, :] * R[1:4, :]).sum(0)
    srz = srP * zeta[1]
    szz = sPP * zeta[1] * zeta[1]

    # cs -> rho, zeta
    f = _ftGGA_d_jT_op_m2z(v, rho[0], zeta, srz, szz)
    v = _ftGGA_jT_op_m2z(v, rho[0], zeta, srz, szz)

    # rho, zeta -> rho, R
    # The for loops here are because I'm guessing that repeated
    # initialization of large arrays to zero is slower than a short,
    # shallow Python loop
    f = _jT_f_j(f, _ftGGA_jT_op_z2R, zeta, srP, sPP)
    f += _ftGGA_d_jT_op_z2R(v, zeta, srP, sPP)
    v = _ftGGA_jT_op_z2R(v, zeta, srP, sPP)

    # rho, R -> rho, Pi
    srP = (rho[1:4, :] * Pi[1:4, :]).sum(0)
    sPP = (Pi[1:4, :] * Pi[1:4, :]).sum(0)
    f = _jT_f_j(f, _ftGGA_jT_op_R2Pi, rho, R, srr, srP, sPP)
    f += _ftGGA_d_jT_op_R2Pi(v, rho[0], Pi[0], srr, srP, sPP)

    return f
