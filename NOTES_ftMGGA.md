# ftMGGA-auto: notes for review

Written by Claude Code during an unattended session on 2026-12-09, working through
the "Coding plan" of `~/Research/papers/offtop/derivation.tex` from where commit
448ad2946 left off. Nothing here has been independently verified by the user.
TODO(ftMGGA): delete this file before any upstream PR.

## What was done

Item 1 of the plan (energies) was already in place. Item 2 (functional derivatives and
effective potentials for L-PDFT) is implemented and tested. Item 3 (L-PDFT runs) is in
`~/Calculations/possible_lpdft_bug/ftMGGA_auto/`.

1. `tfnal_derivs`: `_ftMGGA_jT_op` with steps `_m2z`, `_z2R`, `_R2Pi` that follow the
   `L_{rho m} -> L_{rho zeta} -> L_{rho R~} -> L_{rho Pi}` chain of the derivation and
   mirror the `_ftGGA_jT_op_*` functions. The packed `vot` basis for ftMGGA is
   `(rho, Pi, |rho'|^2, rho'.Pi', |Pi'|^2, tau, tau_Pi)` (7 rows), and the unpacked one
   is `vrho = (vrho, vrho' x3, vtau)` and `vPi = (vPi, vPi' x3, vtau_Pi)`.
   `_get_tau_Rt` holds the `tau_R~` formula (the same as `ftransfnal._get_tau_zeta_terms`).
2. `ftransfnal._jT_op_mgga`: does the LDA, tGGA and ftGGA pieces with the existing
   functions, then adds all of the tau rows from `_ftMGGA_jT_op`.
   `transfnal._tmetaGGA_jT_op` is not used for ft, because its row 3 is tau while row 3 of
   the ft basis is `rho'.Pi'`.
3. `pdft_eff`: the tau_Pi kernel row adds `1/2 vtau_Pi nabla(pq).nabla(rs)` to
   `get_eff_2body` (folded into rows 1:4 of `eff_ao`, so `get_eff_2body` itself did not
   change). In `_ERIS`:
   - `vhf_c` (and `vhf_a` in `paaa_only` mode) use the new `_contract_eff_rho_jk`, which
     adds the exchange-like part `-K/2`, no longer equal to `J/2`:
     `1/2 vtau (3/4 rho'.nabla(pq) - 1/2 rho nabla p.nabla q - tau pq)`.
   - `ppaa` is no longer `papa.transpose(0,2,1,3)`. In full mode it gets a correction from
     `_get_ppaa_tau_corr`, which loops over (u,v) pairs and does GEMMs with nao^1 memory per
     grid point. In `paaa_only` and `aaaa_only` modes it costs nothing extra (see the
     comment in `_finalize`).
   - `k_pc = j_pc + 1/2 int vtau |p nabla i - i nabla p|^2`.
4. `pdft_veff.kernel` and `lazy_kernel` now pass `with_lapl=False` to `otpd`. They build rho
   without the Laplacian, so the old default would have failed an assertion for `Pi_deriv=2`.
5. Laplacian-dependent functionals (e.g. `ftMGGA_X_BR89,`) raise `NotImplementedError`
   in `_sanity_check_ftot`. Second derivatives (`fot`, so feff and nuclear gradients)
   already raised `NotImplementedError("Meta-GGA functional Hessians")` for all MGGAs, which
   still holds.

## Judgement calls (please review)

### A. LiBXC input sanitisation and the derivatives (`_libxc_mgga_chain_rule`)

LiBXC 7.1.2 replaces meta-GGA inputs before evaluating them: `tau -> max(tau, thr)`,
`sigma_ss -> min(sigma_ss, 8 rho_s tau_s)`, and `sigma_ab` is clipped to
`+-(sigma_aa+sigma_bb)/2`. It then returns the derivatives at the replaced point, which are
not the derivatives of the energy it returns wherever a replacement was active. I checked
this by finite differences at rho_a=0.1, sigma_aa=0.02, tau_a=0.01: LiBXC returns
`d/d grad_x = -0.066` against a true value of 0, and `vtau = -1.758` against a true value of
`vtau + 8 rho vsigma = -1.945`. Physical densities never trigger this, but fully-translated
ones do, and often: on a (3,1) CAS(4e,4o) LiH state the sigma_bb cap was active at 7796 of
11010 grid points (rho > 1e-4).

I applied the chain rule through the replacements, only for ft functionals (flag
`ftransfnal._libxc_mgga_chain_rule = True`), so energies and potentials agree. tMGGA is
unchanged.

**Kink at the boundary:** a spin density made from one orbital (e.g. the beta core of a
high-spin determinant, which ft reproduces exactly) lies exactly on `sigma = 8 rho tau`.
Roundoff then decides whether the cap is active, and the potential jumped by about 1.2 in
`vrho` from a 1e-13 relative perturbation of the density. So the chain rule is applied
only where `sigma_ss > (1 + 1e-6) 8 rho_s tau_s`. Otherwise LiBXC's own derivative is kept,
i.e. the one-sided derivative from the uncapped side, which is what KS-DFT codes
effectively use.

The τ=1e-15 fudge that `eval_ot` already applied (one spin's tau < 1e-15 while the other's
is not) now also zeroes that spin's `vtau`, since the fudged value is a constant.

**Not decided (checklist item 1 still unchecked), but there is now evidence:** should
the *energy* keep LiBXC's sigma cap, or raise tau_t to the von Weizsäcker value
`sigma_t/(8 rho_t)`, which is an exact constraint? I implemented the second as an
**opt-in**, `ftransfnal.tau_floor = 'vW'` (`tfnal_derivs._apply_tau_floor` plus its chain
rule, with the same 1e-6 band). The default stays `None`, i.e. LiBXC's cap, so the energies
of commit 448ad2946 are unchanged.

The evidence comes from the LiF L-PDFT scan
(`~/Calculations/possible_lpdft_bug/ftMGGA_auto/lif_curve.py`). With the default, L-ftM06L
at R = 4.0 Å is 90 kcal/mol below L-tM06L, against a smooth 27 kcal/mol at the
neighbouring points, and the gap is 134 kcal/mol where L-tM06L gives 6.6. I traced it to
about four grid points in the zeta smoothing window (R ≈ 0.947), where tau_b^t ≈ 5e-7 but
tau_W,b ≈ 6e-4. There vtau_Pi ≈ ±1e5 and vPi ≈ ±6e5, and the signs flip between two
SA-CASSCF solutions that differ by 1e-6 Eh. The SA-density E_ot agrees to 3e-6, so it is
the linearisation that breaks. With `tau_floor = 'vW'` the curve is smooth (R = 4.0:
offset −28.1 kcal/mol, gap 9.1). V3+ L-ftM06L is unchanged by the floor (1639.6 cm^-1).
**My recommendation is to make 'vW' the default**, but that changes energies, so it is your
call.

### B. Conditioning near full polarisation

Where zeta -> 1, `tau_b^t = (tau - tau_m~)/2` is a near-total cancellation, and M06-L's
`vtau_b` and `vsigma_bb` diverge as tau_b -> 0 (for example `vtau = 2336` at tau = 1e-6).
Pointwise finite differences of the energy do not converge at many such points; they do at
well-conditioned points. The integrated tests (below) pass anyway, so I left it alone.

### C. Things I deliberately did not do

- No change to `contract_vot` (L-PDFT gradients only; MGGA gradients are unsupported).
- `get_eff_2body(..., aosym='s4')` crashes in `_contract_ao1_ao2`'s `symm` branch. This
  predates the branch and nothing calls it (everything uses `aosym=1`/`'s1'`), so it is
  noted but not fixed.
- L-PDFT built on a CASCI parent (`mcpdft.CASCI(...).multi_state(..., 'lin')`) crashes in
  `lpdft.dump_chk` (`'LINPDFT' object has no attribute 'chk_ci'`). This predates the
  branch, is not ftMGGA-specific, and is not fixed; the scripts use CASSCF parents instead.
- No new `ppaa` laziness: L-PDFT energies never use `ppaa`, but full mode now computes the
  correction anyway.

## Results (details in `~/Calculations/possible_lpdft_bug/ftMGGA_auto/README.md`)

- **V3+ 10 triplets (the target table, def2-TZVP):** L-ftM06L puts 3P 1639.6 cm^-1 above
  3F, with both terms exactly degenerate. L-tM06L gives 0 for everything, and CASSCF gives
  16448.2. The same-spin interaction is restored, but it is only about 10% of the CASSCF
  splitting.
- **LiF:** see judgement call A. With the vW floor, L-ftM06L tracks L-tM06L with a roughly
  constant −27 kcal/mol offset and similar gaps.
- **[Fe(H2O)6]2+ (6,5) spin gap: not done.** Both default-guess ROHF solutions are
  charge-transfer states (HS: d10 with ligand-hole SOMOs; LS 340 kcal/mol below HS), so
  the CASSCF(6,5) built on them is meaningless. It needs a proper Fe(II) d6 initial guess;
  see the README.

## Checklist status (my read; `.github/ftmgga_checklist.md` is untracked and I did not edit it)

- Negative translated tau: **open**. Derivatives are now consistent for either treatment;
  the energy treatment is your decision (see A).
- Smoothing of zeta(r,s): **open**. The LiF outlier sits in the smoothing window, so
  the smoothing is implicated too.
- Laplacian MGGAs: **can be checked**; they now raise `NotImplementedError`.
- Single-determinant unit test: **can be checked** (`test_ftmgga.test_single_det_limit`).
- Potentials work and are tested, and feff/gradients raise: **can be checked**. Second
  derivatives raise `NotImplementedError("Meta-GGA functional Hessians")` from
  `tfnal_derivs.eval_ot`, as they already did for all MGGAs.
- Remove the PROTOTYPE warning: open (it depends on the two open items above).

## Tests

- New file `pyscf/mcpdft/test/test_ftmgga.py`:
  - single-determinant limit of the translated rho, grad and tau (all rows exact to 1e-8
    where R < R0);
  - `jT_op` against finite differences of `get_rho_translated`;
  - `_libxc_mgga_chain_rule` against finite differences of the LiBXC M06-L energy;
  - **(pq|rs) != (ps|rq) for ftM06L, and = to 1e-10 for tM06L** (aaaa, ppaa and k_pc/j_pc);
  - Laplacian functional guard;
  - `fot` guard.
- Single-state check: with weights (1,0), the L-PDFT H_00 equals the MC-PDFT energy of
  state 0 to about 1e-14 for tM06L, ftM06L and ftPBE. This is only a plumbing check,
  because `hconst` makes it hold by construction.
- With `tau_floor = 'vW'`, `test_de` and the `_ERIS` comparison also pass
  (`test_ftmgga.test_tau_floor_chain_rule` tests the floor's chain rule).
- `test_pdft_veff.py`: `ftM06L` added to `test_de` and `test_veff_ao2mo`.
  - `test_de` (energy gradient from veff1/veff2 against finite differences of the
    MC-PDFT energy) passes for H2 and LiH, singlet and triplet. Sabotaging the tau_Pi
    potential by a factor of 1.5 makes all four fail with relative errors of 0.35-9.
  - `test_veff_ao2mo` (the `_ERIS` build against `lazy_kernel` -> `mc_ao2mo._ERIS`): every
    term matches to about 1e-14.

Scratch scripts are in `/tmp/claude-1000/-home-herme068-gits-pyscf-ftMGGA/e9225880-a619-4af5-b735-8c496a113e34/scratchpad/`
(`fd_vot.py`, `fd_jac.py`, `check_veff.py`, `check_de.py`, `sens.py`, `libxc_cap.py`).
That folder may be cleared on reboot.
