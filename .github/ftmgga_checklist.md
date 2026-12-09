# ftMGGA prototype checklist

TODO(ftMGGA): this file and `.github/workflows/ftmgga_gate.yml` exist only to
stop prototype code from being merged into pyscf/pyscf. On pyscf/pyscf (i.e.,
on an upstream PR), the gate fails while any box below is unchecked or any
`TODO(ftMGGA)` marker remains outside these two files. On forks it is skipped.

- [ ] Negative translated tau: decide on a treatment (clamp, reformulate, ...)
      and remove the `FtMGGAPrototypeWarning` about it in
      `ftransfnal.get_rho_translated`
- [ ] Validate (or refit) the smoothing of zeta(r,s) = Z(R~), R~ = R + 2(1-K),
      which currently reuses the 1D ft polynomial
- [ ] Laplacian-dependent MGGAs: translate the Laplacian row properly, or
      raise `NotImplementedError` for them
- [ ] Unit test: single-determinant limit of the translated tau
- [ ] Effective potentials, feff, and gradients with ftMGGA either work and are
      tested, or raise `NotImplementedError` with a clear message
- [ ] Remove the "PROTOTYPE" warning in `otfnal._sanity_check_ftot` and the
      `FtMGGAPrototypeWarning` class
- [ ] Delete this file and `.github/workflows/ftmgga_gate.yml`
