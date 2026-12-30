# Gridded test data

W7-X in its standard coil configuration, matching the bundled
`equilibrium/data/w7x.json`. Both files share one grid: 48 x 48 nodes on
R in [4.4, 6.6] m and Z in [-1.2, 1.2] m, 36 planes per field period (nfp = 5).

- `w7x_vacuum_mgrid.nc`: vacuum field in the MAKEGRID format, one coil group to be used
  with `extcur = [1.0]`. Computed with `vmecpp.MagneticFieldResponseTable` from VMEC++'s
  W7-X coil file (`coils.w7x`), with currents per turn of
  `[13000, 13260, 14040, 12090, 10959, 0, 0] * -1.847 / 1.74` A.
- `w7x_hint.fort23.gz`: last snapshot of a HINT run in HINT's own format (Fortran
  unformatted: step, time, dimensions, bounds, B, velocity, normalised pressure), with the
  velocity zeroed to save space. It was
  started from the free-boundary VMEC++ equilibrium of `w7x.json` in that coil field,
  with `phiedge = -1.847` Wb, on-axis beta 7.3 %, 80 outer steps.
- `wout_w7x_vacuum.nc.gz`: free-boundary VMEC++ equilibrium of `w7x.json` in
  `w7x_vacuum_mgrid.nc` with `extcur = [1.0]`, `phiedge = -1.847` Wb, zero pressure and
  current, `ns_array = [13, 25]`.
