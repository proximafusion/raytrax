---
icon: lucide/magnet
---

# Loading a MHD Equilibrium

One of the inputs to Raytrax is a [`MagneticConfiguration`][raytrax.equilibrium.interpolate.MagneticConfiguration], which is a grid in cylindrical coordinates holding the values of the magnetic field $\vec{B}$, the effective minor radius $\rho$, and some other geometric quantities. Raytrax can compute this configuration from a magnetohydrodynamic (MHD) equilibrium.

Raytrax loads equilibria from the [VMEC++](https://proximafusion.github.io/vmecpp/) code, a modern implementation of the widely used VMEC code for computing stellarator equilibria, or directly from fields on a cylindrical grid.

!!! info
    Support for Tokamak equilibria is planned for a future release.

### Using VMEC++

To instantiate a magnetic configuration from a VMEC++ equilibrium, you need a `vmecpp.VmecWOut` object, which can be either obtained by running VMEC++ on an input file, or by loading an existing equilibrium file in NetCDF "wout" format (created with VMEC++ or the original VMEC).

Example for loading an existing wout file:

```python
import vmecpp

vmec_wout = vmecpp.VmecWOut.from_wout_file("w7x.nc")
```

Alternatively, you can run VMEC++ on an input file yourself:

```python
import vmecpp

vmec_input = vmecpp.VmecInput.from_file("input.w7x")
vmec_output = vmecpp.run(vmec_input)
vmec_wout = vmec_output.wout
```

For more options and details, see the [VMEC++ documentation](https://proximafusion.github.io/vmecpp/).


Once you have the `VmecWOut` object, you can create a [`MagneticConfiguration`][raytrax.equilibrium.interpolate.MagneticConfiguration] from it:

```python
mag_conf = raytrax.MagneticConfiguration.from_vmec_wout(vmec_wout)
```

#### Tuning grid resolution

The ray tracer operates on a cylindrical grid $(R, \phi, Z)$. At each grid node, the import solves for the VMEC flux coordinates $(\rho, \theta)$ of the node in its $\phi$ plane with Newton's method and evaluates $\rho$ and $\boldsymbol{B}$ from the Fourier series there, so the values at the nodes are exact. A coarser sampling of the flux surfaces up to $\rho = 1.2$ fixes the $R$ and $Z$ extent of the grid. Both are controlled via [`VmecGridResolution`][raytrax.equilibrium.interpolate.VmecGridResolution]:

```python
grid = raytrax.VmecGridResolution(
    cylindrical=raytrax.CylindricalGridResolution(
        n_r=60,  # R points on the output cylindrical grid
        n_z=70,  # Z points on the output cylindrical grid
        n_phi=64,  # toroidal planes on the output cylindrical grid
        n_rho_profile=200,  # points for the 1-D dV/dρ profile
    ),
    n_rho=50,  # flux surfaces sampled for the grid extent
    n_theta=60,  # poloidal points sampled for the grid extent
)
mag_conf = raytrax.MagneticConfiguration.from_vmec_wout(vmec_wout, grid=grid)
```

The defaults (`n_r=95`, `n_z=105`, `n_phi=50`, `n_rho=40`, `n_theta=45`) are adequate for most stellarator geometries. The accuracy of the ray tracer is set by the cylindrical grid. Between its nodes, $\boldsymbol{B}$ and $\rho^2$ are interpolated with Catmull-Rom splines, which have continuous first derivatives, so gradients through the ray tracer are correct. Refining it costs memory and import time, which scale roughly as $n_r \cdot n_\phi \cdot n_z$. `n_rho` and `n_theta` only set the extent of the grid and have little effect on accuracy.

### From fields on a grid

Codes that solve for the field on a cylindrical grid, such as HINT, and vacuum fields from MAKEGRID need no Fourier representation: pass the arrays to [`from_cylindrical_grid`][raytrax.equilibrium.interpolate.MagneticConfiguration.from_cylindrical_grid].

```python
mag_conf = raytrax.MagneticConfiguration.from_cylindrical_grid(
    r=r,  # uniformly spaced R nodes
    phi=phi,  # [0, pi/nfp] or [0, 2 pi/nfp), see below
    z=z,  # uniformly spaced, symmetric about Z = 0
    magnetic_field=b_rphiz,  # (n_r, n_phi, n_z, 3): B_R, B_phi, B_Z in T
    rho=rho,  # (n_r, n_phi, n_z), NaN where there is no flux label
    nfp=nfp,
)
```

With `phi` on the half field period $[0, \pi/n_{fp}]$ the configuration is taken to be stellarator symmetric; on the whole field period $[0, 2\pi/n_{fp})$ no symmetry is assumed. $\rho$ has to be supplied: a field on a grid carries no flux coordinates. For an MHD code it can come from any flux label, e.g. the toroidal flux enclosed by the pressure contours in HINT; for a vacuum field, from the flux surfaces of a VMEC equilibrium in that field.
