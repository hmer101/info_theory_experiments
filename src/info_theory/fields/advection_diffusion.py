"""One explicit timestep of the advection-diffusion equation on a 2-D or 3-D grid.

Solves, for a concentration field c stored as an (ny, nx) or (ny, nx, nz) array,
    dc/dt = kappa * (d2c/dx2 + d2c/dy2) + kappa_z * d2c/dz2 - ux * dc/dx - uy * dc/dy (+ noise)
with constant horizontal current (ux, uy), horizontal diffusivity kappa and
vertical diffusivity kappa_z (3-D only; no vertical current), using:
    - forward Euler in time,
    - central differences for diffusion,
    - first-order upwind differences for advection (difference taken from the
      side the flow comes from, which keeps the scheme stable and non-oscillating),
    - periodic neighbour lookup in the interior,
    - an "edge clamp": after the update every edge row/column (and, in 3-D,
      the bottom/top layer) is overwritten by its inner neighbour. This
      approximates a zero-flux (Neumann) boundary and also discards the
      periodic wrap-around at the edges.

Rows are the y index (i), columns the x index (j) and pages the z index (k).
A 2-D field is stepped as one layer (nz = 1), which has no vertical term.
The loop body is compiled with numba for speed.

The scheme is explicit, so dt must be small enough for stability (roughly
dt*(kappa*(2/dx^2 + 2/dy^2) + kappa_z*2/dz^2) <= 1 and |u|*dt/dx <= 1 per axis). The step does not check stability.
"""
from numba import njit
import numpy as np


def step_advection_diffusion(c, ux, uy, kappa, dx, dy, dt, noise_matrix, kappa_z=0.0, dz=1.0):
    """Original Python Euler step, including its historical boundary-cell copying.

    Args:
        c: (ny, nx) or (ny, nx, nz) concentration field at the current time.
        ux, uy, kappa: current velocity components and horizontal diffusivity.
        dx, dy, dt: grid spacing and timestep.
        noise_matrix: additive process noise for this step, either a scalar
            (added everywhere, usually 0) or an array of c's shape.
        kappa_z, dz: vertical diffusivity and spacing (3-D only; unused for a
            2-D field).

    Returns:
        New array of c's shape with the field one timestep later. Noise is
        added before the edge clamp, so noise on edge cells is overwritten.
    """
    c = np.asarray(c, dtype=float)
    if c.ndim not in (2, 3):
        raise ValueError('step_advection_diffusion expects a (ny, nx) or (ny, nx, nz) field')
    volume = np.ascontiguousarray(c if c.ndim == 3 else c[..., None])
    # Split scalar vs array noise here, because numba needs fixed argument types.
    if np.isscalar(noise_matrix) or np.ndim(noise_matrix) == 0:
        noise_scalar, noise, has_noise_array = float(noise_matrix), np.zeros((1, 1, 1)), False
    else:
        noise_scalar, has_noise_array = 0.0, True
        noise = np.ascontiguousarray(np.reshape(np.asarray(noise_matrix, dtype=float), volume.shape))
    out = _step(volume, float(ux), float(uy), float(kappa), float(kappa_z), float(dx), float(dy),
                float(dz), float(dt), noise_scalar, noise, has_noise_array)
    return out if c.ndim == 3 else out[..., 0]


@njit(cache=False)
def _step(c, ux, uy, kappa, kappa_z, dx, dy, dz, dt, noise_scalar, noise, has_noise_array):
    """Numba kernel for one step on (ny, nx, nz); `noise` is used only if has_noise_array."""
    ny, nx, nz = c.shape
    out = np.empty_like(c)
    dx2 = dx ** 2
    dy2 = dy ** 2
    dz2 = dz ** 2
    # Layer loop outermost: for a 2-D field (nz == 1) the i, j loops are the original 2-D kernel.
    for k in range(nz):
        kp = k + 1 if k + 1 < nz else 0
        km = k - 1 if k > 0 else nz - 1
        for i in range(ny):
            ip = (i + 1) % ny
            im = (i - 1) % ny          # circshift(c,[1,0]) neighbour
            for j in range(nx):
                jp = (j + 1) % nx
                jm = (j - 1) % nx      # circshift(c,[0,1]) neighbour
                cijk = c[i, j, k]
                # Diffusion: central differences
                cxx = (c[i, jp, k] - 2 * cijk + c[i, jm, k]) / dx2
                cyy = (c[ip, j, k] - 2 * cijk + c[im, j, k]) / dy2
                czz = 0.0  # nz == 1 (2-D): no vertical neighbours
                if nz > 1:
                    czz = (c[i, j, kp] - 2 * cijk + c[i, j, km]) / dz2
                # Advection: upwind
                if ux >= 0:
                    cx = (cijk - c[i, jm, k]) / dx
                else:
                    cx = (c[i, jp, k] - cijk) / dx
                if uy >= 0:
                    cy = (cijk - c[im, j, k]) / dy
                else:
                    cy = (c[ip, j, k] - cijk) / dy
                # Forward Euler update
                v = cijk + dt * (kappa * (cxx + cyy) + kappa_z * czz - ux * cx - uy * cy)
                # process noise
                if has_noise_array:
                    v = v + noise[i, j, k]
                else:
                    v = v + noise_scalar
                out[i, j, k] = v
    # Zero-flux at boundaries (just clamp edges).
    # Copy rows first, then columns, then layers.
    for j in range(nx):
        for k in range(nz):
            out[0, j, k] = out[1, j, k]
            out[ny - 1, j, k] = out[ny - 2, j, k]
    for i in range(ny):
        for k in range(nz):
            out[i, 0, k] = out[i, 1, k]
            out[i, nx - 1, k] = out[i, nx - 2, k]
    if nz > 1:
        for i in range(ny):
            for j in range(nx):
                out[i, j, 0] = out[i, j, 1]
                out[i, j, nz - 1] = out[i, j, nz - 2]
    return out
