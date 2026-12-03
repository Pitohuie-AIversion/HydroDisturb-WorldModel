"""One-sided normal flux estimates on the lateral surface of a Cartesian-grid cylinder."""

from dataclasses import dataclass
from math import ceil, pi

import numpy as np

from flow3d.contracts import PhysicsContractError


_METHOD = "circular_sidewall_midpoint_quadrature_with_fluid_only_local_affine_velocity"
_NORMAL = "solid_to_fluid"


@dataclass(frozen=True)
class CylinderWallQuadrature:
    """Static geometry and fluid-only weights reusable for every field on the same grid."""

    shape: tuple[int, int, int]
    reason: str | None = None
    xy_indices: np.ndarray | None = None
    weights: np.ndarray | None = None
    normals_xy: np.ndarray | None = None
    surface_area_m2: float | None = None

    def _trace(self, field):
        f = np.asarray(field)
        if f.shape != (4, *self.shape):
            raise PhysicsContractError("wall flux requires an SI field [4,Z,Y,X] on its prepared grid")
        velocity = np.zeros((self.shape[0], len(self.weights)), dtype=np.float64)
        for component in (0, 1):
            values = f[component].reshape(self.shape[0], -1)[:, self.xy_indices]
            if not np.isfinite(values).all():
                raise PhysicsContractError("wall velocity stencil contains non-finite fluid values")
            wall_value = np.einsum("zak,ak->za", values, self.weights, dtype=np.float64)
            velocity += wall_value * self.normals_xy[:, component]
        return velocity

    def measure(self, field_4ch, reference_4ch=None):
        """Integrate signed/absolute SI volume flux with optional same-surface CFD comparison."""
        result = {
            "status": "unavailable" if self.reason else "estimated",
            "reason": self.reason, "method": _METHOD, "normal_orientation": _NORMAL,
            "azimuth_samples": len(self.weights) if self.weights is not None else None,
            "spanwise_slabs": self.shape[0] if self.reason is None else None,
            "surface_area_m2": self.surface_area_m2, "signed_flux_m3_s": None, "absolute_flux_m3_s": None,
            "reference_signed_flux_m3_s": None, "reference_absolute_flux_m3_s": None,
            "normal_velocity_rmse_m_s": None,
        }
        if self.reason:
            return result
        velocity = self._trace(field_4ch)
        result.update(signed_flux_m3_s=float(self.surface_area_m2 * velocity.mean()),
                      absolute_flux_m3_s=float(self.surface_area_m2 * np.abs(velocity).mean()))
        if reference_4ch is not None:
            truth = self._trace(reference_4ch)
            result.update(reference_signed_flux_m3_s=float(self.surface_area_m2 * truth.mean()),
                          reference_absolute_flux_m3_s=float(self.surface_area_m2 * np.abs(truth).mean()),
                          normal_velocity_rmse_m_s=float(np.sqrt(np.mean((velocity - truth) ** 2))))
        return result


def prepare_cylinder_wall(fluid_mask, sdf_over_d, spacing_zyx_m, cylinder_diameter_m):
    """Locate a complete circular SDF=0 contour and prepare a fluid-side velocity trace.

    The cylinder must be straight along Z. Each sampled Z centre represents a slab of
    width dz. Only the circumference of those slabs contributes to the area. The zero
    level set may lie between velocity samples, so the estimate uses planar affine
    extrapolation from neighbouring fluid centres on the outer side of each tangent.
    """
    mask, sdf = np.asarray(fluid_mask), np.asarray(sdf_over_d)
    if (mask.ndim != 3 or min(mask.shape) < 1 or sdf.shape != mask.shape or not np.isfinite(sdf).all()
            or not np.all((mask == 0) | (mask == 1))):
        raise PhysicsContractError("expected a finite SDF/D and binary fluid mask on the same [Z,Y,X] grid")
    spacing = np.asarray(spacing_zyx_m, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise PhysicsContractError("wall flux requires three positive finite SI spacings (dz,dy,dx)")
    dz, dy, dx = spacing
    if cylinder_diameter_m is None:
        return CylinderWallQuadrature(mask.shape, reason="missing cylinder diameter in metres")
    diameter = float(cylinder_diameter_m)
    if not np.isfinite(diameter) or diameter <= 0:
        raise PhysicsContractError("cylinder diameter must be finite and positive")
    radius = diameter / 2
    nz, ny, nx = mask.shape
    if not (np.all(mask == mask[0]) and np.allclose(sdf, sdf[0], rtol=1e-6, atol=1e-7)):
        return CylinderWallQuadrature(mask.shape, reason="cylinder cross section changes along Z")
    solid = mask[0] == 0
    if not solid.any() or solid.all():
        return CylinderWallQuadrature(mask.shape, reason="no resolved solid-fluid interface")
    if solid[0].any() or solid[-1].any() or solid[:, 0].any() or solid[:, -1].any():
        return CylinderWallQuadrature(mask.shape, reason="cylinder intersects the transverse ROI boundary")
    if diameter < 4 * max(dx, dy):
        return CylinderWallQuadrature(mask.shape, reason="fewer than four transverse cells across the diameter")

    # Near the wall, distance to the cylinder axis is D*(SDF/D+1/2).
    # Squared distances give a linear fit for the axis coordinates. Fit relative
    # to the obstacle, in radii, to avoid dependence on the global mesh origin.
    signed_distance = sdf[0].astype(np.float64)
    if np.any(solid & (signed_distance > 0)) or np.any(~solid & (signed_distance < 0)):
        return CylinderWallQuadrature(mask.shape, reason="fluid mask disagrees with the signed-distance orientation")
    band = np.abs(signed_distance) <= min(0.35, 2 * max(dx, dy) / diameter)
    iy, ix = np.nonzero(band)
    if len(ix) < 6 or not solid[band].any() or solid[band].all():
        return CylinderWallQuadrature(mask.shape, reason="insufficient near-interface signed distances")
    oy, ox = np.nonzero(solid)
    cy0, cx0 = oy.mean() * dy, ox.mean() * dx
    x = (ix * dx - cx0) / radius
    y = (iy * dy - cy0) / radius
    design = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    target = x**2 + y**2 - (1 + 2 * signed_distance[band])**2
    centre, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    cx, cy = cx0 + centre[0] * radius, cy0 + centre[1] * radius
    radial_distance = np.hypot(np.arange(nx) * dx - cx, (np.arange(ny) * dy - cy)[:, None]) - radius
    tolerance = 0.05 * min(dx, dy)  # Reject noncircular contours differing by over 1/20 of a cell.
    if (rank != 3 or np.max(np.abs(radial_distance[band] - diameter * signed_distance[band])) > tolerance
            or np.any(solid & (radial_distance > tolerance)) or np.any(~solid & (radial_distance < -tolerance))):
        return CylinderWallQuadrature(mask.shape, reason="near-wall SDF and mask do not resolve the stated circle")
    if cx - radius <= 0 or cy - radius <= 0 or cx + radius >= (nx - 1) * dx or cy + radius >= (ny - 1) * dy:
        return CylinderWallQuadrature(mask.shape, reason="circular wall is cropped by transverse sampling limits")

    n_angles = 4 * ceil(pi * diameter / min(dx, dy))
    angles = (np.arange(n_angles) + 0.5) * (2 * pi / n_angles)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    indices = np.zeros((n_angles, 12), dtype=np.intp)
    weights = np.zeros((n_angles, 12), dtype=np.float64)
    for i, (normal_x, normal_y) in enumerate(normals):
        xw, yw = cx + radius * normal_x, cy + radius * normal_y
        # Three local cell widths on either side suffice for a one-sided linear fit.
        ix = np.arange(max(0, ceil(xw / dx - 3)), min(nx, int(np.floor(xw / dx + 3)) + 1))
        iy = np.arange(max(0, ceil(yw / dy - 3)), min(ny, int(np.floor(yw / dy + 3)) + 1))
        yy, xx = np.meshgrid(iy, ix, indexing="ij")
        rx, ry = xx - xw / dx, yy - yw / dy
        outside = ~solid[yy, xx] & (rx * dx * normal_x + ry * dy * normal_y >= 0)
        order = np.argsort(rx[outside]**2 + ry[outside]**2, kind="stable")[:12]
        xy = (yy[outside] * nx + xx[outside])[order]
        if len(xy) < 6:
            return CylinderWallQuadrature(mask.shape, reason="insufficient one-sided fluid support at the wall")
        local = np.column_stack((np.ones(len(xy)), rx[outside][order], ry[outside][order]))
        coeff, _, rank, _ = np.linalg.lstsq(local.T, [1., 0., 0.], rcond=None)
        if rank < 3:
            return CylinderWallQuadrature(mask.shape, reason="one-sided fluid stencil cannot resolve a planar trace")
        indices[i, :len(xy)] = xy
        indices[i, len(xy):] = xy[0]  # Padding must also index fluid if solids contain NaNs.
        weights[i, :len(xy)] = coeff
    area = pi * diameter * nz * dz
    return CylinderWallQuadrature(mask.shape, xy_indices=indices, weights=weights, normals_xy=normals,
                                  surface_area_m2=float(area))


def cylinder_wall_flux(field_4ch, fluid_mask, sdf_over_d, spacing_zyx_m, cylinder_diameter_m, reference_4ch=None):
    """Estimate cylinder sidewall volume flux from forecast and optional paired CFD velocities."""
    wall = prepare_cylinder_wall(fluid_mask, sdf_over_d, spacing_zyx_m, cylinder_diameter_m)
    return wall.measure(field_4ch, reference_4ch)
