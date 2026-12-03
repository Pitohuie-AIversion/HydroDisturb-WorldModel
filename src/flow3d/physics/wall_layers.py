"""Face-adjacent fluid layers and velocity differences on a Cartesian CFD grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.operators import centered_difference_3d


@dataclass(frozen=True)
class FirstShellVelocity:
    shape: tuple[int, int, int]
    indices: np.ndarray
    normals_xyz: np.ndarray

    def measure(self, prediction, reference):
        """Compare paired SI velocities directly at the sampled fluid centres."""
        pred, truth = np.asarray(prediction), np.asarray(reference)
        if pred.shape != (4, *self.shape) or truth.shape != pred.shape:
            raise ValueError("expected paired SI fields [4,Z,Y,X] on the first-shell grid")
        indices = self.indices
        error = np.subtract(pred[:3].reshape(3, -1)[:, indices],
                            truth[:3].reshape(3, -1)[:, indices], dtype=np.float64)
        if not np.isfinite(error).all():
            raise ValueError("first-shell velocity contains nonfinite values")
        normal = np.sum(error * self.normals_xyz, axis=0)
        tangential = error - self.normals_xyz * normal
        return {
            "normal_velocity_rmse_m_s": float(np.sqrt(np.mean(normal**2))),
            "tangential_velocity_rmse_m_s": float(np.sqrt(np.mean(np.sum(tangential**2, axis=0)))),
            "velocity_vector_rmse_m_s": float(np.sqrt(np.mean(np.sum(error**2, axis=0)))),
        }


def prepare_first_shell_velocity(fluid_mask, sdf_over_d, spacing_zyx_m):
    """Prepare SDF normals at fluid cell centres sharing a face with the solid."""
    mask, sdf = np.asarray(fluid_mask), np.asarray(sdf_over_d)
    spacing = np.asarray(spacing_zyx_m, dtype=np.float64)
    if (mask.ndim != 3 or sdf.shape != mask.shape or not np.isin(mask, (0, 1)).all()
            or not np.isfinite(sdf).all() or spacing.shape != (3,) or not np.isfinite(spacing).all()
            or np.any(spacing <= 0)):
        raise ValueError("expected a binary 3D mask, matching finite SDF/D and positive SI grid spacings")
    indices = np.flatnonzero(first_fluid_shell_mask(mask))
    if not indices.size:
        raise ValueError("no first-layer fluid cells next to a solid")
    # CFD velocity components are X,Y,Z and arrays are indexed Z,Y,X.
    gradients = np.stack([centered_difference_3d(sdf, spacing[axis], axis, edge_order1=True).flat[indices]
                          for axis in (2, 1, 0)]).astype(np.float64)
    lengths = np.linalg.norm(gradients, axis=0)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("undefined SDF normal at first-layer fluid cell")
    return FirstShellVelocity(mask.shape, indices, gradients / lengths)


def fluid_layer_faces(fluid_mask: np.ndarray, count: int):
    """Return sorted flat cell indices per layer and oriented pairs between successive layers.

    Distance counts shared faces from an in-domain solid cell. Outside the sampled
    domain is not a wall. Each shared face is oriented from the inner layer to the outer.
    """
    fluid = np.asarray(fluid_mask) > 0.5
    if count < 1 or fluid.ndim != 3:
        raise ValueError("expected a three-dimensional mask and at least one layer")
    remaining = fluid
    index = np.arange(fluid.size).reshape(fluid.shape)
    layers, faces = [], []
    previous = None
    for _ in range(count):
        layer = first_fluid_shell_mask(remaining)
        if not layer.any():
            raise ValueError("requested fluid layer is empty")
        layers.append(np.flatnonzero(layer))
        if previous is not None:
            inner, outer = [], []
            for axis in range(3):
                low, high = [slice(None)] * 3, [slice(None)] * 3
                low[axis], high[axis] = slice(None, -1), slice(1, None)
                low, high = tuple(low), tuple(high)
                for a, b in ((low, high), (high, low)):
                    shared = previous[a] & layer[b]
                    inner.append(index[a][shared])
                    outer.append(index[b][shared])
            faces.append((np.concatenate(inner), np.concatenate(outer)))
        remaining = remaining & ~layer
        previous = layer
    return layers, faces


def velocity_jump(velocity, faces):
    """Compute the signed outer-minus-inner velocity at each shared face.

    Input ends in [3, n_cells]. Supports NumPy arrays and differentiable Torch tensors.
    """
    inner, outer = faces
    return velocity[..., outer] - velocity[..., inner]
