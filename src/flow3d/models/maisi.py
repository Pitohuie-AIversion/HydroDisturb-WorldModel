"""Native MONAI MAISI spatial VAE with the Flow3D Stage 1 data contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flow3d.contracts import CYLINDER3D_STATE_SPEC, resolve_grid_spacings
from flow3d.models.heads import DirectFieldHead3D, Flow3DStage1Autoencoder, PhysicalReadout3D
from flow3d.models.probe import LatentPhysicsProbe

try:  # Keep model configuration readable without PyTorch.
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - follows the protocol-only model imports
    torch = None


_DEFAULT_WIDTHS = (64, 128, 256)


def _maisi_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    options = config.get("maisi", {})
    if not isinstance(options, Mapping):
        raise ValueError("maisi must be a configuration mapping")
    return options


def maisi_latent_layout(config: Mapping[str, Any]) -> tuple[int, int]:
    """Return the latent channels and spatial reduction of the native MAISI levels."""
    options = _maisi_config(config)
    widths = options.get("num_channels", _DEFAULT_WIDTHS)
    channels = options.get("latent_channels", 4)
    if (
        not isinstance(widths, Sequence)
        or len(widths) < 1
        or any(type(width) is not int or width < 1 for width in widths)
    ):
        raise ValueError("maisi.num_channels must be a nonempty sequence of positive integers")
    if type(channels) is not int or channels < 1:
        raise ValueError("maisi.latent_channels must be a positive integer")
    return channels, 2 ** (len(widths) - 1)


if torch is not None:
    from flow3d.models.dc_ae3d import _prepare_geometry_for_bt, _validate_finite

    class MaisiStage1Autoencoder(Flow3DStage1Autoencoder):
        """The MONAI encoder and decoder with a four-field physical readout."""

        def __init__(
            self,
            vae: nn.Module,
            latent_channels: int,
            downsample_factor: int,
            readout: PhysicalReadout3D,
            probe: LatentPhysicsProbe | None,
            default_spacing_zyx: Sequence[float],
            default_diameter_m: float,
        ) -> None:
            # The native VAE owns both networks, with no DC-AE components to register.
            nn.Module.__init__(self)
            self.vae = vae
            self.latent_channels = latent_channels
            self.downsample_factor = downsample_factor
            self.head = DirectFieldHead3D(in_channels=4, project_features=False)
            self.readout = readout
            self.probe = probe
            self.default_spacing_zyx = default_spacing_zyx
            self.default_diameter_m = default_diameter_m
            self.hard_mask_output = readout.hard_mask_output

        @classmethod
        def from_config(cls, cfg: Mapping[str, Any]) -> MaisiStage1Autoencoder:
            channels, factor = maisi_latent_layout(cfg)
            options = _maisi_config(cfg)
            widths = options.get("num_channels", _DEFAULT_WIDTHS)
            native_config = {
                "spatial_dims": 3,
                "in_channels": 6,
                "out_channels": 4,
                "num_channels": widths,
                "num_res_blocks": (2,) * len(widths),
                "attention_levels": (False,) * len(widths),
                "latent_channels": channels,
                "num_splits": 1,
                "save_mem": False,
                **options,
            }
            if tuple(native_config[key] for key in ("spatial_dims", "in_channels", "out_channels")) != (3, 6, 4):
                raise ValueError("MAISI Stage 1 requires spatial_dims=3, in_channels=6 and out_channels=4")

            head_config = cfg.get("head", {})
            if str(head_config.get("type", "head_a")).lower() not in ("head_a", "direct"):
                raise ValueError("MAISI Stage 1 decodes normalized uvwp and requires Head-A")
            if head_config.get("helmholtz_projection", False):
                raise ValueError("MAISI Stage 1 requires direct Head-A without Helmholtz projection")

            grid = cfg.get("grid", {})
            spacing, _ = resolve_grid_spacings(grid)
            shape = grid.get("spatial_shape_zyx")
            if shape is not None and (len(shape) != 3 or any(size < 1 or size % factor for size in shape)):
                raise ValueError(f"MAISI spatial_shape_zyx must contain three positive multiples of {factor}")

            try:
                from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
            except ModuleNotFoundError as exc:
                if exc.name != "monai":
                    raise
                raise ImportError("MAISI Stage 1 requires MONAI. Install the project's maisi extra.") from exc

            norm_config = cfg.get("normalizer", {})
            readout = PhysicalReadout3D(
                scale_floor_uvw=float(norm_config.get("scale_floor_uvw", 1e-6)),
                scale_floor_p=float(norm_config.get("scale_floor_p", 1e-6)),
                hard_mask_output=bool(cfg.get("decoder", {}).get("hard_mask_output", True)),
            )
            probe_config = cfg.get("probe", {})
            probe = (
                LatentPhysicsProbe(
                    latent_channels=channels,
                    hidden_dim=int(probe_config.get("hidden_dim", 256)),
                    spectrum_bins=int(probe_config.get("spectrum_bins", 16)),
                )
                if probe_config.get("enabled", False)
                else None
            )
            return cls(
                AutoencoderKlMaisi(**native_config),
                channels,
                factor,
                readout,
                probe,
                spacing,
                float(grid.get("cylinder_diameter_m", CYLINDER3D_STATE_SPEC.cylinder_diameter_m)),
            )

        def _encode_distribution(
            self, field: torch.Tensor, geometry: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if field.ndim not in (5, 6) or field.shape[-4] not in (4, 6):
                raise ValueError(f"MAISI encoder expects [B,(T,)4|6,Z,Y,X], got {tuple(field.shape)}")
            _validate_finite(field, "encoder_input")
            spatial = tuple(field.shape[-3:])
            if any(size < 1 or size % self.downsample_factor for size in spatial):
                raise ValueError(f"MAISI spatial dimensions must be positive multiples of {self.downsample_factor}")
            flat = field.reshape(-1, field.shape[-4], *spatial)
            time = field.shape[1] if field.ndim == 6 else None
            if geometry is not None:
                flat_geometry = _prepare_geometry_for_bt(geometry, field.shape[0], time, spatial)
                flat = torch.cat((flat[:, :4], flat_geometry), dim=1)
            elif field.shape[-4] != 6:
                raise ValueError("MAISI encoder requires two geometry channels with four field channels")
            mu, sigma = self.vae.encode(flat)
            expected = (flat.shape[0], self.latent_channels, *(size // self.downsample_factor for size in spatial))
            if mu.shape != expected or sigma.shape != expected:
                raise ValueError(f"MAISI encoder returned {tuple(mu.shape)} and {tuple(sigma.shape)}, expected {expected}")
            if time is not None:
                shape = (field.shape[0], time, *mu.shape[1:])
                mu, sigma = mu.reshape(shape), sigma.reshape(shape)
            return mu, sigma

        def encode(self, field: torch.Tensor, geometry: torch.Tensor | None = None) -> torch.Tensor:
            mu, sigma = self._encode_distribution(field, geometry)
            return self.vae.sampling(mu, sigma) if self.training else mu

        def decode(
            self,
            z_clean: torch.Tensor,
            geometry: torch.Tensor,
            b: torch.Tensor | None = None,
            spacing_zyx: Sequence[float] | None = None,
        ) -> dict[str, Any]:
            if geometry is None:
                raise ValueError("MAISI decoder readout requires known two-channel geometry")
            if z_clean.ndim not in (5, 6) or z_clean.shape[-4] != self.latent_channels:
                raise ValueError(
                    f"MAISI decoder expects [B,(T,){self.latent_channels},Zl,Yl,Xl], got {tuple(z_clean.shape)}"
                )
            _validate_finite(z_clean, "z_clean")
            lead = z_clean.shape[:-4]
            spatial = tuple(size * self.downsample_factor for size in z_clean.shape[-3:])
            time = lead[1] if len(lead) == 2 else None
            _prepare_geometry_for_bt(geometry, lead[0], time, spatial)
            fields = self.vae.decode(z_clean.reshape(-1, *z_clean.shape[-4:]))
            expected = (4, *spatial)
            if fields.shape[1:] != expected:
                raise ValueError(f"MAISI decoded field shape {tuple(fields.shape[1:])} differs from {expected}")
            return self._readout_decoded(fields.reshape(*lead, *expected), geometry, b, spacing_zyx)

        def forward(
            self,
            field: torch.Tensor,
            geometry: torch.Tensor,
            b: torch.Tensor | None = None,
            spacing_zyx: Sequence[float] | None = None,
            run_probe: bool = False,
        ) -> dict[str, Any]:
            mu, sigma = self._encode_distribution(field, geometry)
            z = self.vae.sampling(mu, sigma) if self.training else mu
            decoded = self.decode(z, geometry, b, spacing_zyx)
            mu_fp32, sigma_fp32 = mu.float(), sigma.float()
            kl_loss = 0.5 * (mu_fp32.square() + sigma_fp32.square() - 1 - 2 * sigma_fp32.log()).mean()
            return {
                "z_clean": z,
                **decoded,
                "probe": self.probe(z) if self.probe is not None and run_probe else None,
                "kl_loss": kl_loss,
            }
