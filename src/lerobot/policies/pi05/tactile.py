"""GelSight readout for Pi05: frozen LingBot-Touch encoder helpers and a trainable query readout.

See ``doc/archive/tactile_integration.md`` (sections 1, 2, 4 and tasks 2/3). The encoder stays outside the
policy's module tree; only :class:`TactileReadout` is trained and saved with the policy.

LingBot-Touch (``tactile_jepa_inference``, ``data_interfaces``) is imported lazily inside the helpers
that need it, so importing this module never requires it (``use_tactile=False`` users never install it).
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ENCODER_FILE = "encoder.pt"
CONFIG_FILE = "config.json"
MEASUREMENTS = ("z", "xyz")
ROTATION_ATOL = 1e-6  # same tolerance as PI05Config's tactile_signal_rotation checks
_INSTALL_HINT = (
    'pip install --no-deps -e "<path to lingbot-touch>" '
    '(e.g. pip install --no-deps -e "E:\\X-Trainer\\VTLAs\\Ref repo\\lingbot-touch"; '
    "see doc/archive/tactile_integration.md section 3)"
)


def _import_lingbot(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"use_tactile requires LingBot-Touch ({module!r} could not be imported). Install it with: {_INSTALL_HINT}"
        ) from exc


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def num_time_ids(window: int, tubelet_size: int) -> int:
    """Number of encoder time steps (distinct ``address.time_id`` values) for a ``window``-frame input."""
    window = _positive_int(window, "window")
    tubelet_size = _positive_int(tubelet_size, "tubelet_size")
    if window % tubelet_size:
        raise ValueError(f"window={window} must be divisible by the encoder tubelet_size={tubelet_size}")
    return window // tubelet_size


class TactileReadout(nn.Module):
    """K learnable queries cross-attend over one sensor's encoder latent, then project to ``width``.

    Keys are ``LayerNorm(latent) + time_embedding[time_id]``; values are ``LayerNorm(latent)``. The
    encoder's RoPE acts only inside the encoder, so the latent carries no explicit time position; the
    time embedding restores it on the key side only, so it steers *where* each query attends without
    being mixed into *what* is read out. Space and finger need no embedding here: with one sensor the
    finger is constant, and the latent already encodes position through the encoder's attention.

    Block (pre-norm, Perceiver/Q-Former style)::

        h   = queries + MHA(q=queries, k=LN(latent) + E_t[time_id], v=LN(latent))
        out = Linear(LN(h))                                   # [B, K, width]

    Init: queries and time embedding ~ N(0, 0.02); Linear layers keep the PyTorch default
    (Kaiming-uniform), LayerNorms are (1, 0). No zero-init: the readout tokens start at a normal
    scale, like the other new Pi05 projections (``proprio_history_proj``).
    """

    def __init__(self, latent_dim: int, width: int, num_time_ids: int, num_queries: int = 8, num_heads: int = 8):
        super().__init__()
        self.latent_dim = _positive_int(latent_dim, "latent_dim")
        self.width = _positive_int(width, "width")
        self.num_time_ids = _positive_int(num_time_ids, "num_time_ids")
        self.num_queries = _positive_int(num_queries, "num_queries")
        self.num_heads = _positive_int(num_heads, "num_heads")
        if latent_dim % num_heads:
            raise ValueError(f"latent_dim={latent_dim} must be divisible by num_heads={num_heads}")
        self.head_dim = latent_dim // num_heads

        self.queries = nn.Parameter(torch.empty(num_queries, latent_dim))
        self.time_embedding = nn.Embedding(num_time_ids, latent_dim)
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.q_proj = nn.Linear(latent_dim, latent_dim)
        self.k_proj = nn.Linear(latent_dim, latent_dim)
        self.v_proj = nn.Linear(latent_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        self.output_norm = nn.LayerNorm(latent_dim)
        self.output_proj = nn.Linear(latent_dim, width)
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.time_embedding.weight, std=0.02)

    @property
    def dtype(self) -> torch.dtype:
        return self.queries.dtype

    # Value checks (finite latent, time_id range) read tensor data, i.e. a host sync and a graph break
    # under torch.compile. Callers that already validated the encoder output (PI05Policy does, once
    # per batch, outside gradient checkpointing) set ``check_values = False``.
    check_values: bool = True

    def _check_values(self) -> bool:
        return self.check_values and not torch.compiler.is_compiling()

    def _canonical_time_id(self, time_id: Tensor, batch: int, tokens: int) -> Tensor:
        if not isinstance(time_id, Tensor) or time_id.dtype != torch.long:
            raise ValueError("time_id must be a torch.long tensor")
        time_id = time_id.to(self.queries.device)
        if time_id.ndim == 1:
            time_id = time_id.unsqueeze(0)
        if time_id.ndim != 2 or time_id.shape[0] not in (1, batch) or time_id.shape[1] != tokens:
            raise ValueError(f"time_id must have shape [N] or [B,N] with B={batch}, N={tokens}; got {tuple(time_id.shape)}")
        if self._check_values() and tokens and not bool(((time_id >= 0) & (time_id < self.num_time_ids)).all()):
            raise ValueError(
                f"time_id values must lie in [0, {self.num_time_ids}); got [{int(time_id.min())}, {int(time_id.max())}]"
            )
        return time_id.expand(batch, tokens)

    def forward(self, latent: Tensor, time_id: Tensor) -> Tensor:
        """``latent`` [B,N,latent_dim] (any float dtype), ``time_id`` [N] or [B,N] long -> [B,K,width] in the module dtype."""
        if not isinstance(latent, Tensor) or not latent.is_floating_point() or latent.ndim != 3:
            raise ValueError("latent must be a floating tensor [B,N,C]")
        batch, tokens, channels = latent.shape
        if channels != self.latent_dim:
            raise ValueError(f"latent channel dim {channels} != readout latent_dim {self.latent_dim}")
        if batch < 1 or tokens < 1:
            raise ValueError(f"latent must have B >= 1 and N >= 1, got {tuple(latent.shape)}")
        if self._check_values() and not bool(torch.isfinite(latent).all()):
            raise ValueError("latent contains non-finite values")
        time_id = self._canonical_time_id(time_id, batch, tokens)

        # The encoder is frozen: never backpropagate into its output; compute in the readout's dtype.
        values = self.latent_norm(latent.detach().to(device=self.queries.device, dtype=self.dtype))
        keys = values + self.time_embedding(time_id)

        def heads(x: Tensor) -> Tensor:
            return x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        queries = self.queries.unsqueeze(0).expand(batch, -1, -1)
        attended = F.scaled_dot_product_attention(
            heads(self.q_proj(queries)), heads(self.k_proj(keys)), heads(self.v_proj(values)), dropout_p=0.0
        )
        attended = attended.transpose(1, 2).reshape(batch, self.num_queries, self.latent_dim)
        hidden = queries + self.out_proj(attended)
        return self.output_proj(self.output_norm(hidden))

    def forward_output(self, encoder_output: Any) -> Tensor:
        """Convenience wrapper for a LingBot ``EncoderOutput`` (reads ``.latent`` and ``.address.time_id``)."""
        return self(encoder_output.latent, encoder_output.address.time_id)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_bundle_config(bundle_dir: str | Path) -> dict[str, Any]:
    """Parse the bundle's ``config.json`` with plain ``json`` (no torch, no LingBot import).

    Returns ``{"target_dim": embed_dim * len(output_layers), "tubelet_size": ..., "config": <parsed dict>}``.
    Only the keys needed here are checked; LingBot's ``EncoderConfig`` validates the rest at load time.
    """
    path = Path(bundle_dir) / CONFIG_FILE
    if not path.is_file():
        raise FileNotFoundError(f"LingBot-Touch bundle config not found: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object, got {type(config).__name__}")
    missing = [key for key in ("embed_dim", "tubelet_size", "output_layers") if key not in config]
    if missing:
        raise ValueError(f"{path} is missing keys: {', '.join(missing)}")
    embed_dim = _positive_int(config["embed_dim"], f"{CONFIG_FILE} embed_dim")
    tubelet_size = _positive_int(config["tubelet_size"], f"{CONFIG_FILE} tubelet_size")
    layers = config["output_layers"]
    if not isinstance(layers, list) or not layers or any(isinstance(i, bool) or not isinstance(i, int) for i in layers):
        raise ValueError(f"{CONFIG_FILE} output_layers must be a non-empty list of ints, got {layers!r}")
    return {"target_dim": embed_dim * len(layers), "tubelet_size": tubelet_size, "config": config}


def _normalize_sha256(value: Any, name: str) -> str:
    """Accept 64 hex characters in either case; return them lower-cased."""
    if not isinstance(value, str) or len(value.strip()) != 64 or any(c not in "0123456789abcdef" for c in value.strip().lower()):
        raise ValueError(f"{name} must be a sha256 as 64 hex characters, got {value!r}")
    return value.strip().lower()


def load_tactile_encoder(
    bundle_dir: str | Path,
    *,
    expected_sha256: str,
    expected_config_sha256: str,
    device: str | torch.device,
    window: int,
    expected_latent_dim: int,
    expected_tubelet_size: int,
):
    """Verify the bundle against the policy config's pins, then return the frozen eval encoder.

    Both ``encoder.pt`` (``expected_sha256``) and ``config.json`` (``expected_config_sha256``) are
    hashed before LingBot-Touch is imported or ``load_encoder`` runs. After loading, the encoder's
    ``target_dim`` and ``tubelet_size`` must equal ``expected_latent_dim`` / ``expected_tubelet_size``
    (``PI05Config.tactile_latent_dim`` / ``tactile_tubelet_size``) and divide ``window`` evenly.
    The returned encoder must be held outside the policy's ``nn.Module`` tree (plan section 2).
    """
    bundle_dir = Path(bundle_dir)
    pins = {
        ENCODER_FILE: _normalize_sha256(expected_sha256, "expected_sha256"),
        CONFIG_FILE: _normalize_sha256(expected_config_sha256, "expected_config_sha256"),
    }
    expected_latent_dim = _positive_int(expected_latent_dim, "expected_latent_dim")
    num_time_ids(window, _positive_int(expected_tubelet_size, "expected_tubelet_size"))
    for name in pins:
        if not (bundle_dir / name).is_file():
            raise FileNotFoundError(
                f"LingBot-Touch bundle is missing {bundle_dir / name}; {CONFIG_FILE} and {ENCODER_FILE} must be paired"
            )
    for name, expected in pins.items():
        actual = sha256_file(bundle_dir / name)
        if actual != expected:
            raise ValueError(f"sha256 mismatch for {bundle_dir / name}: expected {expected}, got {actual}")

    encoder = _import_lingbot("tactile_jepa_inference").load_encoder(bundle_dir, device=device)
    if encoder.target_dim != expected_latent_dim:
        raise ValueError(f"encoder target_dim={encoder.target_dim} != expected_latent_dim={expected_latent_dim}")
    if encoder.config.tubelet_size != expected_tubelet_size:
        raise ValueError(
            f"encoder tubelet_size={encoder.config.tubelet_size} != expected_tubelet_size={expected_tubelet_size}"
        )
    num_time_ids(window, encoder.config.tubelet_size)
    encoder.eval()
    encoder.requires_grad_(False)
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise RuntimeError("LingBot-Touch encoder must be in eval mode with no trainable parameters")
    return encoder


def _as_tensor(value: Any, name: str, device: torch.device, dtype: torch.dtype) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(device=device, dtype=dtype)
    try:
        return torch.as_tensor(value, dtype=dtype, device=device)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a tensor or nested sequence") from exc


def _canonical_signal(signal: Tensor, rotation: Tensor | Sequence, coverage_mask: Tensor | Sequence, measurement: str):
    """Validate a stored window and return ``(rotation @ signal as float32 [B,T,M,3], bool mask [M])``."""
    if not isinstance(signal, Tensor) or not signal.is_floating_point():
        raise ValueError("signal must be a floating tensor [B,T,M,3] or [T,M,3]")
    if signal.ndim == 3:
        signal = signal.unsqueeze(0)
    if signal.ndim != 4 or signal.shape[-1] != 3:
        raise ValueError(f"signal must have shape [B,T,M,3] or [T,M,3], got {tuple(signal.shape)}")
    if measurement not in MEASUREMENTS:
        raise ValueError(f"measurement must be one of {MEASUREMENTS}, got {measurement!r}")
    points = signal.shape[2]
    device = signal.device

    mask = coverage_mask.to(device) if isinstance(coverage_mask, Tensor) else _as_tensor(coverage_mask, "coverage_mask", device, torch.bool)
    if mask.dtype != torch.bool or mask.shape != (points,):
        raise ValueError(f"coverage_mask must be bool [M] with M={points} (from signal), got {mask.dtype} {tuple(mask.shape)}")
    rot = _as_tensor(rotation, "rotation", device, torch.float32)
    if rot.shape != (3, 3) or not bool(torch.isfinite(rot).all()):
        raise ValueError(f"rotation must be a finite 3x3 matrix, got shape {tuple(rot.shape)}")
    # Orthonormality/det are products computed in float32, so they get 1e-5 of slack; PI05Config checks
    # them at ROTATION_ATOL in float64. The Z row/column are plain entries: same ROTATION_ATOL as the config.
    if not torch.allclose(rot @ rot.T, torch.eye(3, device=device), atol=1e-5) or abs(float(torch.linalg.det(rot)) - 1.0) > 1e-5:
        raise ValueError("rotation must be a proper rotation (orthonormal, det=+1)")
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=device)
    if not (torch.allclose(rot[2], z_axis, rtol=0, atol=ROTATION_ATOL) and torch.allclose(rot[:, 2], z_axis, rtol=0, atol=ROTATION_ATOL)):
        raise ValueError("rotation must keep Z (contact) as the third channel and only rotate the XY plane")
    return torch.einsum("ij,btmj->btmi", rot, signal.to(torch.float32)), mask


def scaled_clip_fraction(
    signal: Tensor,
    *,
    rotation: Tensor | Sequence,
    coverage_mask: Tensor | Sequence,
    measurement: str,
    scales_xyz: Sequence[float],
) -> float:
    """Fraction of covered input values that ``prepare_sensor_input`` will saturate (plan section 4, monitor clipping).

    Takes the same stored window and arguments as :func:`build_tactile_input`. ``prepare_sensor_input``
    clips internally, so this recomputes the pre-clip scaled values ``rotation @ signal / scales_xyz``
    and counts canonical X/Y with ``|v| >= 1`` and Z with ``v >= 1``, over covered points and the fed
    channels only (Z alone for ``measurement="z"``; X, Y, Z for ``"xyz"``). Z below 0 (noise under the
    zeroed baseline, also clamped to 0) is not counted as saturation.
    """
    canonical, mask = _canonical_signal(signal, rotation, coverage_mask, measurement)
    scales = _as_tensor(scales_xyz, "scales_xyz", canonical.device, torch.float32)
    if scales.shape != (3,) or not bool(torch.isfinite(scales).all() and (scales > 0).all()):
        raise ValueError(f"scales_xyz must be 3 finite numbers > 0, got {scales_xyz!r}")
    scaled = canonical[:, :, mask] / scales  # [B,T,covered,3]
    saturated = torch.cat((scaled[..., :2].abs() >= 1, scaled[..., 2:] >= 1), dim=-1)
    if measurement == "z":
        saturated = saturated[..., 2]
    return float(saturated.float().mean()) if saturated.numel() else 0.0


def build_tactile_input(
    signal: Tensor,
    *,
    pos_xyz: Tensor | Sequence,
    coverage_mask: Tensor | Sequence,
    rotation: Tensor | Sequence,
    finger: str,
    modality: str,
    measurement: str,
    scales_xyz: Sequence[float],
):
    """Turn a stored GelSight window into a LingBot ``TactileInput`` for one finger slot.

    ``signal``: ``[B,T,M,3]`` or ``[T,M,3]`` in stored physical units ``[dx_mm, dy_mm, Z]`` (zeroed,
    not scaled). The T axis must run oldest -> newest (encoder ``time_id`` 0 = oldest tubelet),
    matching the dataloader window ``range(-(T-1), 1)`` (``tactile_observation_delta_indices``) and
    the robot-side ring buffer. ``rotation`` (3x3, ``tactile.json`` ``geometry.calibration.rotation``)
    maps the stored sensor axes to canonical axes; the plan requires the same rotation for signal and
    positions, so ``[X, Y, Z] = rotation @ [dx, dy, Z]`` (``[dy, -dx, Z]`` for the current contract).
    It must keep Z as the third axis. ``pos_xyz`` ``[M,3]`` is already canonical; ``coverage_mask`` is
    ``[M]``. ``measurement="z"`` passes only Z; ``"xyz"`` passes all three canonical channels.
    Scaling and clipping happen once, inside ``prepare_sensor_input`` (see :func:`scaled_clip_fraction`).
    """
    canonical, mask = _canonical_signal(signal, rotation, coverage_mask, measurement)
    if not isinstance(finger, str):
        raise ValueError(f"finger must be a finger slot name, got {finger!r}")
    points = canonical.shape[2]
    positions = _as_tensor(pos_xyz, "pos_xyz", canonical.device, torch.float32)
    if positions.shape != (points, 3):
        raise ValueError(f"pos_xyz must have shape [M,3] with M={points} (from signal), got {tuple(positions.shape)}")

    raw = canonical[..., 2].unsqueeze(2) if measurement == "z" else canonical.unsqueeze(2)  # [B,T,1,M] / [B,T,1,M,3]
    prepare_sensor_input = _import_lingbot("data_interfaces").prepare_sensor_input
    return prepare_sensor_input(
        raw,
        positions.unsqueeze(0),
        mask.unsqueeze(0),
        modality=modality,
        finger_names=[finger],
        measurement=measurement,
        scales_xyz=list(scales_xyz),
    )


def encode_tactile(encoder: nn.Module, tactile_input: Any):
    """Move ``tactile_input`` to the encoder's device and encode it without autograd; returns ``EncoderOutput``."""
    device = next(encoder.parameters()).device
    # Always fp32: training may run under bf16 autocast (accelerate) while deployment does not, and the
    # frozen features must be the same in both.
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        return tactile_input.to(device).encode(encoder)


__all__ = [
    "TactileReadout",
    "build_tactile_input",
    "encode_tactile",
    "load_tactile_encoder",
    "num_time_ids",
    "read_bundle_config",
    "scaled_clip_fraction",
    "sha256_file",
]
