"""Task 2: GelSight readout module (doc/archive/tactile_integration.md). Runs on CPU; CUDA cases skip without a GPU.

Tests that need LingBot-Touch build a tiny random ``TargetEncoder``; the released bundle is not required.
"""

import json
import os
import subprocess
import sys

import pytest
import torch

from lerobot.policies.pi05.tactile import (
    TactileReadout,
    build_tactile_input,
    encode_tactile,
    load_tactile_encoder,
    num_time_ids,
    read_bundle_config,
    scaled_clip_fraction,
    sha256_file,
)

WINDOW, ROWS, COLS, PITCH_MM = 16, 7, 9, 1.8
POINTS = ROWS * COLS
ROTATION = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # tactile.json geometry.calibration.rotation
RADIUS_MM = {"visuotactile": 12.2, "magnetic": 10.2}
Z_SCALE = 30.0 / 0.7
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


def canonical_positions(radius_mm):
    """63 canonical positions, index = row * 9 + col: x = v / r, y = -u / r, z = 0."""
    pos = torch.zeros(POINTS, 3)
    for row in range(ROWS):
        for col in range(COLS):
            u, v = (col - 4) * PITCH_MM, (row - 3) * PITCH_MM
            pos[row * COLS + col] = torch.tensor([v / radius_mm, -u / radius_mm, 0.0])
    return pos


def stored_signal(batch=2, window=WINDOW, seed=0):
    """Stored-style GelSight window [B,T,63,3] = [dx_mm, dy_mm, Z]: |dx|,|dy| < 1 mm, 0 <= Z <= 30."""
    gen = torch.Generator().manual_seed(seed)
    dxdy = torch.rand(batch, window, POINTS, 2, generator=gen) * 1.8 - 0.9
    z = torch.rand(batch, window, POINTS, 1, generator=gen) * 30.0
    return torch.cat((dxdy, z), dim=-1)


def tiny_config():
    from tactile_jepa_inference import EncoderConfig
    from tactile_jepa_inference.config import MODALITIES, ROPE_MODE

    return EncoderConfig(
        embed_dim=32,
        depth=2,
        num_heads=2,
        tubelet_size=2,
        mlp_ratio=2.0,
        output_layers=(0, 1),
        group_by_source={name: name for name in MODALITIES},
        address_rope={"mode": ROPE_MODE, "time_theta": 100.0, "finger_theta": 10.0, "spatial_theta": 100.0, "spatial_coordinate_scale": 10.0},
        use_shared_projector=True,
    )


@pytest.fixture
def tiny_encoder():
    pytest.importorskip("tactile_jepa_inference")
    pytest.importorskip("data_interfaces")
    from tactile_jepa_inference import TargetEncoder

    torch.manual_seed(0)
    return TargetEncoder(tiny_config())


def make_input(modality, measurement, signal=None):
    return build_tactile_input(
        stored_signal() if signal is None else signal,
        pos_xyz=canonical_positions(RADIUS_MM[modality]),
        coverage_mask=[True] * POINTS,
        rotation=ROTATION,
        finger="index",
        modality=modality,
        measurement=measurement,
        scales_xyz=[1.0, 1.0, Z_SCALE],
    )


# ---------------------------------------------------------------- import isolation


def test_import_does_not_load_lingbot():
    code = (
        "import sys; import lerobot.policies.pi05.tactile as t; "
        "bad = [m for m in ('tactile_jepa_inference', 'data_interfaces') if m in sys.modules]; "
        "assert not bad, bad; print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ), timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")


def test_missing_lingbot_gives_install_hint(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "data_interfaces", None)
    monkeypatch.setitem(sys.modules, "tactile_jepa_inference", None)
    with pytest.raises(ImportError, match="pip install --no-deps -e"):
        make_input("visuotactile", "z")
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "encoder.pt").write_bytes(b"weights")
    with pytest.raises(ImportError, match="pip install --no-deps -e"):
        load_tactile_encoder(tmp_path, **loader_kwargs(tmp_path, expected_latent_dim=64))


# ---------------------------------------------------------------- readout only (no LingBot needed)


def test_num_time_ids():
    assert num_time_ids(16, 2) == 8
    assert num_time_ids(16, 4) == 4
    for window, tubelet in ((15, 2), (0, 2), (16, 0), (16.0, 2), (True, 1)):
        with pytest.raises(ValueError):
            num_time_ids(window, tubelet)


@pytest.mark.parametrize("batched_time_id", [False, True])
def test_readout_shape(batched_time_id):
    readout = TactileReadout(latent_dim=64, width=48, num_time_ids=8, num_queries=5, num_heads=8)
    time_id = torch.arange(8).repeat_interleave(63)
    if batched_time_id:
        time_id = time_id.unsqueeze(0).expand(3, -1)
    out = readout(torch.randn(3, 8 * 63, 64), time_id)
    assert out.shape == (3, 5, 48) and out.dtype == torch.float32 and torch.isfinite(out).all()


def test_readout_init():
    readout = TactileReadout(latent_dim=256, width=32, num_time_ids=64, num_queries=64, num_heads=8)
    for param in (readout.queries, readout.time_embedding.weight):
        assert abs(param.std().item() - 0.02) < 0.002
    assert readout.queries.requires_grad and readout.time_embedding.weight.requires_grad


def test_readout_time_embedding_and_permutation_invariance():
    torch.manual_seed(1)
    readout = TactileReadout(latent_dim=16, width=8, num_time_ids=4, num_queries=3, num_heads=2).double()
    spatial = 5
    time_id = torch.arange(4).repeat_interleave(spatial)
    latent = torch.randn(2, time_id.numel(), 16, dtype=torch.float64)
    base = readout(latent, time_id)

    # Same tokens, permuted together with their time ids (within and across time steps): identical output.
    within = torch.cat([torch.randperm(spatial) + t * spatial for t in range(4)])
    assert torch.allclose(readout(latent[:, within], time_id[within]), base, atol=1e-12)
    globally = torch.randperm(time_id.numel())
    assert torch.allclose(readout(latent[:, globally], time_id[globally]), base, atol=1e-12)

    # Same tokens with a different time order (reversed): the output must change.
    assert (readout(latent, 3 - time_id) - base).abs().max() > 1e-8


def test_readout_gradients_reach_all_params_not_latent():
    readout = TactileReadout(latent_dim=32, width=16, num_time_ids=8, num_queries=4, num_heads=4)
    latent = torch.randn(2, 8 * 7, 32, requires_grad=True)
    readout(latent, torch.arange(8).repeat_interleave(7)).square().mean().backward()
    for name, param in readout.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name
    assert latent.grad is None


def test_bf16_readout_accepts_fp32_latent():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    readout = TactileReadout(latent_dim=64, width=32, num_time_ids=8).to(device=device, dtype=torch.bfloat16)
    latent = torch.randn(2, 8 * 63, 64, device=device)
    try:
        out = readout(latent, torch.arange(8, device=device).repeat_interleave(63))
    except RuntimeError as exc:  # pragma: no cover - only on builds without bf16 kernels
        pytest.skip(f"bf16 not supported on {device}: {exc}")
    assert out.dtype == torch.bfloat16 and out.shape == (2, 8, 32) and torch.isfinite(out.float()).all()
    out.float().mean().backward()
    assert readout.queries.grad is not None and readout.queries.grad.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(latent_dim=0, width=8, num_time_ids=4),
        dict(latent_dim=16, width=-1, num_time_ids=4),
        dict(latent_dim=16, width=8, num_time_ids=0),
        dict(latent_dim=16, width=8, num_time_ids=4, num_queries=0),
        dict(latent_dim=16, width=8, num_time_ids=4, num_heads=0),
        dict(latent_dim=18, width=8, num_time_ids=4, num_heads=4),
        dict(latent_dim=16.0, width=8, num_time_ids=4),
        dict(latent_dim=16, width=True, num_time_ids=4),
    ],
)
def test_readout_rejects_bad_constructor_args(kwargs):
    kwargs.setdefault("num_heads", 2)
    with pytest.raises(ValueError):
        TactileReadout(**kwargs)


def test_readout_rejects_bad_inputs():
    readout = TactileReadout(latent_dim=16, width=8, num_time_ids=4, num_heads=2)
    time_id = torch.arange(4).repeat_interleave(3)
    latent = torch.randn(2, 12, 16)
    readout(latent, time_id)
    cases = [
        (torch.randn(2, 12, 15), time_id, "latent channel dim"),
        (torch.randn(12, 16), time_id, r"\[B,N,C\]"),
        (torch.randn(2, 12, 16).long(), time_id, r"\[B,N,C\]"),
        (latent, time_id[:-1], "shape"),
        (latent, time_id.unsqueeze(0).expand(3, -1), "shape"),
        (latent, time_id.reshape(2, 6), "shape"),
        (latent, time_id.int(), "long"),
        (latent, time_id + 1, r"\[0, 4\)"),
        (latent, time_id - 1, r"\[0, 4\)"),
        (latent.masked_fill(torch.rand_like(latent) < 0.1, float("nan")), time_id, "non-finite"),
        (latent.index_fill(1, torch.tensor([0]), float("inf")), time_id, "non-finite"),
        (torch.randn(2, 0, 16), time_id[:0], "N >= 1"),
    ]
    for lat, tid, match in cases:
        with pytest.raises(ValueError, match=match):
            readout(lat, tid)


# ---------------------------------------------------------------- build_tactile_input (validation runs without LingBot)


def test_build_input_rejects_bad_arguments():
    good = dict(
        pos_xyz=canonical_positions(12.2), coverage_mask=[True] * POINTS, rotation=ROTATION,
        finger="index", modality="visuotactile", measurement="z", scales_xyz=[1, 1, Z_SCALE],
    )
    signal = stored_signal()
    bad = [
        (signal[..., :2], {}, "shape"),
        (signal.long(), {}, "floating"),
        (signal[0, 0], {}, "shape"),
        (signal, dict(measurement="rgb"), "measurement"),
        (signal, dict(pos_xyz=canonical_positions(12.2)[:62]), "pos_xyz"),
        (signal, dict(coverage_mask=[True] * 62), "coverage_mask"),
        (signal, dict(coverage_mask=torch.ones(POINTS)), "coverage_mask"),
        (signal, dict(rotation=[[1, 0, 0], [0, 1, 0]]), "3x3"),
        (signal, dict(rotation=[[0, 1, 0], [1, 0, 0], [0, 0, 1]]), "proper rotation"),
        (signal, dict(rotation=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]), "proper rotation"),
        (signal, dict(rotation=[[1, 0, 0], [0, 0, -1], [0, 1, 0]]), "Z"),
        (signal, dict(finger=1), "finger"),
    ]
    for sig, override, match in bad:
        with pytest.raises(ValueError, match=match):
            build_tactile_input(sig, **{**good, **override})


def test_contract_positions_match_rotation():
    rot = torch.tensor(ROTATION)
    for radius in RADIUS_MM.values():
        uv = torch.tensor([[(c - 4) * PITCH_MM, (r - 3) * PITCH_MM, 0.0] for r in range(ROWS) for c in range(COLS)])
        assert torch.allclose((uv @ rot.T) / radius, canonical_positions(radius))


# ---------------------------------------------------------------- full path with a tiny random encoder


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("modality,measurement", [("visuotactile", "z"), ("magnetic", "xyz")])
def test_full_path(tiny_encoder, device, modality, measurement):
    encoder = tiny_encoder.to(device)
    raw = stored_signal()
    tactile = make_input(modality, measurement, raw)

    # Finger slot, canonical channels [dy, -dx, Z], scaling and padding.
    assert tactile.signal.shape == (2, WINDOW, 5, POINTS, 3) and tactile.modality == modality
    assert tactile.coverage_mask[1].all() and not tactile.coverage_mask[[0, 2, 3, 4]].any()
    assert torch.equal(tactile.signal[:, :, [0, 2, 3, 4]], torch.zeros_like(tactile.signal[:, :, [0, 2, 3, 4]]))
    assert torch.allclose(tactile.pos_xyz[1], canonical_positions(RADIUS_MM[modality]))
    index = tactile.signal[:, :, 1]
    assert torch.allclose(index[..., 2], raw[..., 2] / Z_SCALE, atol=1e-6)
    if measurement == "xyz":
        assert torch.allclose(index[..., 0], raw[..., 1], atol=1e-6)
        assert torch.allclose(index[..., 1], -raw[..., 0], atol=1e-6)
    else:
        assert torch.equal(index[..., :2], torch.zeros_like(index[..., :2]))

    out = encode_tactile(encoder, tactile)
    times = num_time_ids(WINDOW, encoder.config.tubelet_size)
    assert out.latent.shape == (2, times * POINTS, encoder.target_dim)
    assert out.latent.device.type == device and torch.isfinite(out.latent).all()
    assert not out.latent.requires_grad
    assert torch.equal(out.address.finger_id.unique().cpu(), torch.tensor([1]))
    assert torch.equal(out.address.time_id.cpu(), torch.arange(times).repeat_interleave(POINTS))

    readout = TactileReadout(latent_dim=encoder.target_dim, width=40, num_time_ids=times, num_queries=8).to(device)
    tokens = readout.forward_output(out)
    assert tokens.shape == (2, 8, 40) and torch.isfinite(tokens).all()
    batched = readout(out.latent, out.address.time_id.unsqueeze(0).expand(2, -1))
    assert torch.allclose(tokens, batched)

    tokens.square().mean().backward()
    assert all(p.grad is not None for p in readout.parameters())
    assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
    assert not encoder.training


def test_unbatched_signal_and_determinism(tiny_encoder):
    raw = stored_signal(batch=1)
    single = make_input("visuotactile", "z", raw[0])
    assert torch.equal(single.signal, make_input("visuotactile", "z", raw).signal)
    first, second = encode_tactile(tiny_encoder, single), encode_tactile(tiny_encoder, single)
    assert torch.equal(first.latent, second.latent)


# ---------------------------------------------------------------- loader


def write_bundle(directory, encoder, config=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config or encoder.config.to_dict()))
    torch.save(encoder.state_dict(), directory / "encoder.pt")
    return sha256_file(directory / "encoder.pt")


def loader_kwargs(bundle, **overrides):
    """Keyword arguments for load_tactile_encoder pinned to the files currently in ``bundle``."""
    kwargs = dict(
        expected_sha256=sha256_file(bundle / "encoder.pt"),
        expected_config_sha256=sha256_file(bundle / "config.json"),
        device="cpu",
        window=WINDOW,
        expected_latent_dim=64,  # tiny encoder: embed_dim 32 x 2 output layers
        expected_tubelet_size=2,
    )
    kwargs.update(overrides)
    return kwargs


def test_read_bundle_config(tiny_encoder, tmp_path):
    write_bundle(tmp_path, tiny_encoder)
    info = read_bundle_config(tmp_path)
    assert info["target_dim"] == tiny_encoder.target_dim == 64
    assert info["tubelet_size"] == tiny_encoder.config.tubelet_size == 2
    assert info["config"] == tiny_encoder.config.to_dict()


def test_read_bundle_config_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.json"):
        read_bundle_config(tmp_path)
    path = tmp_path / "config.json"
    good = {"embed_dim": 32, "tubelet_size": 2, "output_layers": [0, 1]}
    path.write_text(json.dumps(good))
    assert read_bundle_config(tmp_path)["target_dim"] == 64  # plain json, no LingBot needed
    cases = [
        ('{"embed_dim": 32,', "not valid JSON"),
        ("[1, 2]", "JSON object"),
        (json.dumps({"embed_dim": 32, "output_layers": [0]}), "tubelet_size"),
        (json.dumps({**good, "embed_dim": "32"}), "embed_dim"),
        (json.dumps({**good, "tubelet_size": 0}), "tubelet_size"),
        (json.dumps({**good, "tubelet_size": True}), "tubelet_size"),
        (json.dumps({**good, "output_layers": []}), "output_layers"),
        (json.dumps({**good, "output_layers": [0, 1.0]}), "output_layers"),
    ]
    for text, match in cases:
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            read_bundle_config(tmp_path)
    path.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_bundle_config(tmp_path)


def test_loader_accepts_matching_bundle(tiny_encoder, tmp_path):
    bundle = tmp_path / "bundle"
    digest = write_bundle(bundle, tiny_encoder)
    assert len(digest) == 64
    info = read_bundle_config(bundle)
    kwargs = loader_kwargs(
        bundle, expected_sha256=digest.upper(), expected_config_sha256=sha256_file(bundle / "config.json").upper(),
        expected_latent_dim=info["target_dim"], expected_tubelet_size=info["tubelet_size"],
    )
    encoder = load_tactile_encoder(bundle, **kwargs)
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
    state = tiny_encoder.state_dict()
    assert all(torch.equal(value, state[key]) for key, value in encoder.state_dict().items())
    tactile = make_input("visuotactile", "z")
    assert torch.equal(encode_tactile(encoder, tactile).latent, encode_tactile(tiny_encoder, tactile).latent)
    with pytest.raises(TypeError):  # keyword-only after bundle_dir
        load_tactile_encoder(bundle, digest, kwargs["expected_config_sha256"], "cpu", WINDOW, 64, 2)


def test_loader_rejects_bad_bundles(tiny_encoder, tmp_path, monkeypatch):
    import tactile_jepa_inference

    bundle = tmp_path / "bundle"
    write_bundle(bundle, tiny_encoder)
    with pytest.raises(ValueError, match="tubelet_size"):
        load_tactile_encoder(bundle, **loader_kwargs(bundle, window=15))
    with pytest.raises(ValueError, match="expected_latent_dim=48"):
        load_tactile_encoder(bundle, **loader_kwargs(bundle, expected_latent_dim=48))
    with pytest.raises(ValueError, match="expected_tubelet_size=4"):
        load_tactile_encoder(bundle, **loader_kwargs(bundle, expected_tubelet_size=4))
    for name in ("expected_sha256", "expected_config_sha256"):
        good = loader_kwargs(bundle)[name]
        for bad in (good[:-1], "g" * 64, None):
            with pytest.raises(ValueError, match=f"{name} must be a sha256 as 64 hex characters"):
                load_tactile_encoder(bundle, **loader_kwargs(bundle, **{name: bad}))

    def must_not_load(*args, **kwargs):
        raise AssertionError("load_encoder called before the sha256 checks")

    monkeypatch.setattr(tactile_jepa_inference, "load_encoder", must_not_load)
    for name in ("expected_sha256", "expected_config_sha256"):
        good = loader_kwargs(bundle)[name]
        wrong = ("0" if good[0] != "0" else "1") + good[1:]
        with pytest.raises(ValueError, match="sha256 mismatch"):
            load_tactile_encoder(bundle, **loader_kwargs(bundle, **{name: wrong}))
    pinned = loader_kwargs(bundle)
    (bundle / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_tactile_encoder(bundle, **pinned)
    (bundle / "encoder.pt").unlink()
    with pytest.raises(FileNotFoundError, match="encoder.pt"):
        load_tactile_encoder(bundle, **pinned)


def test_loader_rejects_edited_config(tiny_encoder, tmp_path, monkeypatch):
    """A config.json edit that keeps every tensor shape valid is still caught, by its sha256."""
    import tactile_jepa_inference

    bundle = tmp_path / "bundle"
    write_bundle(bundle, tiny_encoder)
    pinned = loader_kwargs(bundle)
    edited = {**tiny_encoder.config.to_dict(), "num_heads": 1}  # same parameter shapes, different model
    (bundle / "config.json").write_text(json.dumps(edited))
    tactile_jepa_inference.load_encoder(bundle)  # LingBot itself would accept it
    assert read_bundle_config(bundle)["target_dim"] == pinned["expected_latent_dim"]

    def must_not_load(*args, **kwargs):
        raise AssertionError("load_encoder called before the sha256 checks")

    monkeypatch.setattr(tactile_jepa_inference, "load_encoder", must_not_load)
    with pytest.raises(ValueError, match="sha256 mismatch for .*config.json"):
        load_tactile_encoder(bundle, **pinned)


# ---------------------------------------------------------------- clip monitoring


def test_scaled_clip_fraction_known_answer():
    # [T=2, M=2, 3] stored [dx, dy, Z]; contract rotation gives canonical [dy, -dx, Z]; scales (1, 2, 10).
    signal = torch.tensor([
        [[0.5, -1.0, 10.0], [3.0, 0.0, 5.0]],
        [[-0.2, 2.5, -1.0], [0.0, 0.0, 12.0]],
    ])
    kwargs = dict(rotation=ROTATION, coverage_mask=[True, True], scales_xyz=[1.0, 2.0, 10.0])
    # Scaled canonical values: X = dy / 1, Y = -dx / 2, Z = Z / 10
    #   t0 m0: X -1.0 (clip), Y -0.25, Z 1.0 (clip) | t0 m1: X 0.0, Y -1.5 (clip), Z 0.5
    #   t1 m0: X  2.5 (clip), Y  0.1,  Z -0.1       | t1 m1: X 0.0, Y  0.0,       Z 1.2 (clip)
    assert scaled_clip_fraction(signal, measurement="xyz", **kwargs) == pytest.approx(5 / 12)
    assert scaled_clip_fraction(signal, measurement="z", **kwargs) == pytest.approx(2 / 4)
    # Uncovered point m1 is ignored; batched input gives the same fraction.
    masked = {**kwargs, "coverage_mask": [True, False]}
    assert scaled_clip_fraction(signal, measurement="xyz", **masked) == pytest.approx(3 / 6)
    assert scaled_clip_fraction(signal.expand(3, -1, -1, -1), measurement="z", **masked) == pytest.approx(1 / 2)
    assert scaled_clip_fraction(signal * 0.0, measurement="xyz", **kwargs) == 0.0
    with pytest.raises(ValueError, match="scales_xyz"):
        scaled_clip_fraction(signal, measurement="z", **{**kwargs, "scales_xyz": [1.0, 0.0, 1.0]})
    with pytest.raises(ValueError, match="Z"):
        scaled_clip_fraction(signal, measurement="z", **{**kwargs, "rotation": [[1, 0, 0], [0, 0, -1], [0, 1, 0]]})


def test_rotation_z_tolerance_matches_config():
    """Z row/column use the config's 1e-6 tolerance (orthonormality keeps 1e-5 slack for float32)."""
    signal = stored_signal()
    kwargs = dict(coverage_mask=[True] * POINTS, measurement="z", scales_xyz=[1, 1, Z_SCALE])
    leak = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 3e-6, 1.0]]  # orthonormal within 1e-5, Z off by 3e-6
    with pytest.raises(ValueError, match="Z"):
        scaled_clip_fraction(signal, rotation=leak, **kwargs)
    with pytest.raises(ValueError, match="Z"):
        build_tactile_input(signal, rotation=leak, pos_xyz=canonical_positions(12.2), finger="index", modality="visuotactile", **kwargs)
    tiny = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 5e-7, 1.0]]
    assert scaled_clip_fraction(signal, rotation=tiny, **kwargs) == scaled_clip_fraction(signal, rotation=ROTATION, **kwargs)
