"""Task 3: GelSight tokens in the Pi05 prefix (doc/archive/tactile_integration.md).

PaliGemma is replaced by a small stand-in with the same call surface (``embed_image``,
``embed_language_tokens``, ``forward``), so these tests run on CPU in seconds and check the
wiring: prefix layout and masks, gradient isolation of the frozen encoder, inference batching,
first load from a state dict without readout keys, and the PEFT targets. Loading the real
``lerobot/pi05_base`` is covered by the smoke script described in the plan, not here.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi05 import modeling_pi05  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import TACTILE_GELSIGHT_KEY, PI05Config  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

ROWS, COLS, PITCH_MM, RADIUS_MM = 7, 9, 1.8, 10.2
POINTS = ROWS * COLS
WINDOW, TUBELET, LATENT_DIM, QUERIES = 16, 2, 64, 4
ROTATION = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
IMG_TOKENS, VLM_WIDTH, EXPERT_WIDTH, VOCAB = 4, 32, 16, 64
CAMERAS = ("observation.images.top", "observation.images.left_wrist")


# ---------------------------------------------------------------- stand-ins


class FakePaliGemmaWithExpert(nn.Module):
    """Minimal PaliGemmaWithExpertModel: every output depends on the whole prefix."""

    def __init__(self, vlm_config, action_expert_config, **kwargs):
        super().__init__()
        self.image_proj = nn.Linear(3, vlm_config.width)
        self.token_emb = nn.Embedding(VOCAB, vlm_config.width)
        self.prefix_to_expert = nn.Linear(vlm_config.width, action_expert_config.width)
        self.calls = []
        weight = SimpleNamespace(weight=torch.zeros(1))
        layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=weight))
        self.paligemma = SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer], config=SimpleNamespace()))
        )
        self.gemma_expert = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace()))

    def embed_image(self, img):
        return self.image_proj(img.mean(dim=(2, 3)))[:, None].expand(-1, IMG_TOKENS, -1)

    def embed_language_tokens(self, tokens):
        return self.token_emb(tokens)

    def forward(self, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache, adarms_cond=None):
        prefix, suffix = inputs_embeds
        self.calls.append({"prefix": prefix, "attention_mask": attention_mask, "position_ids": position_ids})
        context = prefix if prefix is not None else past_key_values
        if suffix is None:
            return [prefix, None], context
        out = suffix + self.prefix_to_expert(context.float().mean(dim=1))[:, None]
        return [prefix, out], None


@pytest.fixture(autouse=True)
def tiny_backbone(monkeypatch):
    sizes = {"gemma_2b": VLM_WIDTH, "gemma_300m": EXPERT_WIDTH}
    monkeypatch.setattr(
        modeling_pi05,
        "get_gemma_config",
        lambda variant: modeling_pi05.GemmaConfig(sizes[variant], 1, 2 * sizes[variant], 2, 1, sizes[variant] // 2),
    )
    monkeypatch.setattr(modeling_pi05, "PaliGemmaWithExpertModel", FakePaliGemmaWithExpert)
    monkeypatch.setattr(modeling_pi05, "clone_past_key_values", lambda cache: cache)


def positions():
    pos = []
    for row in range(ROWS):
        for col in range(COLS):
            u, v = (col - 4) * PITCH_MM, (row - 3) * PITCH_MM
            pos.append([v / RADIUS_MM, -u / RADIUS_MM, 0.0])
    return pos


def features():
    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,))}
    inputs.update({cam: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)) for cam in CAMERAS})
    inputs[TACTILE_GELSIGHT_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(POINTS, 3))
    return inputs, {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}


def make_config(use_tactile=True, bundle=None, **overrides):
    inputs, outputs = features()
    if not use_tactile:
        inputs.pop(TACTILE_GELSIGHT_KEY)
    kwargs = dict(device="cpu", dtype=torch.float32, chunk_size=6, n_action_steps=6, input_features=inputs, output_features=outputs)
    if use_tactile:
        from lerobot.policies.pi05.tactile import sha256_file

        kwargs.update(
            use_tactile=True,
            tactile_bundle=str(bundle) if bundle else "missing-bundle",
            tactile_bundle_sha256=sha256_file(bundle / "encoder.pt") if bundle else "0" * 64,
            tactile_bundle_config_sha256=sha256_file(bundle / "config.json") if bundle else "1" * 64,
            tactile_latent_dim=LATENT_DIM,
            tactile_tubelet_size=TUBELET,
            tactile_queries=QUERIES,
            tactile_window=WINDOW,
            tactile_modality="magnetic",
            tactile_measurement="xyz",
            tactile_pos_xyz=positions(),
            tactile_coverage_mask=[True] * POINTS,
            tactile_scales_xyz=[1.0, 1.0, 36.0],
            tactile_signal_rotation=ROTATION,
        )
    kwargs.update(overrides)
    return PI05Config(**kwargs)


@pytest.fixture
def bundle(tmp_path):
    """A tiny random LingBot-Touch bundle (embed_dim 32 x 2 output layers = latent 64)."""
    pytest.importorskip("tactile_jepa_inference")
    pytest.importorskip("data_interfaces")
    import json

    from tactile_jepa_inference import EncoderConfig, TargetEncoder
    from tactile_jepa_inference.config import MODALITIES, ROPE_MODE

    torch.manual_seed(0)
    encoder = TargetEncoder(
        EncoderConfig(
            embed_dim=32, depth=2, num_heads=2, tubelet_size=TUBELET, mlp_ratio=2.0, output_layers=(0, 1),
            group_by_source={name: name for name in MODALITIES},
            address_rope={"mode": ROPE_MODE, "time_theta": 100.0, "finger_theta": 10.0,
                          "spatial_theta": 100.0, "spatial_coordinate_scale": 10.0},
            use_shared_projector=True,
        )
    )
    directory = tmp_path / "bundle"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(encoder.config.to_dict()))
    torch.save(encoder.state_dict(), directory / "encoder.pt")
    return directory


def make_policy(**kwargs):
    torch.manual_seed(1)
    return modeling_pi05.PI05Policy(make_config(**kwargs))


def tactile_window(batch=2, seed=0):
    gen = torch.Generator().manual_seed(seed)
    dxdy = torch.rand(batch, WINDOW, POINTS, 2, generator=gen) * 1.8 - 0.9
    z = torch.rand(batch, WINDOW, POINTS, 1, generator=gen) * 25.0
    return torch.cat((dxdy, z), dim=-1)


def make_batch(batch=2, tactile=True, seed=0):
    gen = torch.Generator().manual_seed(seed)
    out = {cam: torch.rand(batch, 3, 32, 32, generator=gen) for cam in CAMERAS}
    out["observation.state"] = torch.rand(batch, 7, generator=gen)
    out[OBS_LANGUAGE_TOKENS] = torch.randint(0, VOCAB, (batch, 5), generator=gen)
    out[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones(batch, 5, dtype=torch.bool)
    out[ACTION] = torch.rand(batch, 6, 7, generator=gen)
    if tactile:
        out[TACTILE_GELSIGHT_KEY] = tactile_window(batch, seed)
    return out


def random_latent(batch=2):
    tokens_per_time = POINTS
    time_id = torch.arange(WINDOW // TUBELET).repeat_interleave(tokens_per_time)
    return torch.randn(batch, len(time_id), LATENT_DIM), time_id


def prefix_inputs(policy, batch):
    images, img_masks = policy._preprocess_images(batch)
    return images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]


# ---------------------------------------------------------------- model only (no LingBot needed)


def test_disabled_model_is_unchanged():
    policy = make_policy(use_tactile=False)
    assert policy.model.tactile_readout is None
    assert not any("tactile" in key for key in policy.state_dict())
    assert "model.tactile_readout" not in policy._get_default_peft_targets()["modules_to_save"]
    with pytest.raises(ValueError, match="use_tactile=False"):
        policy.model.embed_prefix(*prefix_inputs(policy, make_batch(tactile=False)), None, None, *random_latent())


def test_readout_shapes_follow_config():
    readout = make_policy().model.tactile_readout
    assert (readout.latent_dim, readout.width, readout.num_time_ids, readout.num_queries) == (
        LATENT_DIM, VLM_WIDTH, WINDOW // TUBELET, QUERIES
    )
    assert all(p.dtype == torch.float32 for p in readout.parameters())


def test_prefix_inserts_k_tokens_after_images():
    policy = make_policy()
    batch = make_batch(tactile=False)
    latent, time_id = random_latent()
    embs, pad, att = policy.model.embed_prefix(*prefix_inputs(policy, batch), None, None, latent, time_id)

    images_len = IMG_TOKENS * len(CAMERAS)
    lang_len = batch[OBS_LANGUAGE_TOKENS].shape[1]
    assert embs.shape == (2, images_len + QUERIES + lang_len, VLM_WIDTH)
    assert pad.shape == att.shape == embs.shape[:2]
    assert pad[:, images_len : images_len + QUERIES].all()
    assert not att.any()  # images, tactile and language all attend bidirectionally within the prefix
    expected = policy.model.tactile_readout(latent, time_id)
    torch.testing.assert_close(embs[:, images_len : images_len + QUERIES], expected)
    lang = policy.model.paligemma_with_expert.embed_language_tokens(batch[OBS_LANGUAGE_TOKENS])
    torch.testing.assert_close(embs[:, images_len + QUERIES :], lang)


def test_prefix_requires_tactile_when_enabled():
    policy = make_policy()
    with pytest.raises(ValueError, match="requires tactile_latent"):
        policy.model.embed_prefix(*prefix_inputs(policy, make_batch(tactile=False)))


def test_first_load_keeps_fresh_readout_and_later_loads_learned_values():
    policy = make_policy()
    base = {k: v for k, v in policy.state_dict().items() if not k.startswith("model.tactile_readout.")}
    fresh = {k: v.clone() for k, v in policy.state_dict().items() if k.startswith("model.tactile_readout.")}
    assert fresh
    prepared = policy._prepare_pretrained_state_dict(dict(base))
    policy.load_state_dict(prepared, strict=True)  # pi05_base / LoRA base: no readout keys, no error
    for key, value in fresh.items():
        torch.testing.assert_close(policy.state_dict()[key], value)

    learned = {k: torch.full_like(v, 0.5) for k, v in fresh.items()}
    prepared = policy._prepare_pretrained_state_dict({**base, **learned})
    policy.load_state_dict(prepared, strict=True)
    for key in fresh:
        torch.testing.assert_close(policy.state_dict()[key], learned[key])


def test_peft_saves_readout_in_full():
    targets = make_policy()._get_default_peft_targets()
    assert "model.tactile_readout" in targets["modules_to_save"]


def test_batch_without_gelsight_is_rejected():
    policy = make_policy()
    with pytest.raises(ValueError, match=TACTILE_GELSIGHT_KEY):
        policy.forward(make_batch(tactile=False))


@pytest.mark.parametrize(
    "shape",
    [(2, WINDOW - 2, POINTS, 3), (2, WINDOW, POINTS - 1, 3), (2, WINDOW, POINTS, 2), (2, POINTS, 3), (WINDOW, POINTS, 3)],
)
def test_bad_training_window_shape(shape):
    batch = make_batch()
    batch[TACTILE_GELSIGHT_KEY] = torch.zeros(shape)
    with pytest.raises(ValueError, match="must have shape"):
        make_policy().forward(batch)


def test_missing_bundle_fails_on_first_use():
    policy = make_policy()  # construction never opens the bundle
    with pytest.raises((FileNotFoundError, ImportError)):
        policy.forward(make_batch())


# ---------------------------------------------------------------- with a tiny LingBot-Touch bundle


def test_forward_trains_readout_never_encoder(bundle):
    policy = make_policy(bundle=bundle)
    policy.train()
    loss, info = policy.forward(make_batch())
    assert torch.isfinite(loss)
    loss.backward()

    encoder = policy.tactile_encoder
    assert not encoder.training
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    readout_grads = [p.grad for p in policy.model.tactile_readout.parameters()]
    assert all(g is not None for g in readout_grads)
    assert any(g.abs().sum() > 0 for g in readout_grads)

    encoder_params = {id(p) for p in encoder.parameters()}
    assert not encoder_params & {id(p) for p in policy.parameters()}
    assert not encoder_params & {id(p) for p in policy.get_optim_params()}
    assert not any("encoder" in name for name, _ in policy.named_modules())
    assert not any(k.startswith(("_tactile_encoder", "model._tactile")) for k in policy.state_dict())


def test_prefix_grows_by_k_in_the_backbone_call(bundle):
    with_tactile, without = make_policy(bundle=bundle), make_policy(use_tactile=False)
    with_tactile.forward(make_batch())
    without.forward(make_batch(tactile=False))
    grown = with_tactile.model.paligemma_with_expert.calls[-1]["prefix"].shape[1]
    base = without.model.paligemma_with_expert.calls[-1]["prefix"].shape[1]
    assert grown == base + QUERIES


def test_tactile_changes_the_actions(bundle):
    policy = make_policy(bundle=bundle)
    batch = make_batch(batch=1)
    noise = torch.randn(1, 6, policy.config.max_action_dim)
    a = policy.predict_action_chunk(batch, noise=noise)
    batch[TACTILE_GELSIGHT_KEY] = tactile_window(batch=1, seed=7)
    b = policy.predict_action_chunk(batch, noise=noise)
    assert a.shape == (1, 6, 7)
    assert not torch.allclose(a, b)


def test_inference_adds_the_batch_dimension(bundle):
    policy = make_policy(bundle=bundle)
    batch = make_batch(batch=1)
    noise = torch.randn(1, 6, policy.config.max_action_dim)
    batched = policy.predict_action_chunk(batch, noise=noise)
    batch[TACTILE_GELSIGHT_KEY] = batch[TACTILE_GELSIGHT_KEY][0]  # one [T,M,3] window
    single = policy.predict_action_chunk(batch, noise=noise)
    torch.testing.assert_close(single, batched)
    assert torch.isfinite(single).all()


def test_encoder_is_loaded_once_and_sha_checked(bundle, monkeypatch):
    from lerobot.policies.pi05 import tactile

    calls = []
    real = tactile.load_tactile_encoder
    monkeypatch.setattr(tactile, "load_tactile_encoder", lambda *a, **k: calls.append(k) or real(*a, **k))
    policy = make_policy(bundle=bundle)
    policy.forward(make_batch())
    policy.forward(make_batch())
    assert len(calls) == 1
    assert calls[0]["expected_sha256"] == policy.config.tactile_bundle_sha256

    wrong = make_policy(bundle=bundle, tactile_bundle_sha256="f" * 64)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        wrong.forward(make_batch())


def test_matches_manual_encode(bundle):
    """The policy path equals build_tactile_input -> encode_tactile -> readout, done by hand."""
    from lerobot.policies.pi05.tactile import build_tactile_input, encode_tactile

    policy = make_policy(bundle=bundle)
    batch = make_batch()
    latent, time_id = policy._encode_tactile(batch, inference=False)
    cfg = policy.config
    manual = encode_tactile(
        policy.tactile_encoder,
        build_tactile_input(
            batch[TACTILE_GELSIGHT_KEY], pos_xyz=cfg.tactile_pos_xyz, coverage_mask=cfg.tactile_coverage_mask,
            rotation=cfg.tactile_signal_rotation, finger=cfg.tactile_finger, modality=cfg.tactile_modality,
            measurement=cfg.tactile_measurement, scales_xyz=cfg.tactile_scales_xyz,
        ),
    )
    torch.testing.assert_close(latent, manual.latent)
    torch.testing.assert_close(time_id, manual.address.time_id)
    assert latent.shape == (2, (WINDOW // TUBELET) * POINTS, LATENT_DIM)


def test_readout_never_backpropagates_into_the_latent():
    policy = make_policy()
    latent, time_id = random_latent()
    latent.requires_grad_(True)
    policy.model.tactile_readout(latent, time_id).sum().backward()
    assert latent.grad is None


def test_readout_skips_value_checks_inside_the_policy():
    assert make_policy().model.tactile_readout.check_values is False


def test_inference_window_batch_must_match_observation(bundle):
    policy = make_policy(bundle=bundle)
    batch = make_batch(batch=2)
    batch[TACTILE_GELSIGHT_KEY] = batch[TACTILE_GELSIGHT_KEY][0]  # one window for two observations
    with pytest.raises(ValueError, match="batch size 1 but the observation batch has 2"):
        policy.predict_action_chunk(batch)


def test_encoder_ignores_autocast(bundle):
    policy = make_policy(bundle=bundle)
    batch = make_batch()
    reference, _ = policy._encode_tactile(batch, inference=False)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        latent, _ = policy._encode_tactile(batch, inference=False)
    assert latent.dtype == torch.float32
    torch.testing.assert_close(latent, reference)
