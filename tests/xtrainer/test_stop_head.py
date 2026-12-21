"""Pi05 stop head (doc/pi05_stop_head.md): lm_head continue/stop logits at the last valid language token.

The real ``PaliGemmaWithExpertModel`` is used (so the final RMSNorm, the joint layers and the KV-cache
prefix pass are the production code), shrunk to one tiny layer per tower and a tiny SigLIP so it runs on
CPU in seconds. Only the vocabulary keeps its real size (257,152 rows, fixed in the model code).
"""

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi05 import modeling_pi05  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import STOP_LABEL_KEY, PI05Config  # noqa: E402
from lerobot.processor.converters import batch_to_transition, transition_to_batch  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

CAMERAS = ("observation.images.top", "observation.images.left_wrist")
STOP_IDS = [6551, 7282]  # "continue", "stop" in the PaliGemma tokenizer
RES, CHUNK, LANG = 28, 4, 7


@pytest.fixture(autouse=True)
def tiny_real_backbone(monkeypatch):
    sizes = {"gemma_2b": (64, 128), "gemma_300m": (32, 64)}
    monkeypatch.setattr(modeling_pi05, "get_gemma_config",
                        lambda v: modeling_pi05.GemmaConfig(sizes[v][0], 1, sizes[v][1], 8, 1, 8))  # 8 heads: hard-coded in the joint layer
    original = modeling_pi05.PaliGemmaForConditionalGenerationWithPiGemma

    def small_vision(config):
        vision = config.vision_config
        vision.hidden_size, vision.intermediate_size, vision.num_hidden_layers = 32, 64, 1
        vision.num_attention_heads, vision.patch_size, vision.image_size = 2, 14, RES
        vision.projection_dim = config.text_config.hidden_size
        return original(config=config)

    monkeypatch.setattr(modeling_pi05, "PaliGemmaForConditionalGenerationWithPiGemma", small_vision)


def make_config(stop_head=True, **overrides):
    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,))}
    inputs.update({cam: PolicyFeature(type=FeatureType.VISUAL, shape=(3, RES, RES)) for cam in CAMERAS})
    kwargs = dict(device="cpu", dtype=torch.float32, chunk_size=CHUNK, n_action_steps=CHUNK, image_resolution=(RES, RES),
                  num_inference_steps=2, input_features=inputs,
                  output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))})
    if stop_head:
        kwargs.update(stop_head=True, stop_token_ids=STOP_IDS)
    kwargs.update(overrides)
    return PI05Config(**kwargs)


def make_policy(stop_head=True, **overrides):
    torch.manual_seed(0)
    policy = modeling_pi05.PI05Policy(make_config(stop_head, **overrides))
    policy.eval()
    return policy


def make_batch(batch=3, valid=(7, 5, 3), labels=(0, 1, -1), seed=0):
    gen = torch.Generator().manual_seed(seed)
    out = {cam: torch.rand(batch, 3, RES, RES, generator=gen) for cam in CAMERAS}
    out["observation.state"] = torch.rand(batch, 7, generator=gen)
    out[OBS_LANGUAGE_TOKENS] = torch.randint(0, 1000, (batch, LANG), generator=gen)
    out[OBS_LANGUAGE_ATTENTION_MASK] = torch.arange(LANG)[None, :] < torch.tensor(valid)[:, None]
    out[ACTION] = torch.rand(batch, CHUNK, 7, generator=gen)
    out[STOP_LABEL_KEY] = torch.tensor(labels)[:, None]  # int64 [B, 1] as LeRobot loads phase_index
    return out


def training_logits(policy, batch):
    images, img_masks = policy._preprocess_images(batch)
    actions = policy.prepare_action(batch)
    _, logits = policy.model.forward(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                     actions, torch.randn_like(actions), torch.full((actions.shape[0],), 0.5),
                                     return_stop_logits=True)
    return logits


# ---------------------------------------------------------------- config


def test_config_validation():
    with pytest.raises(ValueError, match="stop_token_ids"):
        make_config(stop_token_ids=None)
    with pytest.raises(ValueError, match="stop_token_ids"):
        make_config(stop_token_ids=[5, 5])
    with pytest.raises(ValueError, match="stop_pos_weight"):
        make_config(stop_pos_weight=0)
    with pytest.raises(ValueError, match="train_expert_only"):
        make_config(train_expert_only=True)
    assert make_config(stop_token_ids=(1, 2)).stop_token_ids == [1, 2]
    assert make_config(stop_head=False).stop_head is False


def test_phase_index_survives_the_processor_conversion():
    batch = {"observation.state": torch.zeros(2, 7), STOP_LABEL_KEY: torch.tensor([[0], [1]])}
    assert torch.equal(transition_to_batch(batch_to_transition(batch))[STOP_LABEL_KEY], batch[STOP_LABEL_KEY])


def test_readout_index_and_padding_checks():
    masks = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    assert modeling_pi05.stop_readout_index(10, masks).tolist() == [8, 6, 9]
    with pytest.raises(ValueError, match="right-padded"):
        modeling_pi05.stop_readout_index(10, torch.tensor([[0, 1, 1, 1]], dtype=torch.bool))
    with pytest.raises(ValueError, match="no valid"):
        modeling_pi05.stop_readout_index(10, torch.zeros(1, 4, dtype=torch.bool))


# ---------------------------------------------------------------- model


def test_training_and_inference_read_the_same_normed_state():
    policy = make_policy()
    batch = make_batch()
    with torch.no_grad():
        train = training_logits(policy, batch)
        actions, stop_prob = policy.predict_action_chunk_with_stop(batch)
    assert train.shape == (3, 2) and train.dtype == torch.float32
    assert actions.shape == (3, CHUNK, 7) and stop_prob.shape == (3,)
    torch.testing.assert_close(torch.softmax(train, -1)[:, 1], stop_prob, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(policy.predict_stop_prob(batch), stop_prob)  # prefix-only path (offline eval)

    # By hand: final-normed prefix output at the last valid language token times the two embedding rows.
    model = policy.model
    images, img_masks = policy._preprocess_images(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    lm = model.paligemma_with_expert.paligemma.model.language_model
    seen = {}
    hook = lm.norm.register_forward_hook(lambda module, args, out: seen.update(pre=args[0], post=out[0]))
    with torch.no_grad():
        embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks)
        att_4d = model._prepare_attention_masks_4d(modeling_pi05.make_att_2d_masks(pad, att))
        lm.forward(inputs_embeds=embs, attention_mask=att_4d, position_ids=torch.cumsum(pad, 1) - 1)
    hook.remove()
    last_layer, normed = seen["pre"], seen["post"]
    index = embs.shape[1] - LANG + masks.sum(-1) - 1
    rows = lm.get_input_embeddings().weight[STOP_IDS]
    expected = normed[torch.arange(3), index] @ rows.T
    torch.testing.assert_close(train, expected, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(last_layer[torch.arange(3), index], normed[torch.arange(3), index])  # norm applied


def test_padding_does_not_move_the_readout():
    policy = make_policy()
    batch = make_batch()
    changed = {k: v.clone() for k, v in batch.items()}
    changed[OBS_LANGUAGE_TOKENS][1, 5:] = 3  # padded positions of sample 1 (5 valid tokens)
    with torch.no_grad():
        a, b = training_logits(policy, batch), training_logits(policy, changed)
    torch.testing.assert_close(a, b)
    changed[OBS_LANGUAGE_TOKENS][1, 4] = (changed[OBS_LANGUAGE_TOKENS][1, 4] + 1) % 1000  # last valid token
    with torch.no_grad():
        assert not torch.allclose(training_logits(policy, changed)[1], a[1])


def test_disabled_head_leaves_actions_and_loss_unchanged():
    batch = make_batch(labels=(0, 0, 0))
    off, on = make_policy(stop_head=False), make_policy()
    assert off.state_dict().keys() == on.state_dict().keys()  # no new parameters
    torch.manual_seed(5)
    noise = torch.randn(3, CHUNK, 32)
    with torch.no_grad():
        a = off.predict_action_chunk(batch, noise=noise)
        b, _ = on.predict_action_chunk_with_stop(batch, noise=noise)
        c = on.predict_action_chunk(batch, noise=noise)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, c)
    off.train(), on.train()
    torch.manual_seed(7)
    loss_off, dict_off = off.forward(batch)
    torch.manual_seed(7)
    loss_on, dict_on = on.forward(batch)
    assert "stop_loss" not in dict_off
    assert dict_on["flow_loss"] == pytest.approx(dict_off["loss"], rel=1e-6)
    assert loss_on.item() == pytest.approx(dict_off["loss"] + 0.5 * dict_on["stop_loss"], rel=1e-5)
    with pytest.raises(RuntimeError, match="stop_head=True"):
        off.predict_action_chunk_with_stop(batch)


def test_loss_weights_ignore_and_gradients():
    policy = make_policy(stop_pos_weight=3.0, stop_loss_weight=2.0)
    policy.train()
    batch = make_batch()
    with torch.no_grad():
        logits = training_logits(policy, batch)  # same prefix as in forward (prefix never sees the suffix)
    log_p = torch.log_softmax(logits, -1)
    expected = (-log_p[0, 0] * 1.0 - log_p[1, 1] * 3.0) / (1.0 + 3.0)  # sample 2 is ignored (-1)
    loss, info = policy.forward(batch)
    assert info["stop_loss"] == pytest.approx(expected.item(), rel=1e-5)
    assert loss.item() == pytest.approx(info["flow_loss"] + 2.0 * info["stop_loss"], rel=1e-5)

    policy.zero_grad()
    per_sample, info = policy.forward(batch, reduction="none")
    assert per_sample.shape == (3,)
    per_sample.sum().backward()
    lm = policy.model.paligemma_with_expert.paligemma.model.language_model
    assert lm.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0

    # The stop loss alone reaches the VLM layers (not only through the flow loss).
    policy.zero_grad()
    images, img_masks = policy._preprocess_images(batch)
    actions = policy.prepare_action(batch)
    _, logits = policy.model.forward(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                     actions, torch.randn_like(actions), torch.full((3,), 0.5), return_stop_logits=True)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 1])).backward()
    assert lm.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    assert lm.get_input_embeddings().weight.grad is not None  # tied rows; frozen by LoRA in practice


def test_gradient_checkpointing_path_gives_the_same_logits():
    policy = make_policy()
    batch = make_batch()
    policy.train()
    torch.manual_seed(1)
    plain = training_logits(policy, batch).detach()
    policy.model.gradient_checkpointing_enable()
    torch.manual_seed(1)
    checkpointed = training_logits(policy, batch)
    checkpointed.sum().backward()
    torch.testing.assert_close(plain, checkpointed.detach(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("labels,match", [((0, 2, 1), "only 0"), ((0, 1), "2 labels")])
def test_bad_labels_are_rejected(labels, match):
    policy = make_policy()
    batch = make_batch()
    batch[STOP_LABEL_KEY] = torch.tensor(labels)[:, None]
    with pytest.raises(ValueError, match=match):
        policy.forward(batch)
    del batch[STOP_LABEL_KEY]
    with pytest.raises(ValueError, match=STOP_LABEL_KEY):
        policy.forward(batch)
