"""Sequential or guided RTC execution, with one outstanding prediction."""
import asyncio
import logging
import numpy as np


def validate_ema_config(joint_alpha, gripper_alpha, gripper_jump_threshold):
    for name, value in (("joint_ema_alpha", joint_alpha), ("gripper_ema_alpha", gripper_alpha)):
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be finite and within (0, 1]")
    if not np.isfinite(gripper_jump_threshold) or gripper_jump_threshold < 0:
        raise ValueError("gripper_ema_jump_threshold must be finite and nonnegative")


# Left arm only (doc/tactile_integration.md section 1): joints 0-5, gripper 6.
JOINT_INDICES = np.r_[0:6]
GRIPPER_INDICES = np.array([6])


async def execute_chunks(policy, environment, *, payload_fn, extract_fn, rate_limit_fn,
                         gripper_fn, state_key, action_horizon, control_hz, max_steps,
                         timeout, max_delta, log, clock, sleep, ema_enabled=True,
                         joint_ema_alpha=0.25, gripper_ema_alpha=0.5,
                         gripper_ema_jump_threshold=0.4,
                         joint_indices=JOINT_INDICES, gripper_indices=GRIPPER_INDICES):
    validate_ema_config(joint_ema_alpha, gripper_ema_alpha, gripper_ema_jump_threshold)
    joint_indices, gripper_indices = np.asarray(joint_indices), np.asarray(gripper_indices)
    metadata = (getattr(policy, "metadata", None) or {}).get("policy", {})
    rtc = bool(metadata.get("rtc_enabled"))
    horizon = int(metadata["chunk_size"]) if rtc else action_horizon
    logger = logging.getLogger(__name__)
    logger.info("Execution mode=%s prediction_steps=%d control_hz=%.2f", "guided RTC" if rtc else "sequential", horizon, control_hz)
    logger.info("EMA enabled=%s joint_alpha=%.3f gripper_alpha=%.3f gripper_jump_threshold=%.3f binary_gripper=%s",
                ema_enabled, joint_ema_alpha, gripper_ema_alpha, gripper_ema_jump_threshold,
                gripper_fn is not None)
    period = 1 / control_hz
    pending = None
    last_sent = None
    delay = 1
    step = 0
    previous_send_started = None

    async def request(observation, prefix=None):
        payload = payload_fn(observation)
        if rtc:
            payload.update(prev_chunk_left_over=prefix,
                           inference_delay=delay if prefix is not None else 0)
        return await asyncio.wait_for(policy.infer(payload), timeout)

    def unpack(response):
        actions = extract_fn(response, horizon)
        model = None
        if rtc:
            model = np.asarray(response.get("model_action"), dtype=np.float32)
            if model.shape != actions.shape or not np.isfinite(model).all():
                raise ValueError("Invalid RTC model-space actions")
        return actions, model

    try:
        started = clock()
        observation = environment.get_observation()
        initial_state = np.asarray(observation[state_key], dtype=np.float64).copy()
        actions, model = unpack(await request(observation))
        delay = max(1, int(np.ceil((clock() - started) / period)) + 2)
        index = 0
        deadline = clock()
        while step < max_steps:
            if pending is not None and pending.done():
                response = pending.result()
                pending = None
                incoming, incoming_model = unpack(response)
                consumed = step - request_step
                elapsed = max(consumed, int(np.ceil((clock() - request_started) / period)))
                delay = max(1, elapsed + 2)
                logger.info("RTC result: elapsed_steps=%d executed_steps=%d alignment_steps=%d next_delay=%d", elapsed, consumed, consumed, delay)
                if elapsed >= len(incoming):
                    raise RuntimeError("RTC prediction expired; stopping")
                joints = joint_indices
                seam_delta = None if last_sent is None else float(np.max(np.abs(incoming[consumed, joints] - last_sent[joints])))
                revision_delta = float(np.max(np.abs(incoming[consumed, joints] - actions[index, joints]))) if index < len(actions) else None
                logger.info("RTC seam: target_step_delta_rad=%s revised_next_target_delta_rad=%s", seam_delta, revision_delta)
                if log is not None:
                    log.write("rtc_switch", executed_steps=consumed, elapsed_steps=elapsed,
                              target_step_delta_rad=seam_delta, revised_next_target_delta_rad=revision_delta)
                # This executor advances one action per successful apply_action,
                # including when a tick overruns. The prefix is indexed by those
                # actions, not wall-clock slots. Time-based slicing skips targets.
                actions, model, index = incoming[consumed:], incoming_model[consumed:], 0
            remaining = len(actions) - index
            if remaining == 0:
                if rtc:
                    raise RuntimeError("RTC queue exhausted; stopping")
                observation = environment.get_observation()
                last_sent = np.asarray(environment.apply_action(observation[state_key], pace=False))
                actions, model = unpack(await request(observation))
                index = 0
                deadline = clock()
                remaining = len(actions)
            if rtc and pending is None and remaining <= max(15, delay + 5):
                if remaining <= delay:
                    raise RuntimeError("RTC prefix cannot cover observed latency")
                request_started = clock()
                observation = environment.get_observation()
                observation_ms = (clock() - request_started) * 1000
                logger.info("RTC observation acquisition %.1f ms", observation_ms)
                request_step = step
                pending = asyncio.create_task(request(observation, model[index:].copy()))
            action = np.array(actions[index], dtype=np.float64, copy=True)
            previous = last_sent if last_sent is not None else initial_state
            gripper_jump = np.zeros(len(gripper_indices), dtype=bool)
            if ema_enabled:
                # Only executed targets advance the filter. The model-space RTC
                # prefix stays raw, and hardware-limited output anchors the next step.
                action[joint_indices] = previous[joint_indices] + joint_ema_alpha * (
                    action[joint_indices] - previous[joint_indices])
                if gripper_fn is None:
                    delta = action[gripper_indices] - previous[gripper_indices]
                    gripper_jump = np.abs(delta) > gripper_ema_jump_threshold
                    action[gripper_indices] = np.where(
                        gripper_jump, action[gripper_indices],
                        previous[gripper_indices] + gripper_ema_alpha * delta)
            if gripper_fn is not None:
                action = gripper_fn(action, previous)
            filtered_action = action.copy()
            action = rate_limit_fn(action, last_sent, max_delta)
            send_started = clock()
            interval_ms = None if previous_send_started is None else (send_started - previous_send_started) * 1000
            previous_send_started = send_started
            joint_delta = None if last_sent is None else float(np.max(np.abs(action[joint_indices] - last_sent[joint_indices])))
            last_sent = np.asarray(environment.apply_action(action, pace=False), dtype=np.float64)
            apply_ms = (clock() - send_started) * 1000
            if interval_ms is not None and interval_ms > period * 1500:
                logger.warning("Control gap: interval=%.1f ms target=%.1f ms apply=%.1f ms joint_target_delta=%.5f rad",
                               interval_ms, period * 1000, apply_ms, joint_delta)
            if log is not None:
                log.write("control_step", control_timestep=step, rtc=rtc,
                          queued_action=actions[index].tolist(), applied_action=last_sent.tolist(),
                          filtered_action=filtered_action.tolist(), ema_enabled=ema_enabled,
                          gripper_ema_jump=gripper_jump.tolist(),
                          send_started_monotonic=send_started, send_interval_ms=interval_ms,
                          apply_action_ms=apply_ms, joint_target_delta_rad=joint_delta,
                          action_stages_ms=dict(getattr(environment, "last_action_timing_ms", {})))
            index += 1
            step += 1
            deadline = max(deadline + period, clock())
            await sleep(max(0, deadline - clock()))
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        if last_sent is not None:
            hold = getattr(environment, "hold", None)
            if callable(hold):
                hold()  # measured state only: a camera or GelSight failure must not block the stop
            else:
                observation = environment.get_observation()
                environment.apply_action(observation[state_key], pace=False)
