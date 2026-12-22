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


# Left arm only (doc/archive/tactile_integration.md section 1): joints 0-5, gripper 6.
JOINT_INDICES = np.r_[0:6]
GRIPPER_INDICES = np.array([6])
# Normalized gripper opening per control step during the stop-head release (about 1 s at 21 Hz).
STOP_GRIPPER_STEP = 0.05


def validate_stop_config(stop_threshold, stop_hold_s, rtc_request_every):
    if stop_threshold is not None and (not np.isfinite(stop_threshold) or not 0 < stop_threshold <= 1):
        raise ValueError("stop_threshold must be finite and within (0, 1]")
    if not np.isfinite(stop_hold_s) or stop_hold_s < 0:
        raise ValueError("stop_hold_s must be finite and nonnegative")
    if rtc_request_every is not None and (type(rtc_request_every) is not int or rtc_request_every <= 0):
        raise ValueError("rtc_request_every must be a positive integer")


class StopWindow:
    """Stop-head trigger (doc/pi05_stop_head.md 2.3): ``stop_prob >= threshold`` held for ``hold_s``.

    Time is the acquisition time of the observation each prediction used, not the arrival time of the
    response. Any prediction below the threshold resets the timer; ``hold_s = 0`` stops on the first one.
    """

    def __init__(self, threshold, hold_s):
        self.threshold, self.hold_s = float(threshold), float(hold_s)
        self.since = None

    def update(self, stop_prob, observed_at):
        if stop_prob < self.threshold:
            self.since = None
            return False, 0.0
        if self.since is None:
            self.since = observed_at
        held = observed_at - self.since
        return held >= self.hold_s, held


async def execute_chunks(policy, environment, *, payload_fn, extract_fn, rate_limit_fn,
                         gripper_fn, state_key, action_horizon, control_hz, max_steps,
                         timeout, max_delta, log, clock, sleep, ema_enabled=True,
                         joint_ema_alpha=0.25, gripper_ema_alpha=0.5,
                         gripper_ema_jump_threshold=0.4,
                         joint_indices=JOINT_INDICES, gripper_indices=GRIPPER_INDICES,
                         stop_threshold=None, stop_hold_s=0.0, rtc_request_every=None,
                         stop_gripper_step=STOP_GRIPPER_STEP, operator_stop=None):
    """Run the control loop; returns ``{"steps", "stopped", "stop_prob"}``.

    ``operator_stop`` is polled every step and while waiting for the policy; once it returns True the run
    ends and the arm holds where it is, with the gripper left alone (result key ``operator_stopped``).

    With a stop-head server (metadata ``stop_head``) every response's ``stop_prob`` is logged; with
    ``stop_threshold`` set the :class:`StopWindow` rule ends the run by opening the gripper smoothly to 1
    while the arm holds. ``rtc_request_every`` K also sends the next RTC request once K actions of the
    current chunk have run (whichever comes first with the remaining-actions rule).
    """
    validate_ema_config(joint_ema_alpha, gripper_ema_alpha, gripper_ema_jump_threshold)
    validate_stop_config(stop_threshold, stop_hold_s, rtc_request_every)
    if not np.isfinite(stop_gripper_step) or not 0 < stop_gripper_step <= 1:
        raise ValueError("stop_gripper_step must be within (0, 1]")
    joint_indices, gripper_indices = np.asarray(joint_indices), np.asarray(gripper_indices)
    metadata = (getattr(policy, "metadata", None) or {}).get("policy", {})
    rtc = bool(metadata.get("rtc_enabled"))
    stop_head = bool(metadata.get("stop_head"))
    if stop_threshold is not None and not stop_head:
        raise ValueError("stop_threshold needs a server whose checkpoint has the stop head (metadata stop_head)")
    window = StopWindow(stop_threshold, stop_hold_s) if stop_threshold is not None else None
    horizon = int(metadata["chunk_size"]) if rtc else action_horizon
    logger = logging.getLogger(__name__)
    logger.info("Execution mode=%s prediction_steps=%d control_hz=%.2f", "guided RTC" if rtc else "sequential", horizon, control_hz)
    if stop_head:
        logger.info("Stop head: threshold=%s hold_s=%.2f rtc_request_every=%s", stop_threshold, stop_hold_s,
                    rtc_request_every)
    logger.info("EMA enabled=%s joint_alpha=%.3f gripper_alpha=%.3f gripper_jump_threshold=%.3f binary_gripper=%s",
                ema_enabled, joint_ema_alpha, gripper_ema_alpha, gripper_ema_jump_threshold,
                gripper_fn is not None)
    period = 1 / control_hz
    pending = None
    last_sent = None
    delay = 1
    step = 0
    previous_send_started = None
    stop_state = {"last_observed_at": None, "stop_prob": None, "stopped": False}

    def observe(after_action=False):
        observed_at = clock()
        read = getattr(environment, "get_observation_after_action", None) if after_action else None
        return (read or environment.get_observation)(), observed_at

    def log_chunk(actions):
        """The actions the loop follows from this step on, until the next chunk replaces them."""
        if log is not None:
            log.write("action_chunk", control_timestep=step, monotonic=clock(),
                      actions=np.round(np.asarray(actions, dtype=np.float64), 5).tolist())

    def check_stop(response, observed_at):
        """Log the response's stop_prob and apply the time-window rule; True when the run must stop."""
        if not stop_head:
            return False
        stop_prob = response.get("stop_prob")
        if isinstance(stop_prob, bool) or not isinstance(stop_prob, (int, float, np.floating)) \
                or not np.isfinite(stop_prob) or not 0 <= stop_prob <= 1:
            raise ValueError(f"Stop-head server returned an invalid stop_prob {stop_prob!r}")
        stop_prob = float(stop_prob)
        previous = stop_state["last_observed_at"]
        interval = None if previous is None else observed_at - previous
        stop_state.update(last_observed_at=observed_at, stop_prob=stop_prob)
        triggered, held = window.update(stop_prob, observed_at) if window is not None else (False, 0.0)
        logger.info("Stop head: stop_prob=%.3f held_s=%.2f request_interval_s=%s", stop_prob, held,
                    None if interval is None else round(interval, 3))
        if log is not None:
            log.write("stop_check", control_timestep=step, stop_prob=stop_prob, observation_monotonic=observed_at,
                      monotonic=clock(),
                      held_s=held, request_interval_s=interval, triggered=triggered)
        return triggered

    async def release_and_stop():
        """Mechanical stop: open the gripper smoothly to 1 while the joints hold their last target."""
        nonlocal last_sent
        target = np.array(last_sent if last_sent is not None else initial_state, dtype=np.float64, copy=True)
        logger.warning("Stop head triggered at step %d (stop_prob=%.3f): opening the gripper and ending the run",
                       step, stop_state["stop_prob"])
        if log is not None:
            log.write("stop_triggered", control_timestep=step, stop_prob=stop_state["stop_prob"],
                      monotonic=clock(), held_target=target.tolist())
        for _ in range(int(np.ceil(1 / stop_gripper_step)) + 1):
            target[gripper_indices] = np.minimum(1.0, target[gripper_indices] + stop_gripper_step)
            action = rate_limit_fn(target.copy(), last_sent, max_delta)
            last_sent = np.asarray(environment.apply_action(action, pace=False), dtype=np.float64)
            if log is not None:
                log.write("stop_release", monotonic=clock(), applied_action=last_sent.tolist())
            await sleep(period)
            if np.all(target[gripper_indices] >= 1.0):
                break
        stop_state["stopped"] = True

    def operator_stopped():
        if operator_stop is None or not operator_stop():
            return False
        logger.warning("Operator stop at step %d: holding the current pose", step)
        if log is not None:
            log.write("operator_stop", control_timestep=step, monotonic=clock())
        return True

    async def request_or_stop(observation):
        """A request the loop waits for; None if the operator stops the run first."""
        task = asyncio.create_task(request(observation))
        try:
            while operator_stop is not None and not task.done():
                if operator_stop():
                    return None
                await asyncio.wait({task}, timeout=0.05)
            return await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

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
        observation, observed_at = observe()
        initial_state = np.asarray(observation[state_key], dtype=np.float64).copy()
        response = await request_or_stop(observation)
        if operator_stopped() or response is None:
            return {"steps": step, "stopped": False, "stop_prob": None, "operator_stopped": True}
        actions, model = unpack(response)
        if check_stop(response, observed_at):
            await release_and_stop()
            return {"steps": step, "stopped": True, "stop_prob": stop_state["stop_prob"]}
        delay = max(1, int(np.ceil((clock() - started) / period)) + 2)
        log_chunk(actions)
        index = 0
        deadline = clock()
        by_operator = False
        while step < max_steps:
            if operator_stopped():
                by_operator = True
                break
            if pending is not None and pending.done():
                response = pending.result()
                pending = None
                incoming, incoming_model = unpack(response)
                if check_stop(response, request_observed_at):
                    await release_and_stop()
                    break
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
                              target_step_delta_rad=seam_delta, revised_next_target_delta_rad=revision_delta,
                              observation_ms=observation_ms,
                              inference_ms=dict(getattr(policy, "last_infer_timing_ms", None) or {}))
                # This executor advances one action per successful apply_action,
                # including when a tick overruns. The prefix is indexed by those
                # actions, not wall-clock slots. Time-based slicing skips targets.
                actions, model, index = incoming[consumed:], incoming_model[consumed:], 0
                log_chunk(actions)
            remaining = len(actions) - index
            if remaining == 0:
                if rtc:
                    raise RuntimeError("RTC queue exhausted; stopping")
                observation, observed_at = observe()
                last_sent = np.asarray(environment.apply_action(observation[state_key], pace=False))
                response = await request_or_stop(observation)
                if response is None:
                    continue  # the check at the top of the loop ends the run
                actions, model = unpack(response)
                if check_stop(response, observed_at):
                    await release_and_stop()
                    break
                log_chunk(actions)
                index = 0
                deadline = clock()
                remaining = len(actions)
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
            # Observe only after this step's action is out: cameras and GelSight take 15 to 20 ms, and
            # doing that first made the action late, so the arm ran out of ServoJ time and paused.
            remaining = len(actions) - index
            early = rtc_request_every is not None and index >= rtc_request_every
            if (rtc and pending is None and 0 < remaining and step < max_steps
                    and (remaining <= max(15, delay + 5) or early)):
                if remaining <= delay:
                    raise RuntimeError("RTC prefix cannot cover observed latency")
                request_started = clock()
                observation, request_observed_at = observe(after_action=True)
                observation_ms = (clock() - request_started) * 1000
                logger.info("RTC observation acquisition %.1f ms", observation_ms)
                request_step = step
                pending = asyncio.create_task(request(observation, model[index:].copy()))
            deadline = max(deadline + period, clock())
            await sleep(max(0, deadline - clock()))
        result = {"steps": step, "stopped": stop_state["stopped"], "stop_prob": stop_state["stop_prob"]}
        return {**result, "operator_stopped": True} if by_operator else result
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
