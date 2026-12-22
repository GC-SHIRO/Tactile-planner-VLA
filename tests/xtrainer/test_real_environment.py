import numpy as np
import pytest

from deploy.xtrainer.real import XTrainerRealEnvironment as PublicXTrainerRealEnvironment
from deploy.xtrainer.real.environment import (
    IMAGE_KEYS,
    STATE_KEY,
    TACTILE_KEY,
    TASK_KEY,
    XTrainerRealEnvironment,
    XTrainerSafetyConfig,
)
from deploy.xtrainer.real.hardware.realsense_camera import (
    XTrainerRealSenseCamera,
    XTrainerRealSenseCameraConfig,
)


class MockArm:
    def __init__(self, joints):
        self.joints = np.asarray(joints, dtype=np.float32)
        self.commands = []
        self.connected = False
        self.closed = False
        self.enabled = False
        self.disabled = False

    def connect(self):
        self.connected = True

    def close(self):
        self.closed = True

    def enable(self):
        self.enabled = True

    def disable(self):
        self.disabled = True
        self.enabled = False

    def read_joints(self):
        return self.joints.copy()

    def move_joints(self, joints):
        self.commands.append(np.asarray(joints, dtype=np.float32))
        self.joints = self.commands[-1]


class MockGripper:
    def __init__(self, value):
        self.value = float(value)
        self.commands = []
        self.connected = False
        self.closed = False

    def connect(self):
        self.connected = True

    def close(self):
        self.closed = True

    def read(self):
        return self.value

    def write(self, value):
        self.commands.append(float(value))
        self.value = float(value)


class MockCamera:
    def __init__(self, name, key):
        self.config = XTrainerRealSenseCameraConfig(name=name, serial=f"{name}-serial", observation_key=key)
        self.connected = False
        self.closed = False

    def connect(self):
        self.connected = True

    def close(self):
        self.closed = True

    def read_rgb(self):
        return np.zeros((4, 5, 3), dtype=np.uint8)


class BadShapeCamera(MockCamera):
    def read_rgb(self):
        return np.zeros((4, 5), dtype=np.uint8)


class MockSdkCamera:
    def __init__(self, _config):
        self.latest_max_age_ms = None

    def connect(self):
        pass

    def read_latest(self, *, max_age_ms):
        self.latest_max_age_ms = max_age_ms
        return np.zeros((4, 5, 3), dtype=np.uint8)


def test_realsense_wrapper_reads_latest_buffered_frame():
    config = XTrainerRealSenseCameraConfig(
        name="top",
        serial="top-serial",
        observation_key="observation.images.top",
        warmup_frames=0,
    )
    camera = XTrainerRealSenseCamera(
        config,
        camera_factory=MockSdkCamera,
        camera_config_factory=lambda **kwargs: kwargs,
    )
    camera.connect()

    image = camera.read_rgb()

    assert image.shape == (4, 5, 3)
    assert camera._camera.latest_max_age_ms == 100


def make_env(**kwargs):
    cameras = {
        "top": MockCamera("top", "observation.images.top"),
        "left_wrist": MockCamera("left_wrist", "observation.images.left_wrist"),
    }
    sleep_fn = kwargs.pop("sleep_fn", lambda _seconds: None)
    return XTrainerRealEnvironment(
        left_arm=MockArm(np.arange(6, dtype=np.float32)),
        left_gripper=MockGripper(0.25),
        cameras=cameras,
        task="pick",
        sleep_fn=sleep_fn,
        **kwargs,
    )


def test_left_arm_contract():
    assert IMAGE_KEYS == ("observation.images.top", "observation.images.left_wrist")
    assert not hasattr(make_env(), "right_arm")


def test_observation_fields_dimensions_and_camera_mapping():
    env = make_env()

    obs = env.reset()

    assert obs[STATE_KEY].shape == (7,)
    assert obs[STATE_KEY].dtype == np.float32
    np.testing.assert_allclose(obs[STATE_KEY], [0, 1, 2, 3, 4, 5, 0.25])
    assert obs[TASK_KEY] == "pick"
    assert TACTILE_KEY not in obs
    for key in IMAGE_KEYS:
        assert obs[key].shape == (4, 5, 3)
        assert obs[key].dtype == np.uint8
    assert set(obs) == {STATE_KEY, TASK_KEY, *IMAGE_KEYS}


def test_observation_rejects_missing_or_bad_camera_mapping():
    env = make_env()
    env.cameras.pop("left_wrist")

    with pytest.raises(KeyError):
        env.reset()

    env = make_env()
    env.cameras["top"] = BadShapeCamera("top", "observation.images.top")
    with pytest.raises(ValueError, match="HxWx3"):
        env.reset()


def test_package_exports_public_environment_interface():
    assert PublicXTrainerRealEnvironment is XTrainerRealEnvironment
    for method_name in ("reset", "get_observation", "apply_action", "close", "hold"):
        assert callable(getattr(PublicXTrainerRealEnvironment, method_name))


def test_apply_action_splits_arm_and_gripper_by_fixed_indices():
    env = make_env(
        safety=XTrainerSafetyConfig(
            max_joint_delta_rad=100.0,
            max_gripper_delta=1.0,
            gripper_update_threshold=0.0,
        )
    )
    env.reset()
    action = np.arange(7, dtype=np.float32) / 10.0

    applied = env.apply_action(action)

    np.testing.assert_allclose(env.left_arm.commands[-1], action[:6])
    assert env.left_gripper.commands[-1] == pytest.approx(float(action[6]))
    np.testing.assert_allclose(applied, action)


def test_apply_action_rejects_bad_shape_and_non_finite():
    env = make_env()
    env.reset()

    for shape in (6, 14):
        with pytest.raises(ValueError, match="shape"):
            env.apply_action(np.zeros(shape))
    bad = np.zeros(7)
    bad[2] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        env.apply_action(bad)


def test_apply_action_enforces_final_safety_limits():
    env = make_env(
        safety=XTrainerSafetyConfig(
            max_joint_delta_rad=0.1,
            max_gripper_delta=0.05,
            joint_position_limit_rad=(-100.0, 100.0),
        )
    )
    env.reset()
    action = np.full(7, 100.0, dtype=np.float32)

    applied = env.apply_action(action)

    np.testing.assert_allclose(applied[:6], np.arange(6) + 0.1, rtol=1e-6)
    assert applied[6] == pytest.approx(0.30)


def test_gripper_update_threshold_skips_small_changes():
    env = make_env(safety=XTrainerSafetyConfig(max_joint_delta_rad=1.0, gripper_update_threshold=0.1))
    env.reset()
    action = env._last_state.copy()
    action[6] += 0.05

    env.apply_action(action)

    assert env.left_gripper.commands == []


def test_close_is_idempotent_and_cleans_all_resources():
    env = make_env()
    env.reset()
    env.enable_arms()

    env.close()
    env.close()

    assert env.left_arm.closed
    assert env.left_arm.disabled
    assert env.left_gripper.closed
    assert all(camera.closed for camera in env.cameras.values())


def test_reset_after_close_reconnects_environment():
    env = make_env()
    env.reset()
    env.close()

    env.reset()

    assert env._closed is False
    assert env.left_arm.connected


def test_partial_connection_failure_closes_opened_resources():
    env = make_env()

    def fail_connect():
        raise RuntimeError("camera failed")

    env.cameras["left_wrist"].connect = fail_connect

    with pytest.raises(RuntimeError, match="camera failed"):
        env.reset()

    assert env.left_arm.closed
    assert env.left_gripper.closed
    assert env.cameras["top"].closed


def test_arm_enable_failure_leaves_nothing_enabled():
    env = make_env()
    env.reset()

    def fail_enable():
        raise RuntimeError("left arm enable failed")

    env.left_arm.enable = fail_enable

    with pytest.raises(RuntimeError, match="left arm enable failed"):
        env.enable_arms()

    assert env._enabled_arms == []


def test_close_failure_does_not_skip_other_resource_cleanup():
    env = make_env()
    env.reset()
    env.enable_arms()

    def fail_close():
        raise RuntimeError("camera close failed")

    env.cameras["top"].close = fail_close

    env.close()

    assert env.left_arm.disabled
    assert env.left_arm.closed
    assert env.left_gripper.closed


def test_smooth_reset_matches_lingbot_interpolation_without_control_period():
    sleeps = []
    env = make_env(sleep_fn=sleeps.append, safety=XTrainerSafetyConfig(ramp_step_rad=0.5, ramp_max_steps=20))
    env.reset()
    target = env._last_state.copy()
    target[0] += 20.0  # 40 ramp steps of 0.5 rad, capped at 20

    applied = env.smooth_reset(target)

    assert len(env.left_arm.commands) == 20
    np.testing.assert_allclose(applied, target)
    assert sleeps == []


def test_apply_action_can_defer_pacing_to_external_control_loop():
    sleeps = []
    env = make_env(sleep_fn=sleeps.append)
    env.reset()

    env.apply_action(env._last_state, pace=False)

    assert sleeps == []


@pytest.mark.parametrize("fail_left", [False, True])
def test_action_connections_overlap_and_drain_before_return(fail_left):
    from threading import Barrier, Event
    from types import SimpleNamespace

    barrier = Barrier(2, timeout=2)
    completed = [Event() for _ in range(2)]
    def operation(index):
        def send(*args):
            barrier.wait()
            completed[index].set()
            if fail_left and index == 0:
                raise OSError("left arm failure")
        return send
    env = XTrainerRealEnvironment(SimpleNamespace(move_joints=operation(0)), SimpleNamespace(write=operation(1)), {}, "test")
    env._last_state = np.zeros(7)
    try:
        if fail_left:
            with pytest.raises(OSError, match="left arm failure"):
                env.apply_action(np.zeros(7), pace=False)
        else:
            env.apply_action(np.zeros(7), pace=False)
        assert all(event.is_set() for event in completed)
    finally:
        env.close()
    assert env._action_workers is None


# ---------------------------------------------------------------- GelSight in the control loop


class FakeTactile:
    """Counts encoded frames; the window holds the step number of each push."""

    def __init__(self, window=4):
        self.window = window
        self.started = False
        self.pushes = 0
        self.frames = []
        self.connected = self.closed = False
        self.fail = False
        self.last_encode_ms = 0.0

    def connect(self):
        self.connected = True

    def close(self):
        self.closed = True

    def start_episode(self):  # like TactileWindow: the reference is the first frame
        self.started = True
        self.frames = []
        self.step()

    def step(self):
        if self.fail:
            raise RuntimeError("GelSight marker lost")
        self.pushes += 1
        self.frames.append(float(self.pushes))

    def values(self):
        frames = [self.frames[0]] * (self.window - len(self.frames)) + self.frames[-self.window:]
        return np.asarray(frames, np.float32)[:, None, None] * np.ones((1, 63, 3), np.float32)


def make_tactile_env(**kwargs):
    return make_env(tactile=FakeTactile(), **kwargs)


def test_tactile_is_connected_and_closed_with_the_environment():
    env = make_tactile_env()
    env.reset()
    assert env.tactile.connected
    env.close()
    assert env.tactile.closed


def test_no_tactile_before_the_episode_reference():
    env = make_tactile_env()
    obs = env.reset()
    env.smooth_reset(np.zeros(7))  # startup reset pose: nothing is pushed yet
    assert TACTILE_KEY not in obs and env.tactile.pushes == 0


def test_one_tactile_frame_per_control_step():
    env = make_tactile_env()
    env.reset()
    env.start_tactile_episode()
    action = env._last_state.copy()

    assert env.tactile.pushes == 1  # the reference is frame 0
    obs = env.get_observation()  # step 0: the reference is already this step's frame
    assert env.tactile.pushes == 1
    np.testing.assert_array_equal(obs[TACTILE_KEY][:, 0, 0], [1, 1, 1, 1])  # earliest frame repeated
    assert obs[TACTILE_KEY].shape == (4, 63, 3)
    env.apply_action(action, pace=False)  # same step: no second frame
    assert env.tactile.pushes == 1
    for _ in range(3):  # steps 1-3 without an observation (executing a chunk)
        env.apply_action(action, pace=False)
    assert env.tactile.pushes == 4
    obs = env.get_observation()  # step 4
    env.apply_action(action, pace=False)
    assert env.tactile.pushes == 5
    np.testing.assert_array_equal(obs[TACTILE_KEY][:, 0, 0], [2, 3, 4, 5])  # oldest first, ends at this step
    env.get_observation()  # step 5
    assert env.tactile.pushes == 6
    env.get_observation()  # still step 5 (no action in between): no second frame
    assert env.tactile.pushes == 6


def test_observation_after_an_action_uses_that_steps_frame():
    env = make_tactile_env()
    env.reset()
    env.start_tactile_episode()
    action = env._last_state.copy()
    env.get_observation()
    for step in range(1, 5):
        env.apply_action(action, pace=False)
        obs = env.get_observation_after_action()
        assert env.tactile.pushes == step  # the observation itself adds no frame
        assert obs[TACTILE_KEY][-1, 0, 0] == step  # and its window ends at the newest one


def test_new_episode_restarts_the_window():
    env = make_tactile_env()
    env.reset()
    env.start_tactile_episode()
    env.get_observation()
    env.start_tactile_episode()
    assert env.tactile.frames == [2.0]
    env.apply_action(env._last_state, pace=False)  # same step as the new reference
    assert env.tactile.pushes == 2
    env.apply_action(env._last_state, pace=False)
    assert env.tactile.pushes == 3


def test_hold_reads_no_camera_and_no_gelsight():
    env = make_tactile_env()
    env.reset()
    env.start_tactile_episode()
    env.tactile.fail = True
    env.cameras["top"].read_rgb = lambda: (_ for _ in ()).throw(RuntimeError("camera gone"))
    held = env.hold()
    np.testing.assert_allclose(held, [0, 1, 2, 3, 4, 5, 0.25])
    np.testing.assert_allclose(env.left_arm.commands[-1], np.arange(6))
    env.apply_action(env._last_state, pace=False)  # same step as the reference: no frame encoded
    with pytest.raises(RuntimeError, match="marker lost"):
        env.apply_action(env._last_state, pace=False)


def test_start_tactile_episode_needs_a_sensor():
    with pytest.raises(RuntimeError, match="No GelSight"):
        make_env().start_tactile_episode()


def test_wait_gripper_settled_before_the_reference():
    sleeps = []
    env = make_env(sleep_fn=sleeps.append)
    readings = iter([0.2, 0.6, 0.95, 0.97, 0.97])
    env.left_gripper.read = lambda: next(readings)
    assert env.wait_gripper_settled(1.0, settle_s=0.8) == pytest.approx(0.97)
    assert sleeps[-1] == 0.8 and len(sleeps) == 5  # four polls until two close readings, then the settle time

    env.left_gripper.read = lambda: 0.1  # still closed on the object
    now = [0.0]

    def clock():
        now[0] += 1.0
        return now[0]

    with pytest.raises(RuntimeError, match="release the object"):
        env.wait_gripper_settled(1.0, timeout_s=3.0, clock=clock)
