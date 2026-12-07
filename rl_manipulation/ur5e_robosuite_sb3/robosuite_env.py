"""Gymnasium adapter for robosuite 1.5.2, UR5e and Robotiq 3F.

Observation and action representations can vary independently. The optional
decoder override changes only the matrix action decoder, preserving observations.
"""
from dataclasses import asdict, dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.spatial.transform import Rotation
import robosuite as suite
from robosuite.controllers import load_composite_controller_config

from representations import load_representation, validate_delta


TASKS = ('Lift', 'PickPlaceCan', 'NutAssemblySquare', 'Stack')


@dataclass
class EnvConfig:
    task: str = 'Lift'
    decoder: str | None = None
    control_freq: int = 20
    horizon: int = 500
    translation_step: float = .01
    rotation_step_deg: float = 3.
    representation_module: str | None = 'project_representations'
    observation_name: str = 'se3'
    action_name: str = 'se3'
    pose_mode: str = 'relative'
    action_translation_scale: float | None = None
    action_rotation_scale: float | None = None

    def __post_init__(self):
        if self.task not in TASKS or self.decoder not in (None, 'se3', 'tso3'):
            raise ValueError('Unsupported task or decoder')
        if min(self.control_freq, self.horizon, self.translation_step, self.rotation_step_deg) <= 0:
            raise ValueError('Frequency, horizon, and action scales must be positive')


class UR5eTask(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 20}

    def __init__(self, config=None, render_mode=None, seed=0):
        super().__init__()
        self.config = config or EnvConfig()
        self.representation = load_representation(self.config)
        self.render_mode = render_mode
        if render_mode not in (None, 'human'):
            raise ValueError('Supported render modes: None, human')
        self.metadata = dict(self.metadata, render_fps=self.config.control_freq)
        if suite.__version__ != '1.5.2':
            raise RuntimeError(f'Tested for robosuite 1.5.2; found {suite.__version__}')
        controller = load_composite_controller_config(controller='BASIC')
        arm = controller['body_parts']['right']
        # Controller transport bounds are separate from policy coefficient scales.
        # Never clip a representation-dependent physical motion silently.
        self.osc_scales = np.array([.05]*3 + [.5]*3)
        arm.update(type='OSC_POSE', input_type='delta', input_ref_frame='world',
                   impedance_mode='fixed', input_min=-1, input_max=1,
                   output_min=(-self.osc_scales).tolist(), output_max=self.osc_scales.tolist())
        controller['body_parts'] = {'right': arm}
        self.raw = suite.make(
            env_name=self.config.task, robots='UR5e',
            gripper_types='RobotiqThreeFingerGripper', controller_configs=controller,
            has_renderer=render_mode == 'human', has_offscreen_renderer=False,
            use_camera_obs=False, use_object_obs=True, reward_shaping=True,
            control_freq=self.config.control_freq, horizon=self.config.horizon,
            ignore_done=True, hard_reset=False, seed=seed,
        )
        initial = self.raw.reset()
        self.latest_obs = initial
        encoded = np.asarray(self.representation.encode_observation(initial, self.raw))
        self.schema = [{'key': 'encoded-observation', 'shape': list(encoded.shape),
                        'representation': self.config.observation_name}]
        self.schema.append({'key': 'gripper-command', 'shape': [1]})
        flat = self._flatten(initial)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=flat.shape, dtype=np.float32)
        self.action_space = spaces.Box(-1., 1., shape=(self.representation.arm_action_dim + 1,), dtype=np.float32)
        low, high = self.raw.action_spec
        if low.shape != (7,) or not np.allclose(low, -1) or not np.allclose(high, 1):
            self.raw.close()
            raise RuntimeError('Expected one 6D arm and a one-dimensional gripper')
        self.steps = 0
        self.needs_reset = True

    def _flatten(self, obs):
        # Include the gripper's internal command accumulator: its dynamics have memory.
        command = self.raw.robots[0].gripper['right'].current_action
        encoded = np.asarray(self.representation.encode_observation(obs, self.raw), dtype=np.float32)
        if encoded.ndim != 1 or not np.isfinite(encoded).all():
            raise ValueError('encode_observation must return a finite one-dimensional vector')
        result = np.concatenate([encoded, np.asarray(command).reshape(-1)]).astype(np.float32)
        if hasattr(self, 'observation_space') and result.shape != self.observation_space.shape:
            raise ValueError('Observation dimension changed within one task')
        return result

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError('No custom reset options implemented')
        if seed is not None:
            # Keep the same Generator instance: placement samplers hold references to it.
            self.raw.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
            self.action_space.seed(seed)
        obs = self.raw.reset()
        self.latest_obs = obs
        self.raw.robots[0].part_controllers['right'].set_goal_update_mode('achieved')
        self.steps = 0
        self.needs_reset = False
        return self._flatten(obs), {'is_success': False}

    def step(self, action):
        if self.needs_reset:
            raise RuntimeError('Call reset() before stepping or after an episode ends')
        robot = self.raw.robots[0]
        site_id = robot.eef_site_id['right']
        rotation = self.raw.sim.data.site_xmat[site_id].reshape(3, 3).copy()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Invalid policy action shape or non-finite value')
        if np.max(np.abs(action)) > 1.000001:
            raise ValueError('Policy action outside [-1, 1]')
        delta, metrics = self.representation.decode_arm(action[:-1], self.latest_obs, self.raw)
        delta = validate_delta(delta)
        dp = rotation @ delta[:3, 3]
        dphi = rotation @ Rotation.from_matrix(delta[:3, :3]).as_rotvec()
        osc_action = np.concatenate([dp, dphi]) / self.osc_scales
        if np.max(np.abs(osc_action)) > 1.000001:
            raise RuntimeError('Converted action would saturate OSC')
        # Composite action assembly is explicit; do not assume hidden controller slices.
        full = robot.create_action_vector({'right': np.clip(osc_action, -1, 1),
                                          'right_gripper': action[-1:]})
        obs, reward, _, info = self.raw.step(full)
        self.latest_obs = obs
        self.steps += 1
        success = bool(self.raw._check_success())
        terminated = success
        truncated = self.steps >= self.config.horizon and not terminated
        self.needs_reset = terminated or truncated
        # Custom representations may have no SE3 coupling metric. Use NaN, not a false zero.
        info = dict(info, **metrics)
        info.update(is_success=success, coupling_m=float(metrics.get('coupling_m', np.nan)),
                    commanded_translation_m=float(np.linalg.norm(dp)),
                    commanded_rotation_rad=float(np.linalg.norm(dphi)))
        if self.render_mode == 'human':
            self.render()
        return self._flatten(obs), float(reward), terminated, truncated, info

    def describe(self):
        return dict(environment=asdict(self.config), observation_schema=self.schema,
                    arm_action_dim=self.representation.arm_action_dim,
                    action_dim=self.representation.arm_action_dim + 1,
                    action_frame='current TCP site', quaternion_convention='project wxyz; robosuite xyzw',
                    observation_kind=self.config.observation_name + ' plus shared gripper command')

    def render(self):
        if self.render_mode == 'human':
            self.raw.render()

    def close(self):
        if hasattr(self, 'raw'):
            self.raw.close()
