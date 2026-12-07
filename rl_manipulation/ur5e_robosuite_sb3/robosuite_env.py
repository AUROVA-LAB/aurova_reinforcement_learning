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
from robosuite.environments.manipulation.lift import Lift

from representations import load_representation, validate_delta


TASKS = ('Lift', 'PickPlaceCan', 'NutAssemblySquare', 'Stack')




class LiftAlargado(Lift):
    # Semidimensiones: objeto de 12 × 5 × 5 cm.
    HALF_SIZE = np.array([0.060, 0.025, 0.025])
    LIFT_HEIGHT = 0.05

    def _load_model(self):
        super()._load_model()

        # Actualiza las dimensiones usadas para colocar el objeto.
        self.cube.size = self.HALF_SIZE.copy()

        # Localiza el objeto en el XML de la escena.
        body = self.model.worldbody.find(
            f".//body[@name='{self.cube.root_body}']"
        )
        if body is None:
            raise RuntimeError("No se encontró el cuerpo del objeto")

        size_xml = " ".join(map(str, self.HALF_SIZE))

        # Actualiza geometrías visuales y de colisión,
        # tanto en el objeto como en la escena ensamblada.
        for root in (self.cube.get_obj(), body):
            for geom in root.iter("geom"):
                geom.set("size", size_xml)

    def _check_success(self):
        object_z = float(
            self.sim.data.body_xpos[self.cube_body_id][2]
        )
        resting_z = (
            float(self.table_offset[2])
            - float(self.cube.bottom_offset[2])
        )
        return object_z > resting_z + self.LIFT_HEIGHT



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
        self.osc_scales = np.array([.02]*3 + [.5]*3)
        arm.update(type='OSC_POSE', input_type='delta', input_ref_frame='world',
                   impedance_mode='fixed', input_min=-1, input_max=1,
                   output_min=(-self.osc_scales).tolist(), output_max=self.osc_scales.tolist())
        controller['body_parts'] = {'right': arm}

        task_name = (
            "LiftAlargado"
            if self.config.task == "Lift"
            else self.config.task
        )

        self.raw = suite.make(
            env_name=task_name,
            robots='UR5e',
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


    
    def _lift_potential(self):
        env = self.raw
        robot = env.robots[0]
        gripper = robot.gripper["right"]

        cube_pos = env.sim.data.body_xpos[env.cube_body_id]
        tcp_pos = env.sim.data.site_xpos[robot.eef_site_id["right"]]
        distance = float(np.linalg.norm(tcp_pos - cube_pos))

        # Initial values: tune using TCP-to-cube distances in a demonstrated grasp.
        near_distance = 0.04  # m: reaching term saturates within 4 cm.
        far_distance = 0.08   # m: lift shaping switches off beyond 8 cm.
        lift_target = 0.10    # m: avoids a lift plateau at only 2 cm.

        reach = 1.0 - np.tanh(10.0 * max(distance - near_distance, 0.0))

        # Smooth gate: 1 within near_distance, 0 beyond far_distance.
        u = float(np.clip(
            (far_distance - distance) / (far_distance - near_distance),
            0.0, 1.0,
        ))
        near = u * u * (3.0 - 2.0 * u)

        # Contact-based grasp candidate; retained for existing callers/logging.
        grasp = bool(env._check_grasp(
            gripper=gripper,
            object_geoms=env.cube.contact_geoms,
        ))

        # Nominal resting height, as in the original function.
        resting_z = float(env.table_offset[2]) - float(env.cube.bottom_offset[2])
        height = max(float(cube_pos[2]) - resting_z, 0.0)
        lift = float(np.clip(height / lift_target, 0.0, 1.0))

        # Contact alone earns no bonus. Raising only the TCP gives no lift term.
        # Do not gate initial lift progress on a binary grasp detector.
        potential = 0.2 * reach + 2.0 * near * lift * grasp
        return float(potential), grasp, height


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


        if isinstance(self.raw, Lift):
            self._previous_lift_potential = self._lift_potential()[0]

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

        if isinstance(self.raw, Lift):
            potential, grasp, height = self._lift_potential()
            potential *= 100.0

            gamma = 0.99
            next_potential = 0.0 if terminated else potential

            progress_reward = (
                gamma * next_potential
                - self._previous_lift_potential
            )

            reward = (
                next_potential
                - 0.01
                + 5.0 * float(success)
            )

            self._previous_lift_potential = potential


        # if self.config.task == "Lift":
        #     self._previous_lift_potential = self._lift_potential()[0]
        
        # Conserva la información de la tarea y añade las métricas.
        info = dict(info)
        info.update(metrics)

        info.update(
            is_success=bool(success),
            coupling_m=float(metrics.get("coupling_m", np.nan)),
            commanded_translation_m=float(np.linalg.norm(dp)),
            commanded_rotation_rad=float(np.linalg.norm(dphi)),
        )

        if self.render_mode == "human":
            self.render()

        return (
            self._flatten(obs),
            float(reward),
            terminated,
            truncated,
            info,
        )
        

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
