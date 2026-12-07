"""Full-task observations and direct actions for SE3, T+SO3, T+Q, and raw DQ.

Quaternion actions: scaled output + IDENTITY, normalize, then compose locally.
The factory also implements the extension contract in representations.py.
"""
import numpy as np
from pose_maps import DIMS, NAMES, decode_pose, encode_pose
from lie_actions import left_jacobian_so3


def inverse_pose(t):
    result = np.eye(4)
    result[:3, :3] = t[:3, :3].T
    result[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return result


def body_pose(env, body_id):
    result = np.eye(4)
    result[:3, :3] = env.sim.data.body_xmat[body_id].reshape(3, 3)
    result[:3, 3] = env.sim.data.body_xpos[body_id]
    return result


def task_poses(env):
    """World poses of TCP site, active object, and destination fixture/reference.

    Fixture/reference means the bin floor, peg base, support cube, or a virtual
    lift reference. It is not a unique desired object pose or a success test.
    """
    robot = env.robots[0]
    site = robot.eef_site_id['right']
    eef = np.eye(4)
    eef[:3, :3] = env.sim.data.site_xmat[site].reshape(3, 3)
    eef[:3, 3] = env.sim.data.site_xpos[site]
    name = type(env).__name__
    if name in ("Lift", "LiftAlargado"):
        obj = body_pose(env, env.cube_body_id)

        fixture = np.eye(4)
        fixture[:3, 3] = env.table_offset
        fixture[2, 3] += (
            -float(env.cube.bottom_offset[2]) + 0.05
        )
    elif name == 'PickPlaceCan':
        obj = body_pose(env, env.obj_body_id[env.objects[env.object_id].name])
        fixture = body_pose(env, env.sim.model.body_name2id('bin2'))
        fixture[:3, 3] = env.target_bin_placements[env.object_id]
    elif name == 'NutAssemblySquare':
        obj = body_pose(env, env.obj_body_id[env.nuts[env.nut_id].name])
        fixture = body_pose(env, env.peg1_body_id)
    elif name == 'Stack':
        obj = body_pose(env, env.cubeA_body_id)
        fixture = body_pose(env, env.cubeB_body_id)
    else:
        raise ValueError(f'No task pose extractor defined for {name}')
    base = np.eye(4)
    base[:3, :3], base[:3, 3] = robot.base_ori, robot.base_pos
    return base, eef, obj, fixture


class ProjectRepresentation:
    def __init__(self, observation_name, action_name, translation_step,
                 rotation_step_rad, decoder=None, pose_mode='relative',
                 action_translation_scale=None, action_rotation_scale=None):
        if observation_name not in NAMES or action_name not in NAMES:
            raise ValueError(f'Available representations: {NAMES}')
        if pose_mode not in ('relative', 'absolute'):
            raise ValueError('pose_mode must be relative or absolute')
        if decoder is not None and action_name not in ('se3', 'tso3'):
            raise ValueError('Decoder swaps are defined here only for the two matrix action maps')
        self.observation_name, self.action_name = observation_name, action_name
        self.pose_mode, self.decoder = pose_mode, decoder or action_name
        self.arm_action_dim = DIMS[action_name]
        # These are explicit coefficient scales. Quaternion defaults match the
        # desired Cartesian scales only to first order around the identity.
        self.ts = action_translation_scale if action_translation_scale is not None else (
            translation_step / 2. if action_name == 'dq' else translation_step)
        self.rs = action_rotation_scale if action_rotation_scale is not None else (
            rotation_step_rad if action_name in ('se3', 'tso3') else rotation_step_rad / 2.)
        if min(self.ts, self.rs) <= 0:
            raise ValueError('Coefficient scales must be positive')

    def encode_observation(self, raw_obs, task_env):
        base, eef, obj, fixture = task_poses(task_env)
        if self.pose_mode == 'relative':
            inv = inverse_pose(eef)
            poses = [inv @ obj, inv @ fixture]
        else:
            inv = inverse_pose(base)
            poses = [inv @ eef, inv @ obj, inv @ fixture]
        # Common robot features contain NO duplicate Cartesian poses. Do not feed
        # all eleven simulated finger joints: the real 3F need not measure them.
        # The wrapper appends the known one-dimensional gripper command instead.
        common = [np.asarray(raw_obs[k]).reshape(-1) for k in
                  ('robot0_joint_pos_cos', 'robot0_joint_pos_sin', 'robot0_joint_vel')]
        return np.concatenate([encode_pose(p, self.observation_name) for p in poses] + common)

    def decode_arm(self, arm_action, raw_obs, task_env):
        a = np.asarray(arm_action, dtype=np.float64)
        if a.shape != (self.arm_action_dim,):
            raise ValueError('Wrong arm action dimension')
        if self.action_name in ('se3', 'tso3'):
            xi = a * np.r_[[self.rs]*3, [self.ts]*3]
            delta = decode_pose(xi, self.decoder)
            phi, rho = xi[:3], xi[3:]
            return delta, {'coupling_m': float(np.linalg.norm((left_jacobian_so3(phi)-np.eye(3))@rho))}
        if self.action_name == 'tq':
            identity = np.array([0., 0., 0., 1., 0., 0., 0.])
            code = identity + a * np.r_[[self.ts]*3, [self.rs]*4]
        else:
            identity = np.array([1., 0., 0., 0., 0., 0., 0., 0.])
            code = identity + a * np.r_[[self.rs]*4, [self.ts]*4]
        return decode_pose(code, self.action_name), {}


def build_representation(**kwargs):
    return ProjectRepresentation(**kwargs)
