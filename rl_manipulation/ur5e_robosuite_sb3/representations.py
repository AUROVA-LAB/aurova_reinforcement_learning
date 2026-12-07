"""Contract for plugging in the EXACT pose representations from your experiments.

A custom module exports build_representation(...), returning an object with:
  arm_action_dim: int                         (e.g. 6 for se3, 8 for raw DQ)
  encode_observation(raw_obs, task_env) -> 1D array
  decode_arm(arm_action, raw_obs, task_env) -> (4x4 local_delta, metrics_dict)

local_delta ALWAYS means T_world_eef_des = T_world_eef_measured @ local_delta.
It is the result AFTER your map, scaling, and any manifold projection.
The last policy action is reserved for the shared one-dimensional gripper.
"""
import importlib
import numpy as np
from scipy.spatial.transform import Rotation

from lie_actions import decode_local


class StockRepresentation:
    """Working baseline: stock observations, local SE3 or T+SO3 arm actions.

    This baseline does not claim to implement your observation representations.
    """
    arm_action_dim = 6

    def __init__(self, config):
        self.config = config

    def encode_observation(self, raw_obs, task_env):
        return np.concatenate([np.asarray(raw_obs[k]).reshape(-1)
                               for k in ('robot0_proprio-state', 'object-state')])

    def decode_arm(self, arm_action, raw_obs, task_env):
        action = np.concatenate([arm_action, [0.]])
        dp, phi, coupling = decode_local(action, np.eye(3), self.config.translation_step,
                                        np.deg2rad(self.config.rotation_step_deg), self.config.decoder or 'tso3')
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(phi).as_matrix()
        delta[:3, 3] = dp
        return delta, {'coupling_m': coupling}


def load_representation(config):
    if config.representation_module is None:
        if config.observation_name != 'stock' or config.action_name != 'builtin':
            raise ValueError('Your named representations require --representation-module')
        return StockRepresentation(config)
    module = importlib.import_module(config.representation_module)
    representation = module.build_representation(
        observation_name=config.observation_name, action_name=config.action_name,
        translation_step=config.translation_step,
        rotation_step_rad=np.deg2rad(config.rotation_step_deg), decoder=config.decoder,
        pose_mode=config.pose_mode, action_translation_scale=config.action_translation_scale,
        action_rotation_scale=config.action_rotation_scale)
    if not isinstance(representation.arm_action_dim, int) or representation.arm_action_dim < 1:
        raise ValueError('Representation arm_action_dim must be a positive Python integer')
    return representation


def validate_delta(delta):
    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != (4, 4) or not np.isfinite(delta).all():
        raise ValueError('decode_arm must return a finite 4x4 local pose increment')
    r = delta[:3, :3]
    if not (np.allclose(delta[3], [0, 0, 0, 1], atol=1e-6)
            and np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        raise ValueError('Decoded pose increment is not in SE(3); check projection/normalization')
    return delta
