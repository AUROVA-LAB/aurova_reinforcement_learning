"""Local Cartesian action decoding, independent of robosuite and real drivers."""
import numpy as np


def hat(v):
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def left_jacobian_so3(phi):
    """V(phi) in Exp_SE3([rho, phi]); stable at zero."""
    phi = np.asarray(phi, dtype=np.float64)
    theta2 = float(phi @ phi)
    k = hat(phi)
    if theta2 < 1e-8:
        a = .5 - theta2 / 24. + theta2**2 / 720.
        b = 1. / 6. - theta2 / 120. + theta2**2 / 5040.
    else:
        theta = np.sqrt(theta2)
        a = (1. - np.cos(theta)) / theta2
        b = (theta - np.sin(theta)) / (theta2 * theta)
    return np.eye(3) + a * k + b * k @ k


def decode_local(action, rotation_world_eef, translation_step, rotation_step, decoder):
    """Return world dp, world rotation vector, and ||(V-I)rho|| in metres.

    The scales are PER COMPONENT, not bounds on the vector norms.
    The seventh component is the separate gripper command.
    """
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError('Expected seven finite action components')
    if np.max(np.abs(action)) > 1.000001:
        raise ValueError('Action outside [-1, 1]')
    if decoder not in ('se3', 'tso3'):
        raise ValueError(f'Unknown decoder: {decoder}')
    # Same convention as Daniel's exp_se3/log_se3: [phi, rho].
    phi = rotation_step * action[:3]
    rho = translation_step * action[3:6]
    coupled = left_jacobian_so3(phi) @ rho
    dp = coupled if decoder == 'se3' else rho
    r = np.asarray(rotation_world_eef, dtype=np.float64).reshape(3, 3)
    return r @ dp, r @ phi, float(np.linalg.norm(coupled - rho))
