"""NumPy equivalents of the supplied matrix maps and wxyz T+Q / raw DQ.

No DQ logarithm is used. DQ always means eight quaternion coefficients.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from lie_actions import left_jacobian_so3

NAMES = ('se3', 'tso3', 'tq', 'dq')
DIMS = {'se3': 6, 'tso3': 6, 'tq': 7, 'dq': 8}


def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def q_conj(q):
    return np.asarray(q) * np.array([1., -1., -1., -1.])


def dq_normalize(dq):
    """Normalize real norm and enforce the Study condition qr.dot(qd)=0."""
    real, dual = np.asarray(dq, dtype=np.float64)[:4], np.asarray(dq, dtype=np.float64)[4:]
    norm = np.linalg.norm(real)
    if norm < 1e-12:
        raise ValueError('Null real quaternion')
    real, dual = real / norm, dual / norm
    dual = dual - real * (real @ dual)
    if real[0] < 0:
        real, dual = -real, -dual
    return np.concatenate([real, dual])


def dq_from_tr(t, q_wxyz):
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q)
    return dq_normalize(np.concatenate([q, .5 * q_mul(np.r_[0., t], q)]))


def pose_from_tq(t, q_wxyz):
    q = np.asarray(q_wxyz, dtype=np.float64)
    if np.linalg.norm(q) < 1e-12:
        raise ValueError('Null quaternion')
    q = q / np.linalg.norm(q)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = t
    return result


def pose_from_dq(dq):
    dq = dq_normalize(dq)
    t = 2. * q_mul(dq[4:], q_conj(dq[:4]))[1:]
    return pose_from_tq(t, dq[:4])


def encode_pose(pose, name):
    pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    rotation, t = pose[:3, :3], pose[:3, 3]
    if name in ('se3', 'tso3'):
        phi = Rotation.from_matrix(rotation).as_rotvec()
        rho = np.linalg.solve(left_jacobian_so3(phi), t) if name == 'se3' else t
        return np.r_[phi, rho]
    xyzw = Rotation.from_matrix(rotation).as_quat(canonical=True)
    q = xyzw[[3, 0, 1, 2]]
    if name == 'tq':
        return np.r_[t, q]
    if name == 'dq':
        return dq_from_tr(t, q)
    raise ValueError(name)


def decode_pose(code, name):
    code = np.asarray(code, dtype=np.float64)
    if code.shape != (DIMS[name],):
        raise ValueError('Invalid pose vector dimension')
    if name in ('se3', 'tso3'):
        phi, rho = code[:3], code[3:]
        result = np.eye(4)
        result[:3, :3] = Rotation.from_rotvec(phi).as_matrix()
        result[:3, 3] = left_jacobian_so3(phi) @ rho if name == 'se3' else rho
        return result
    if name == 'tq':
        return pose_from_tq(code[:3], code[3:])
    return pose_from_dq(code)
