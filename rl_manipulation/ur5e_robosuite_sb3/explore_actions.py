"""Check physical action distributions BEFORE comparing training runs."""
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pose_maps import NAMES
from project_representations import ProjectRepresentation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--representation', choices=['all', *NAMES], default='all')
    parser.add_argument('--samples', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=14)
    parser.add_argument('--translation-step', type=float, default=.01)
    parser.add_argument('--rotation-step-deg', type=float, default=3.)
    parser.add_argument('--action-translation-scale', type=float)
    parser.add_argument('--action-rotation-scale', type=float)
    args = parser.parse_args()
    if args.samples < 1:
        raise ValueError('samples must be positive')
    rows = []
    for name in NAMES if args.representation == 'all' else [args.representation]:
        rep = ProjectRepresentation(name, name, args.translation_step,
                                    np.deg2rad(args.rotation_step_deg),
                                    action_translation_scale=args.action_translation_scale,
                                    action_rotation_scale=args.action_rotation_scale)
        rng = np.random.default_rng(args.seed)
        actions = rng.uniform(-1, 1, (args.samples, rep.arm_action_dim))
        trans, angles = [], []
        for action in actions:
            delta, _ = rep.decode_arm(action, None, None)
            trans.append(1000.*np.linalg.norm(delta[:3, 3]))
            angles.append(np.rad2deg(np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec())))
        row = dict(representation=name, arm_dim=rep.arm_action_dim,
                   translation_coefficient_scale=rep.ts, rotation_coefficient_scale=rep.rs)
        for key, values in [('translation_mm', trans), ('rotation_deg', angles)]:
            row[key] = dict(mean=float(np.mean(values)), std=float(np.std(values)),
                            p05=float(np.percentile(values, 5)), p95=float(np.percentile(values, 95)),
                            maximum=float(np.max(values)))
        rows.append(row)
    print(json.dumps(dict(distribution='independent uniform [-1,1] coefficients',
                          samples=args.samples, seed=args.seed, results=rows), indent=2))


if __name__ == '__main__':
    main()
