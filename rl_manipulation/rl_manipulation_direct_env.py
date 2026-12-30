from __future__ import annotations

import os
import torch
from collections.abc import Sequence
import copy

from .rl_manipulation_direct_env_cfg import RLManipulationDirectCfg, update_cfg

from .py_dq.src.dq import *
from .py_dq.src.distances import *
from .py_dq.src.dq_lie import *
from .py_dq.src.interpolators import *

from .py_dq.src.quat_trans_lie import *
from .py_dq.src.matrix_lie import *
from .py_dq.src.euler import *

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms, combine_frame_transforms
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab.markers import VisualizationMarkers

from pathlib import Path
from contextlib import redirect_stdout
from pathlib import Path

import pickle


# Class for the Bimanual Direct Environment
class RLManipulationDirect(DirectRLEnv):
    cfg: RLManipulationDirectCfg

    # --- init function ---
    def __init__(self, cfg: RLManipulationDirectCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        # --- Debug variables ---
        # Debug poses for the object and end effector of the robot. These poses ... 
        # ... are used to draw the markers in the simulation
        self.debug_robot_ee_pose_w = torch.tensor([0,0,0, 1,0,0,0]).to(self.device).repeat(self.num_envs, 1)
        self.debug_target_pose_w = torch.tensor([0,0,0, 1,0,0,0]).to(self.device).repeat(self.num_envs, 1)

        # Poses for the target and robot
        self.target_pose_r =  torch.tensor([0.0 ,0.0 ,0.0, 1.0 ,0.0 ,0.0 ,0.0]).to(self.device).repeat(self.num_envs, 1).float()
        self.target_pose_r_group =  torch.zeros((self.num_envs, cfg.size_group)).to(self.device).float()
        self.target_pose_r_lie = torch.zeros((self.num_envs, cfg.size)).to(self.device).float()
        
        self.robot_rot_ee_pose_r_lie_rel = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()
        self.robot_rot_ee_pose_r_lie_rel2 = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()
        self.robot_rot_ee_pose_r_lie = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()

        # Pose of the base of the robot in the world frame
        self.robot_root_pose_w = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.root_state_w[:, 0:7]


        # Indexes for: robot joints, all joints
        self._robot_joints_idx = self.scene.articulations[self.cfg.keys[self.cfg.robot]].find_joints(self.cfg.joints[self.cfg.robot])[0]
        self._all_joints_idx = self.scene.articulations[self.cfg.keys[self.cfg.robot]].find_joints(self.cfg.all_joints[self.cfg.robot])[0]

        # IK Controller
        controller_cfg = DifferentialIKControllerCfg(command_type = "pose", use_relative_mode = False, ik_method = "dls")
        # DifferentialIKControllerCfg: Configuration for differential inverse kinematics controller.
        #    command_type: Type of task-space command to control the articulation's body.
        #    use_relative_mode: Whether to use relative mode for the controller. --> Use increments for the positions.
        #    ik_method: Method for computing inverse of Jacobian.

        self.controller = DifferentialIKController(controller_cfg, num_envs = self.num_envs, device = self.device)
        # DifferentialIKController: Differential inverse kinematics (IK) controller.
        #    num_envs: Number of environments handled by the controller.
        #    device: Device into which the controller is stored.

        # Indexes for the both robots' end effector for Jacobian computation
        self.ee_jacobi_idx = self.scene.articulations[self.cfg.keys[self.cfg.robot]].find_bodies(self.cfg.ee_link[self.cfg.robot])[0][0] - 1
       
        # List for the default joint poses of both robots --> As a list due to the different joints of the arms (6 and 7) 
        self.default_joint_pos = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.default_joint_pos

        # List of joint actions
        self.actions = copy.deepcopy(self.default_joint_pos)

        # Poses obtained at reset
        self.reset_robot_poses_r = torch.zeros((self.num_envs, 7)).to(self.device) 

        # Update configuration class
        self.cfg = update_cfg(cfg = cfg, num_envs = self.num_envs, device = self.device)

        # Obtain the ranges in which sample reset poses
        self.ee_pose_ranges = torch.tensor([[ [(i + cfg.apply_range[idx]*inc[0]), (i + cfg.apply_range[idx]*inc[1])] for i, inc in zip(poses, cfg.ee_pose_incs)] for idx, poses in enumerate(cfg.ee_init_pose)]).to(self.device)
        self.target_pose_ranges = torch.tensor([[ [(i + cfg.apply_range_tgt*inc[0]), (i + cfg.apply_range_tgt*inc[1])] for i, inc in zip(poses, cfg.target_poses_incs)] for poses in cfg.target_pose]).to(self.device)

        # Previous distance
        self.prev_dist = torch.tensor(torch.inf).repeat(self.num_envs).to(self.device)

        # Target reached flag
        self.target_reached = torch.zeros(self.num_envs).to(self.device).bool()

        # --- Lie Algebra ---
        # List of mappings
        map_list = [[[identity_map, identity_map], [exp_bruno, log_bruno],     [exp_stereo, log_stereo]],
                    [[identity_map, identity_map],],
                    [[identity_map, identity_map], [exp_quat_stereo, log_quat_stereo]],
                    [[identity_map, identity_map], [exp_se3, log_se3], [exp_gram_se3, log_gram_se3]]]

        # List of conversions
        conversions = [[convert_dq_to_Lab, dq_from_tr], 
                       [convert_euler_to_Lab, from_quat_to_euler], 
                       [convert_quat_trans_to_Lab, identity_map_conversion], 
                       [convert_homo_to_Lab, homo_from_mat_trans_LAB]]
        
        # Difference and multiply operators
        diff_operators = [dq_diff, euler_diff, q_trans_diff, mat_diff]
        mul_operators = [dq_mul, euler_mul, q_trans_mul, mat_mul]

        # List of interpolators
        interpolators = [ScLERP, None, None, None]

        # Lis of distance functions
        distances = [[dqLOAM_distance, geodesic_dist, double_geodesic_dist],
                     [geodesic_dist],
                     [geodesic_dist],
                     [geodesic_dist]]
        
        # Identities for each group
        identities = [[1,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
                      [0.0, 0.0, 0.0,   0.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0,   1.0, 0.0, 0.0, 0.0],
                      [1.0, 0.0, 0.0, 0.0,   0.0, 1.0, 0.0, 0.0,   0.0, 0.0, 1.0, 0.0,   0.0, 0.0, 0.0, 0.0]]
        
        # Normaliaztion functions
        normalizes = [dq_normalize, euler_normalize, norm_quat, norm_mat]

        # Assign the functions according to configuration
        self.exp = map_list[cfg.representation][cfg.mapping][0]                 # Exponential mapping
        self.log = map_list[cfg.representation][cfg.mapping][1]                 # Logarithmic mapping
        self.convert_to_Lab = conversions[cfg.representation][0]                # Conversion Lie group to IsaacLab representation
        self.convert_to_group = conversions[cfg.representation][1]              # Conversion IsaacLab representation to Lie group     
        self.interpolator = interpolators[cfg.representation]                   # Interpolator function
        self.dist_function = distances[cfg.representation][cfg.distance]        # Distance function
        self.diff_operator = diff_operators[cfg.representation]                 # Difference operator
        self.mul_operator = mul_operators[cfg.representation]                   # Multiply operator
        self.normalize = normalizes[cfg.representation] 
        self.identity = torch.tensor(identities[cfg.representation]).repeat(self.num_envs, 1).to(self.device).float()   

        
        # Initial pose in the group
        self.pose_group_r = torch.tensor(identities[cfg.representation]).to(self.device).repeat(self.num_envs, 1).float()
        
        self.log_dist = log_se3
        self.exp_dist = exp_se3
        self.to_group_dist = homo_from_mat_trans_LAB
        self.convert_to_Lab_dist = convert_homo_to_Lab
        self.diff_operator_dist = mat_diff
        self.mul_operator_dist = mat_mul
        self.normalize_dist = norm_mat

        self.log_dq = log_bruno
        self.exp_dq = exp_bruno
        
        self.convert_to_group_dq = dq_from_tr
        self.convert_to_Lab_dq = convert_dq_to_Lab

        self.max_obs_rot = -100000
        self.max_obs_pos = -100000

        self.min_obs_rot =  100000
        self.min_obs_pos =  100000

        self.max_obs_rot2 = -100000
        self.max_obs_pos2 = -100000

        self.min_obs_rot2 =  100000
        self.min_obs_pos2 =  100000

        self.actions_ee = torch.zeros(6).to(self.device).repeat(self.num_envs, 1).float()

        self.episode_count = 0


        # # Para T+Q que recibe [traslación, cuaternión wxyz]:
        # action_adapter = self.adapter_dq_log8
        # experiment_name = "T+Qp"

        # # Si T+Q suma internamente el cuaternión identidad, usa en su lugar:
        # # action_adapter = adapter_t_quaternion_delta
        # # experiment_name = "T+Q_delta"

        # report_path = Path(
        #     "/workspace/isaaclab/source/isaaclab_tasks/"
        #     "isaaclab_tasks/manager_based/"
        #     "aurova_reinforcement_learning/rl_manipulation"
        # ) / f"experimento_3_{experiment_name}_seed14.txt"

        # report_path.parent.mkdir(parents=True, exist_ok=True)

        # with report_path.open("w", encoding="utf-8") as report_file:
        #     with redirect_stdout(report_file):
        #         results = self.test_translation_rotation_coupling(
        #             action_adapter=self.adapter_t_quaternion_delta,
        #         )

        # print(f"Informe guardado en {report_path.resolve()}")

        # raise

        self.list_T = torch.empty((0)).to(self.device)
        self.list_MR = torch.empty((0)).to(self.device)
        self.list_mr = torch.empty((0)).to(self.device)




    @torch.no_grad()
    def test_translation_rotation_coupling(
        self,
        distance=0.01,
        theta_deg=(0, 1, 5, 15, 30, 60, 90),
        alpha_deg=(0, 30, 60, 90),
        action_adapter=None,
        quaternion_order="wxyz",
        dtype=torch.float32,
        map_fn = None,
    ):
        """
        Comprueba geométricamente el mapeo seleccionado en self.exp.

        No modifica el estado del robot.

        Convenciones físicas:
            xi = [rho_x, rho_y, rho_z, phi_x, phi_y, phi_z]
            rho: metros.
            phi: vector de rotación en radianes de ángulo completo.

        Se evalúan incrementos desde identidad:
            phi = theta * [0, 0, 1]
            rho = distance * [sin(alpha), 0, cos(alpha)]

        action_adapter:
            Función opcional xi [N,6] -> entrada esperada por self.exp.
            Debe conservar el significado físico de rho y phi.

        self.convert_to_Lab:
            Debe devolver [N,7]: posición y cuaternión.

        Returns:
            Diccionario de tensores, uno por combinación theta-alpha.
            Distancias en metros; ángulos indicados explícitamente.
        """
        if distance <= 0:
            raise ValueError("distance debe ser positivo.")
        if quaternion_order not in ("wxyz", "xyzw"):
            raise ValueError("quaternion_order debe ser 'wxyz' o 'xyzw'.")

        device = self.device

        # ------------------------------------------------------------
        # 1. Acciones físicas controladas.
        # ------------------------------------------------------------
        theta_grid, alpha_grid = torch.meshgrid(
            torch.as_tensor(theta_deg, device=device, dtype=dtype),
            torch.as_tensor(alpha_deg, device=device, dtype=dtype),
            indexing="ij",
        )

        theta_values = theta_grid.reshape(-1)
        alpha_values = alpha_grid.reshape(-1)

        theta = torch.deg2rad(theta_values)
        alpha = torch.deg2rad(alpha_values)

        rho = distance * torch.stack(
            (
                torch.sin(alpha),
                torch.zeros_like(alpha),
                torch.cos(alpha),
            ),
            dim=-1,
        )

        phi = torch.stack(
            (
                torch.zeros_like(theta),
                torch.zeros_like(theta),
                theta,
            ),
            dim=-1,
        )

        xi = torch.cat((rho, phi), dim=-1)

        # ------------------------------------------------------------
        # 2. Evaluar TU implementación.
        # No se aplican escalados adicionales ni normalización de xi.
        # ------------------------------------------------------------
        mapping_input = (
            xi.clone()
            if action_adapter is None
            else action_adapter(xi.clone())
        )

        mapping_function = self.exp if map_fn is None else map_fn

        print("Mapeo evaluado:", mapping_function)
        print("Forma de entrada:", mapping_input.shape)

        group_increment = mapping_function(mapping_input)

        pose_lab = self.convert_to_Lab(group_increment)

        if not isinstance(pose_lab, torch.Tensor):
            raise TypeError(
                "Adapta la salida de convert_to_Lab: se espera un tensor [N,7]."
            )

        if pose_lab.shape != (xi.shape[0], 7):
            raise ValueError(
                f"convert_to_Lab devuelve {tuple(pose_lab.shape)}; "
                f"se esperaba {(xi.shape[0], 7)}."
            )

        if not torch.isfinite(pose_lab).all().item():
            raise ValueError(
                "El mapeo produce NaN/Inf, posiblemente en theta=0."
            )

        # Referencias y métricas en float64.
        p_actual = pose_lab[:, :3].to(dtype=torch.float64)
        q_actual = pose_lab[:, 3:].to(dtype=torch.float64)

        if quaternion_order == "xyzw":
            q_actual = q_actual[:, [3, 0, 1, 2]]

        q_norm = torch.linalg.vector_norm(q_actual, dim=-1)

        if (q_norm < 1e-12).any().item():
            raise ValueError("El mapeo devuelve un cuaternión nulo.")

        # Se registra el error de norma antes de normalizar para medir ángulos.
        q_norm_error = (q_norm - 1.0).abs()
        q_unit = q_actual / q_norm[:, None]

        # ------------------------------------------------------------
        # 3. Referencia SE(3) independiente mediante exponencial matricial.
        # Evita reutilizar tu implementación de V(phi).
        # ------------------------------------------------------------
        rho_ref = rho.to(dtype=torch.float64)
        phi_ref = phi.to(dtype=torch.float64)

        batch_size = xi.shape[0]
        xi_hat = torch.zeros(
            (batch_size, 4, 4),
            device=device,
            dtype=torch.float64,
        )

        x, y, z = phi_ref.unbind(dim=-1)

        xi_hat[:, 0, 1] = -z
        xi_hat[:, 0, 2] = y
        xi_hat[:, 1, 0] = z
        xi_hat[:, 1, 2] = -x
        xi_hat[:, 2, 0] = -y
        xi_hat[:, 2, 1] = x
        xi_hat[:, :3, 3] = rho_ref

        T_reference = torch.matrix_exp(xi_hat)

        p_lie = T_reference[:, :3, 3]
        p_separated = rho_ref

        # ------------------------------------------------------------
        # 4. Error angular respecto a la rotación esperada alrededor de z.
        # q_ref^{-1} * q_actual, con cuaterniones wxyz.
        # ------------------------------------------------------------
        half_theta = 0.5 * phi_ref[:, 2]

        q_reference = torch.stack(
            (
                torch.cos(half_theta),
                torch.zeros_like(half_theta),
                torch.zeros_like(half_theta),
                torch.sin(half_theta),
            ),
            dim=-1,
        )

        w_ref = q_reference[:, :1]
        v_ref = q_reference[:, 1:]
        w_actual = q_unit[:, :1]
        v_actual = q_unit[:, 1:]

        w_error = (
            w_ref * w_actual
            + (v_ref * v_actual).sum(dim=-1, keepdim=True)
        )

        v_error = (
            w_ref * v_actual
            - w_actual * v_ref
            - torch.cross(v_ref, v_actual, dim=-1)
        )

        rotation_error = 2.0 * torch.atan2(
            torch.linalg.vector_norm(v_error, dim=-1),
            w_error[:, 0].abs(),
        )

        # ------------------------------------------------------------
        # 5. Métricas de traslación.
        # ------------------------------------------------------------
        rho_norm = torch.linalg.vector_norm(rho_ref, dim=-1)
        actual_norm = torch.linalg.vector_norm(p_actual, dim=-1)

        error_to_lie = torch.linalg.vector_norm(
            p_actual - p_lie, dim=-1
        )
        error_to_separated = torch.linalg.vector_norm(
            p_actual - p_separated, dim=-1
        )

        theoretical_coupling = torch.linalg.vector_norm(
            p_lie - p_separated, dim=-1
        )

        # Ángulo entre la traslación de entrada y la producida.
        cross_norm = torch.linalg.vector_norm(
            torch.cross(rho_ref, p_actual, dim=-1), dim=-1
        )
        dot = (rho_ref * p_actual).sum(dim=-1)

        direction_change = torch.rad2deg(torch.atan2(cross_norm, dot))
        direction_change = torch.where(
            actual_norm > 1e-12,
            direction_change,
            torch.full_like(direction_change, float("nan")),
        )

        results = {
            "theta_deg": theta_values,
            "alpha_deg": alpha_values,
            "xi_physical": xi,
            "mapping_input": mapping_input,
            "translation_actual_m": p_actual,
            "translation_lie_m": p_lie,
            "translation_separated_m": p_separated,
            "error_to_lie_m": error_to_lie,
            "error_to_separated_m": error_to_separated,
            "theoretical_coupling_m": theoretical_coupling,
            "theoretical_coupling_relative": theoretical_coupling / rho_norm,
            "actual_change_relative": error_to_separated / rho_norm,
            "translation_norm_ratio": actual_norm / rho_norm,
            "direction_change_deg": direction_change,
            "rotation_error_deg": torch.rad2deg(rotation_error),
            "quaternion_norm_error": q_norm_error,
        }

        # Transferencia conjunta a CPU para imprimir.
        columns = torch.stack(
            (
                theta_values.to(torch.float64),
                alpha_values.to(torch.float64),
                error_to_lie * 1000,
                error_to_separated * 1000,
                theoretical_coupling * 1000,
                actual_norm / rho_norm,
                direction_change,
                torch.rad2deg(rotation_error),
            ),
            dim=-1,
        ).cpu().tolist()

        print(
            "\n theta  alpha | err Lie  err Sep  acopl.ref |"
            " |p|/|rho|  desvio   err R"
        )
        print(
            "   deg    deg |      mm       mm         mm |"
            "               deg     deg"
        )

        for th, al, e_lie, e_sep, coupling, ratio, deviation, e_rot in columns:
            print(
                f"{th:6.1f} {al:6.1f} | "
                f"{e_lie:8.5f} {e_sep:8.5f} {coupling:10.5f} | "
                f"{ratio:9.5f} {deviation:7.3f} {e_rot:7.4f}"
            )

        print(
            "\nMáximo error de norma del cuaternión:",
            f"{q_norm_error.max().item():.3e}",
        )

        return results

    def adapter_se3(self, xi):
        """
        Entrada del ensayo: [rho, phi].
        Salida para tu SE(3): [phi, rho].
        """
        return torch.cat((xi[:, 3:6], xi[:, :3]), dim=-1)

    def adapter_dq_log8(self, xi):
        """
        Entrada del ensayo: [rho, phi].

        Salida: logaritmo dual de 8 componentes:
            [0, phi_x/2, phi_y/2, phi_z/2,
            0, rho_x/2, rho_y/2, rho_z/2]

        Requiere una exponencial DQ que acepte esta convención:
        dos cuaterniones puros, parte real primero, orden wxyz.
        """
        rho = xi[:, :3]
        phi = xi[:, 3:6]
        zero = torch.zeros_like(xi[:, :1])

        return torch.cat(
            (
                zero,
                0.5 * phi,
                zero,
                0.5 * rho,
            ),
            dim=-1,
        )

    def adapter_dq6(self, xi):
        """
        Entrada del ensayo:
            [rho, phi]

        Entrada de tu función exp:
            [phi/2, rho/2]
        """
        rho = xi[:, :3]
        phi = xi[:, 3:6]

        return torch.cat(
            (0.5 * phi, 0.5 * rho),
            dim=-1,
        )

    def adapter_t_quaternion(self, xi):
        """
        Entrada del ensayo: [rho, phi].

        Salida para T+Q:
            [rho_x, rho_y, rho_z, qw, qx, qy, qz]

        El cuaternión representa la rotación phi.
        """
        rho = xi[:, :3]
        phi = xi[:, 3:6]

        angle = torch.linalg.vector_norm(
            phi, dim=-1, keepdim=True
        )

        # sin(angle/2)/angle, con límite 1/2 cuando angle=0.
        factor = 0.5 * torch.sinc(angle / (2.0 * torch.pi))

        quaternion = torch.cat(
            (
                torch.cos(0.5 * angle),
                factor * phi,
            ),
            dim=-1,
        )

        return torch.cat((rho, quaternion), dim=-1)

    def adapter_t_quaternion_delta(self, xi):
        """
        Solo para un mapeo que suma internamente identidad
        a la parte de cuaternión antes de normalizarla.
        """
        result = self.adapter_t_quaternion(xi)
        result[:, 3] -= 1.0
        return result

    @torch.no_grad()
    def project_unit_dq(self, dq):
        """
        Entrada y salida: [N,8], orden [qr, qd], ambos wxyz.

        Impone:
            ||qr|| = 1
            qr · qd = 0
        """
        if dq.shape[-1] != 8:
            raise ValueError("Se esperaba un tensor DQ de 8 componentes.")

        qr = dq[..., :4]
        qd = dq[..., 4:]

        norm = torch.linalg.vector_norm(qr, dim=-1, keepdim=True)

        if (norm < 1e-12).any().item():
            raise ValueError("La parte real del DQ es nula.")

        qr_unit = qr / norm
        qd_scaled = qd / norm

        dot = (qr_unit * qd_scaled).sum(dim=-1, keepdim=True)
        qd_unit = qd_scaled - dot * qr_unit

        return torch.cat((qr_unit, qd_unit), dim=-1)


    @torch.no_grad()
    def adapter_dq_direct(self, xi):
        """
        Entrada del ensayo: [N,6], orden [rho, phi].

        Construye:
            qr = cuaternión de la rotación phi
            qd_raw = [0, rho/2]

        Mantiene qd_raw independiente de phi y proyecta el resultado
        a un cuaternión dual unitario.
        """
        rho = xi[:, :3]
        phi = xi[:, 3:6]

        angle = torch.linalg.vector_norm(
            phi, dim=-1, keepdim=True
        )

        # sin(angle/2)/angle, estable en angle=0.
        factor = 0.5 * torch.sinc(angle / (2.0 * torch.pi))

        qr = torch.cat(
            (
                torch.cos(0.5 * angle),
                factor * phi,
            ),
            dim=-1,
        )

        qd_raw = torch.cat(
            (
                torch.zeros_like(rho[:, :1]),
                0.5 * rho,
            ),
            dim=-1,
        )

        dq_raw = torch.cat((qr, qd_raw), dim=-1)

        return self.project_unit_dq(dq_raw)
    



    # Method to add all the prims to the scene --> Overrides method of DirectRLEnv
    def _setup_scene(self, ):
        '''
        NOTE: The "self.scene" variable is declared at "super().__init__(cfg, render_mode, **kwargs)" in __init__
        '''
    
        # Add ground plane
        spawn_ground_plane(prim_path = "/World/ground", cfg = GroundPlaneCfg())

        # Clone, filter and replicate
        self.scene.clone_environments(copy_from_source=False)
        # clone_environments: Creates clones of the environment /World/envs/env_0.
        #     if "copy_from_source" is False, clones inherit from /World/envs/env_0 and mirror its changes.

        self.scene.filter_collisions(global_prim_paths=[])
        # filter_collisions: Disables collisions between the environments in /World/envs/env_.* and enables collisions with the prims in global prim paths (e.g. ground plane).
        #     if "global_prim_paths" is None, environments do not collide with each other.

        # Add articulations to scene
        if self.cfg.robot == self.cfg.UR5e:
            self.scene.articulations[self.cfg.keys[self.cfg.robot]] = Articulation(self.cfg.robot_cfg_1)
        
        elif self.cfg.robot == self.cfg.GEN3:
            self.scene.articulations[self.cfg.keys[self.cfg.robot]] = Articulation(self.cfg.robot_cfg_2)

        elif self.cfg.robot == self.cfg.UR5e_3f:
            self.scene.articulations[self.cfg.keys[self.cfg.robot]] = Articulation(self.cfg.robot_cfg_3)

        elif self.cfg.robot == self.cfg.UR5e_NOGRIP:
            self.scene.articulations[self.cfg.keys[self.cfg.robot]] = Articulation(self.cfg.robot_cfg_4)

        # Add extras (markers, ...)
        self.scene.extras["markers"] = VisualizationMarkers(self.cfg.marker_cfg)

        # Add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)


    # Method to preprocess the actions so they have a proper format
    def _preprocess_actions(self, actions: torch.Tensor) -> torch.Tensor:
        '''
        In:
            - actions - torch.Tensor (N, m): incremental actions in the Lie algebra

        Out:
            - actions - torch.Tensor: preprocessed actions.
        '''

        self.actions_ee = actions

        # Clamp actions
        if self.cfg.representation == self.cfg.MAT and (self.cfg.mapping == 0 or self.cfg.mapping == 2):
            actions[:, :3] = torch.clamp(actions[:, :3], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])
            actions[:, 4:7] = torch.clamp(actions[:, 4:7], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])
            actions[:, 8:11] = torch.clamp(actions[:, 8:11], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])

            actions[:, 3] = torch.clamp(actions[:,3], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])
            actions[:, 7] = torch.clamp(actions[:, 7], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])
            actions[:, 11] = torch.clamp(actions[:, 11], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])

        else:
            # actions[:, :3] = torch.clamp(actions[:, :3], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])
            # actions[:, 3:] = torch.clamp(actions[:, 3:], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])

            actions[:, :3] *= self.cfg.action_scaling[0]
            actions[:, 3:] *= self.cfg.action_scaling[1]

        return actions
    
    
    # Obtain the end effector pose of the robot in the base frame
    def _get_ee_pose(self):
        '''
        In: 
            - None

        Out:
            - ee_pos_r - torch.tensor(N, 3): position of the end effector in the base frame for each environment.
            - ee_quat_r - torch.tensor(N, 4): orientation as a quaternions of the end effector in the base frame for each environment.
            - jacobian - torch.tensor(N, 6, n_joints (6 or 7)): jacobian of all robots' end effector. 
            - joint_pos - torch.tensor(N, n_joints(6 or 7)): joint position of the robot.
        '''
        
        # Obtains the jacobian of the end effector of the robot
        jacobian = self.scene.articulations[self.cfg.keys[self.cfg.robot]].root_physx_view.get_jacobians()[:, self.ee_jacobi_idx, :, self._robot_joints_idx]

        # Obtains the pose of the end effector in the world frame
        ee_pose_w = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.body_state_w[:, self.ee_jacobi_idx+1, 0:7]

        # Obtains the pose of the base of the robot in the world frame
        root_pose_w = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.root_state_w[:, 0:7]
        
        # Obtains the joint position
        joint_pos = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.joint_pos[:, self._robot_joints_idx]

        # Transforms end effector frame coordinates (in world) into root (local / base) coordinates
        ee_pos_r, ee_quat_r = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )
        # root = T01 // ee = T02 -> substract = (T01)^-1 * T02 = T10 * T02 = T12
        
        return ee_pos_r, ee_quat_r, jacobian, joint_pos


    # Performs the action increment
    def perform_increment(self, actions):
        '''
        In: 
            - actions - torch.tensor(N, m): the increment to be performed to the actual pose in the Lie algebra.

        Out:
            - None
        '''

        # COMENTADO 1
        # Perform increment in the algebra and exponential map -> (plus operator)
        # action_pose = self.exp(self.robot_rot_ee_pose_r_lie_rel2 + actions)
        # action_pose = self.mul_operator(self.target_pose_r_group, action_pose)
        # action_pose = self.normalize(action_pose)

        # COMENTADO 2
        # action_pose = self.exp(actions)
        # action_pose = self.mul_operator(self.pose_group_r, action_pose)
        # action_pose = self.normalize(action_pose)
        # action_pose_lab = self.convert_to_Lab(action_pose)

        # COMENTADO 3
        # actions += self.identity
        # action_pose = self.exp(actions)
        # action_pose = self.normalize(action_pose)
        # action_pose = self.mul_operator(self.pose_group_r, action_pose)
        # action_pose = self.normalize(action_pose)
        # action_pose_lab = self.convert_to_Lab(action_pose)


        # COMENTADO 4
        # # self.saved_actions.append(actions)
        # action_pose = self.exp_dist(actions, so3=True, compensate=False)

        # # action_pose.view(-1,4,4)[:, :3, 3] /= 2.5
        
        # pose_lab = self.convert_to_Lab(self.pose_group_r)
        # action_pose = self.mul_operator_dist(self.to_group_dist(t = pose_lab[:, :3], r = pose_lab[:, 3:]), action_pose)
        # action_pose = self.normalize_dist(action_pose)
        # action_pose_lab = self.convert_to_Lab_dist(action_pose)


        # COMENTADO 5
        actions = self.exp(actions)
        actions = self._preprocess_actions(actions)
        actions += self.identity

        # actions = self.normalize(actions)
        action_pose = self.mul_operator(self.pose_group_r, actions)
        action_pose = self.normalize(action_pose)
        action_pose_lab = self.convert_to_Lab(action_pose)
        

        # Set the command for the IKDifferentialController
        self.controller.set_command(action_pose_lab)
                
        # Obtains the poses
        ee_pos_r, ee_quat_r, jacobian, joint_pos = self._get_ee_pose()

        
        # Get the actions for the robot. Concatenates:
        #   - the joint coordinates for the action computed by the IKDifferentialController and
        #   - the joint coordinates for the hand.
        self.actions = self.controller.compute(ee_pos_r, ee_quat_r, jacobian, joint_pos)


    # Method called before executing control actions on the simulation --> Overrides method of DirecRLEnv
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        '''
        In: 
            - actions - torch.tensor(N, ...): actions to apply to the environment.

        Out:
            - None
        '''

        # Preprocessing actions
        # if not (self.cfg.representation == self.cfg.MAT and (self.cfg.mapping == 0 or self.cfg.mapping == 2)):
        #     actions = self._preprocess_actions(actions)

        # Obtains the increments and the poses
        self.perform_increment(actions = actions)


    # Applies the preprocessed action in the environment --> Overrides method of DirecRLEnv
    def _apply_action(self) -> None:

        # Applies joint actions to the robot
        self.scene.articulations[self.cfg.keys[self.cfg.robot]].set_joint_position_target(self.actions, joint_ids=self._all_joints_idx)


    # Update the position of the markers with debug purposes
    def update_markers(self):
        '''
        Current markers:
            - End effector of the robot.
            - Pose of the object.
        '''
        
        # Obtains the positions of the of the robots
        ee_pose_w_1 = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.body_state_w[:, self.ee_jacobi_idx+1, 0:7]

        # Obtains a tensor of indices (a tensor containing tensors from 0 to the number of markers)
        marker_indices = torch.arange(self.scene.extras["markers"].num_prototypes).repeat(self.num_envs)

        # Updates poses in simulation
        self.scene.extras["markers"].visualize(translations = torch.cat((self.debug_robot_ee_pose_w[:, :3],       
                                                                         self.debug_target_pose_w[:, :3],)), 
                                                orientations = torch.cat((self.debug_robot_ee_pose_w[:, 3:], 
                                                                          self.debug_target_pose_w[:,3:],),), 
                                                marker_indices=marker_indices)


    # Updates the poses of the object and robot so they can match when performing the grasp
    def update_new_poses(self):
        '''
        In:
            - None
        
        Out:
            - None
        '''

        # --- Robot poses ---
        # Obtain the pose of the robot's end effector in world frame
        self.debug_robot_ee_pose_w = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.body_state_w[:, self.ee_jacobi_idx+1, 0:7]

        # Obtain the pose of the end effector in robot's root frame
        robot_rot_ee_pos_r, robot_rot_ee_quat_r = subtract_frame_transforms(t01 = self.robot_root_pose_w[:, :3],     q01 = self.robot_root_pose_w[:, 3:],
                                                                            t02 = self.debug_robot_ee_pose_w[:, :3], q02 = self.debug_robot_ee_pose_w[:, 3:])

        # Convert the transformed pose to the world frame
        robot_rot_ee_pos_w, robot_rot_ee_quat_w = combine_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                                           t12 = robot_rot_ee_pos_r,            q12 = robot_rot_ee_quat_r)
        self.debug_robot_ee_pose_w = torch.cat((robot_rot_ee_pos_w, robot_rot_ee_quat_w), dim = -1)

        # Fix double cover
        neg_idx = robot_rot_ee_quat_r[:, 0] < 0.0
        robot_rot_ee_quat_r[neg_idx] *= -1

        # Build the group object
        self.pose_group_r = self.convert_to_group(robot_rot_ee_pos_r, robot_rot_ee_quat_r)
        pose_group_se3 = self.to_group_dist(robot_rot_ee_pos_r, robot_rot_ee_quat_r)
        target_group_se3 = self.to_group_dist(self.target_pose_r[:, :3], self.target_pose_r[:, 3:])

        # Transform to the Lie algebra
        self.robot_rot_ee_pose_r_lie = self.log(self.pose_group_r)
        diff = self.diff_operator_dist(target_group_se3, pose_group_se3)
        self.robot_rot_ee_pose_r_lie_rel = self.log_dist(diff, so3 = False)


        diff = self.diff_operator(self.target_pose_r_group, self.pose_group_r)
        self.robot_rot_ee_pose_r_lie_rel2 = self.log(diff)
        

        # --- Target pose ---
        # Obtain the pose for the target in the world frame
        grasp_point_obj_pos_r, grasp_point_obj_quat_r = combine_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                                                  t12 = self.target_pose_r[:, :3], q12 = self.target_pose_r[:, 3:])
        self.debug_target_pose_w = torch.cat((grasp_point_obj_pos_r, grasp_point_obj_quat_r), dim = -1)


    # Getter for the observations of the environment --> Overrides method of DirectRLEnv
    def _get_observations(self) -> dict:
        '''
        In:
            - None
        
        Out:
            - observations - dict: observations from the environment --> Needs to be with "policy" key. 
        '''

        # Updates the poses of the robot's end effector and the object so they match
        self.update_new_poses()

        # target_lie = self.log(self.target_pose_r_group, so3 = True)
        target_lie = self.log(self.target_pose_r_group)
        
        # Builds the tensor with all the observations in a single row tensor (N, m)
        # obs = copy.deepcopy(torch.cat((self.robot_rot_ee_pose_r_lie, 
        #                                target_lie,
        #                                self.robot_rot_ee_pose_r_lie_rel2), dim = -1).round(decimals=3))

                
        # # obs = copy.deepcopy(torch.cat((self.robot_rot_ee_pose_r_lie, self.target_pose_r_lie), dim = -1))
        # obs[:, 14:17] /= 0.43    # TQ norel 0.851 # DQ+ norel # 1.0   # T+so3 norel: 3.2  # MAT norel: 3.127 # DQ norel: 2.42  # T+Q: 0.43 # DQ: 1.0 , T+SO3: 1.57 MATNEW: 1.64 # DQ+: 0.74
        # obs[:, 17:] /= 1.0      # TQ norel 1.0   # DQ+ norel # 0.364 # T+so3 norel: 0.83 # MAT norel: 1.317 # DQ norel: 1.47  # T+Q: 1.0  # DQ:  1.0, T+SO3: 0.4 MATNEW: 0.43 # DQ+: 0.24

        # obs[:, 7:10] /= 0.7        # TQ norel: 0.7  # MAT norel:3.127  # T+so3: 3.1  # DQ: 1.0
        # obs[:, 10:14]  /= 1.0      # TQ norel: 1.0  # MAT norel:1.167  # T+so3: 0.7  # DQ: 0.43

        # obs[:, :3] /= 0.851   
        # obs[:, 3:7]  /= 1.0    
         
        
        # Builds the tensor with all the observations in a single row tensor (N, m)
        obs = copy.deepcopy(self.robot_rot_ee_pose_r_lie_rel)

                
        # obs = copy.deepcopy(torch.cat((self.robot_rot_ee_pose_r_lie, self.target_pose_r_lie), dim = -1))
        obs[:, :3] /= 1.64     # TQ norel 0.851 # DQ+ norel # 1.0   # T+so3 norel: 3.2  # MAT norel: 3.127 # DQ norel: 2.42  # T+Q: 0.43 # DQ: 1.0 , T+SO3: 1.57 MATNEW: 1.64 # DQ+: 0.74  # EULER: 1.14
        obs[:, 3:] /= 0.43     # TQ norel 1.0   # DQ+ norel # 0.364 # T+so3 norel: 0.83 # MAT norel: 1.317 # DQ norel: 1.47  # T+Q: 1.0  # DQ:  1.0, T+SO3: 0.4 MATNEW: 0.43 # DQ+: 0.24   # EULER: 6.29

        # obs = obs.view(-1, 3, 3)
        # obs[:, :, -1] /= 0.768
        # obs = obs.view(-1, 9)


        # self.max_obs_rot = max(self.max_obs_rot, obs[:, :3].max().item())
        # self.max_obs_pos = max(self.max_obs_pos, obs[:, 3:].max().item())

        # self.min_obs_rot = min(self.min_obs_rot, obs[:, :3].min().item())
        # self.min_obs_pos = min(self.min_obs_pos, obs[:, 3:].min().item())

        # print("MAX ROT: ", self.max_obs_rot)
        # print("MAX POS: ", self.max_obs_pos)
        # print("MIN ROT: ", self.min_obs_rot)
        # print("MIN POS: ", self.min_obs_pos)
        # print("-----------")

        # if self.prev_pose != None:
        #     mean_T = torch.mean(torch.norm(self.prev_pose[:, :3] - self.robot_rot_ee_pose_r_lie[:, :3], dim=-1)).unsqueeze(0)
        #     max_R = torch.mean(self.prev_pose[:, 3:] - self.robot_rot_ee_pose_r_lie[:, 3:]).unsqueeze(0)
        #     min_R = torch.min(self.prev_pose[:, 3:] - self.robot_rot_ee_pose_r_lie[:, 3:]).unsqueeze(0)

        #     self.list_T = torch.cat((self.list_T, mean_T), dim = -1)
        #     self.list_MR = torch.cat((self.list_MR, max_R), dim = -1)
        #     self.list_mr = torch.cat((self.list_mr, min_R), dim = -1)

        #     print("T: ", torch.mean(self.list_T))
        #     print("MR: ", torch.mean(self.list_MR))
        #     # print("mr: ", torch.mean(self.list_mr))
            
        # print("-----")
        
        # self.prev_pose = self.robot_rot_ee_pose_r_lie


        

        # Builds the dictionary
        observations = {"policy": obs}
        
        # Updates markers
        if self.cfg.debug_markers:
            self.update_markers()

        return observations


    # Computes the reward of the transition --> Overrides method of DirectRLEnv
    def _get_rewards(self) -> torch.Tensor:
        '''
        In:
            - None

        Out:
            - rewards - torch.tensor(N,1): reward for each environment.
        '''  

        # ---- Distance computation ----
        if not self.cfg.se3_dist:
            dist = self.dist_function(self.pose_group_r, self.target_pose_r_group, self.log, self.diff_operator)                                                                   
        else:
            pose_lab = self.convert_to_Lab(self.pose_group_r)

            pose_se3 = self.to_group_dist(t = pose_lab[:, :3], r = pose_lab[:, 3:])
            tgt_se3  = self.to_group_dist(t = self.target_pose_r[:, :3], r = self.target_pose_r[:, 3:])

            # a = self.log_dist(self.diff_operator_dist(pose_se3, tgt_se3))

            # self.max_obs_rot2 = max(self.max_obs_rot2, a[:, :3].max().item())
            # self.max_obs_pos2 = max(self.max_obs_pos2, a[:, 3:].max().item())
    
            # self.min_obs_rot2 = min(self.min_obs_rot2, a[:, :3].min().item())
            # self.min_obs_pos2 = min(self.min_obs_pos2, a[:, 3:].min().item())
    
            # print("MAX ROT: ", self.max_obs_rot2)
            # print("MAX POS: ", self.max_obs_pos2)
            # print("MIN ROT: ", self.min_obs_rot2)
            # print("MIN POS: ", self.min_obs_pos2)
            # print("-----------")

            dist = self.dist_function(pose_se3, tgt_se3, self.log_dist, self.diff_operator_dist)                                                                   

        # Obtains wether the agent is approaching or not
        mod = (2*(dist < self.prev_dist).int() - 1).float()

        # Target reached flag
        self.target_reached = dist < self.cfg.distance_thres

        # ---- Distance reward ----
        # Reward for the approaching
        reward = mod * self.cfg.rew_scale_dist * torch.exp(-2*dist)

        # ---- Reward composition ----
        # Phase reward plus bonuses
        reward = reward + self.target_reached * self.cfg.bonus_tgt_reached #  - torch.norm(self.actions_ee, dim = -1) * 10

        # Update previous distances
        self.prev_dist = dist
        
        return reward
    

    # Verifies when to reset the environment --> Overrides method of DirecRLEnv
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        In:
            - None

        Out:
            - truncated - torch.tensor(N, 1): tensor of boolean indicating if the episodes was truncated (finished badly).
            - terminated - torch.tensor(N, 1): tensor of boolean indicating if the episodes was terminated (finished).
        '''

        # Computes time out indicators
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Checks out of bounds in velocity
        out_of_bounds = torch.norm(self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.body_state_w[:, self.ee_jacobi_idx+1, 7:], dim = -1) > self.cfg.velocity_limit 

        # Truncated and terminated variables
        truncated = out_of_bounds
        terminated = torch.logical_or(time_out, self.target_reached*int(not self.cfg.test))

        # if terminated.item() or truncated.item():

        #     pose_lab = self.convert_to_Lab(self.pose_group_r)
            
        #     pose_se3 = self.to_group_dist(t = pose_lab[:, :3], r = pose_lab[:, 3:])
        #     tgt_se3  = self.to_group_dist(t = self.target_pose_r[:, :3], r = self.target_pose_r[:, 3:])

        #     dist = self.dist_function(pose_se3, tgt_se3, self.log_dist, self.diff_operator_dist) 
        #     print(dist)
        #     print(self.my_obs)
        #     torch.save(self.my_obs, "evol_TQ2.pth")
        #     raise

        if self.cfg.test:
            self.trajectory.append(self.debug_robot_ee_pose_w)
            
            if self.target_reached.item() and not self.is_tgt_reached:
                self.is_tgt_reached = True
                self.step_at_reached = copy.deepcopy(self.episode_length_buf)
            
            if terminated.item() or truncated.item():
                my_res_dict = {}
                my_res_dict["success"] = self.target_reached
                my_res_dict["end_pose"] = self.debug_robot_ee_pose_w
                my_res_dict["tgt_pose"] = self.target_pose_r
                my_res_dict["saved_actions"] = self.saved_actions
                
                # my_res_dict["obs_map"] = [self.log_dist, self.exp_dist]
                # my_res_dict["obs_conversions"] = [self.to_group_dist, self.convert_to_Lab_dist]

                # my_res_dict["action_map"] = [self.log, self.exp]
                # my_res_dict["action_conversions"] = [self.convert_to_group, self.convert_to_Lab]

                my_res_dict["trajectory"] = self.trajectory

                my_res_dict["threshold"] = self.cfg.distance_thres
                my_res_dict["step_reach"] = self.step_at_reached

                name = self.cfg.mapping_names[self.cfg.representation]
                # name = self.cfg.mapping_names[self.cfg.representation+1]

                path = "/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/manager_based/aurova_reinforcement_learning/rl_manipulation/exp10/" + name+"_long"

                print("--- Episode: ", self.episode_count)
 
                with open(os.path.join(path, str(self.episode_count) + '.pickle'), 'wb') as handle:
                    pickle.dump(my_res_dict, handle)

                if self.episode_count == 100:
                    raise

        return truncated, terminated
    
    
    # Resets the robot JOINT positions
    def reset_robot(self, env_ids):
        '''
        In:
            - env_ids - torch.tensor(m): IDs for the 'm' environments that need to be resetted.
        
        Out:
            - None
        '''

        # Default joint position for the robots
        joint_pos = self.default_joint_pos[env_ids]
        joint_vel = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.default_joint_vel[env_ids]

        # Write the joint positions to the environments
        self.scene.articulations[self.cfg.keys[self.cfg.robot]].write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)


    # Resets the robot according to their END EFFECTOR
    def reset_robot_ee(self, env_ids):
        '''
        In:
            - env_ids - torch.tensor(m): IDs for the 'm' environments that need to be resetted.
        
        Out:
            - None
        '''

        # Sample a random position using the end effector ranges with the shape of all environmnets
        ee_init_pose = sample_uniform(
            self.ee_pose_ranges[self.cfg.robot, :, 0],
            self.ee_pose_ranges[self.cfg.robot, :, 1],
            [self.num_envs, self.ee_pose_ranges[0, :, 0].shape[0]],
            self.device,
        )

        # Transforms Euler to quaternion
        quat = quat_from_euler_xyz(roll = ee_init_pose[:, 3],
                                    pitch = ee_init_pose[:, 4],
                                    yaw = ee_init_pose[:, 5])
        
        # Builds the new initial pose
        ee_init_pose = torch.cat((ee_init_pose[:, :3], quat), dim = -1)

        # Save sampled pose
        self.reset_robot_poses_r[env_ids] = ee_init_pose[env_ids]

        # Sets the command to the DifferentialIKController
        self.controller.set_command(ee_init_pose)

        # Obtains current poses for the robot
        ee_pos_r, ee_quat_r, jacobian, joint_pos = self._get_ee_pose()  

        # Obtains the joint positions to reset. Concatenates:
        #   - the joint coordinates for the action computed by the IKDifferentialController and
        #   - the joint coordinates for the hand.
        joint_pos = torch.cat((self.controller.compute(ee_pos_r, ee_quat_r, jacobian, joint_pos), 
                               self.default_joint_pos[:, (6):]), 
                               dim=-1)[env_ids] 
        
        # Obtains the joint velocities
        joint_vel = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.default_joint_vel[env_ids]
       
        # Writes the state to the simulation
        self.scene.articulations[self.cfg.keys[self.cfg.robot]].write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)


    # Resets the simulation --> Overrides method of DirectRLEnv
    def _reset_idx(self, env_ids: Sequence[int] | None):
        '''
        In: 
            - env_ids - Sequence(m): 'm' indexes of the environments that need to be resetted.

        Out:
            - None
        '''

        # Reset method from DirectRLEnv
        super()._reset_idx(env_ids)

        self.episode_count = self.episode_count + 1
        # Reset the count
        self.count = 0

        # --- Reset the robot ---
        # Reset the robot first to the default joint position so the IK is easier to compute afterwards
        self.reset_robot(env_ids = env_ids)

        # Reset the robot to a random Euclidean position
        self.reset_robot_ee(env_ids = env_ids)
    
    
        # --- Reset controller ---
        self.controller.reset()
        
        # --- Reset target ---
        # Sample a random pose for the target
        target_init_pose = sample_uniform(
            self.target_pose_ranges[0, :, 0],
            self.target_pose_ranges[0, :, 1],
            [self.num_envs, self.target_pose_ranges[0, :, 0].shape[0]],
            self.device,
        )

        # Transforms Euler to quaternion
        quat = quat_from_euler_xyz(roll = target_init_pose[:, 3],
                                    pitch = target_init_pose[:, 4],
                                    yaw = target_init_pose[:, 5])
        
        neg_idx = quat[:, 0] < 0.0
        quat[neg_idx] *= -1

        # Builds the new initial pose for the target
        self.target_pose_r[env_ids] = torch.cat((target_init_pose[:, :3], quat), dim = -1)[env_ids].float()

        self.target_pose_r_group[env_ids] = self.convert_to_group(target_init_pose[:, :3], quat)[env_ids]
        self.target_pose_r_lie[env_ids] = self.log(self.target_pose_r_group)[env_ids]

        # --- Reset previous values ---
        # Reset previous distances
        self.prev_dist[env_ids] = torch.tensor(torch.inf).repeat(self.num_envs).to(self.device)[env_ids]
        self.target_reached[env_ids] = torch.zeros(self.num_envs).bool().to(self.device)[env_ids]
        self.actions[env_ids] = torch.zeros(self.num_envs, 6).to(self.device)[env_ids]
        
        # Updates the poses 
        self.update_new_poses()  

        self.my_obs = copy.deepcopy(self.robot_rot_ee_pose_r_lie_rel)


        self.trajectory = []
        self.saved_actions = []
        self.is_tgt_reached = False
        self.step_at_reached = 0 
        self.prev_pose = None
        
