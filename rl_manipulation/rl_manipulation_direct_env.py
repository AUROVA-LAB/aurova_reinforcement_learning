from __future__ import annotations

import os
import torch
from collections.abc import Sequence
import copy

from .rl_manipulation_direct_env_cfg import RLManipulationDirectCfg, update_cfg, update_collisions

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
from isaaclab.sensors import ContactSensor
from isaaclab.markers import VisualizationMarkers
from isaaclab.assets import RigidObject

from stable_baselines3 import PPO


# Class for the Bimanual Direct Environment
class RLManipulationDirect(DirectRLEnv):
    cfg: RLManipulationDirectCfg

    # --- init function ---
    def __init__(self, cfg: RLManipulationDirectCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        # --- Debug variables ---
        # Debug poses for the object and end effector of the robot. These poses 
        # are used to draw the markers in the simulation
        self.debug_robot_ee_pose_w = torch.tensor([0,0,0, 1,0,0,0]).to(self.device).repeat(self.num_envs, 1)
        self.debug_target_pose_w = torch.tensor([0,0,0, 1,0,0,0]).to(self.device).repeat(self.num_envs, 1)
        self.debug_interm_pose_w = torch.tensor([0,0,0, 1,0,0,0]).to(self.device).repeat(self.num_envs, 1)
        self.debug_end_pose_w = torch.tensor([0,0,0, 1,0,0,0]).to(self.device).repeat(self.num_envs, 1).float()

        # Poses for the object
        self.target_pose_r =  torch.tensor([0.0 ,0.0 ,0.0, 1.0 ,0.0 ,0.0 ,0.0]).to(self.device).repeat(self.num_envs, 1).float()
        self.target_pose_r_group =  torch.zeros((self.num_envs, cfg.size_group)).to(self.device).float()
        self.target_pose_r_lie = torch.zeros((self.num_envs, cfg.size)).to(self.device).float()

        self.interm_target_pose_r = copy.deepcopy(self.target_pose_r)
        self.interm_target_pose_r_group = copy.deepcopy(self.target_pose_r_group)
        self.interm_target_pose_r_lie = copy.deepcopy(self.target_pose_r_lie)

        self.object_pose_r = copy.deepcopy(self.target_pose_r)
        self.object_pose_r_group = copy.deepcopy(self.target_pose_r_group)
        self.object_pose_r_lie = copy.deepcopy(self.target_pose_r_lie)


        # Lie poses
        self.robot_rot_ee_pose_r_lie_rel = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()
        self.interm_robot_rot_ee_pose_r_lie_rel = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()
        self.end_robot_rot_ee_pose_r_lie_rel = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()
        
        self.teacher_input = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()
        
        self.robot_rot_ee_pose_r_lie = torch.zeros((self.num_envs, self.cfg.size)).to(self.device).float()

        # Robot root poses
        self.robot_root_pose_w = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.root_state_w[:, 0:7]
        
        # Hand poses
        self.hand_joints_pos = torch.zeros((self.num_envs, len(self.cfg.hand_joints[self.cfg.robot]))).float().to(self.device)
        self.hand_pose = torch.zeros((self.num_envs)).float().to(self.device)

        # Indexes for: robot joints, hand joints, all joints
        self._robot_joints_idx = self.scene.articulations[self.cfg.keys[self.cfg.robot]].find_joints(self.cfg.joints[self.cfg.robot])[0]
        self._hand_joints_idx = self.scene.articulations[self.cfg.keys[self.cfg.robot]].find_joints(self.cfg.hand_joints[self.cfg.robot])[0]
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
       

        # Default joint poses of both robots
        self.default_joint_pos = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.default_joint_pos
        self.default_vel = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.default_joint_vel

        # List of joint actions
        self.actions = copy.deepcopy(self.default_joint_pos)

        # Poses obtained at reset
        self.reset_robot_poses_r = torch.zeros((self.num_envs, 7)).to(self.device) 

        # Update configuration class
        self.cfg = update_cfg(cfg = cfg, num_envs = self.num_envs, device = self.device)

        # Obtain the number of contact sensors per environment
        self.num_contacts = 0
        for __ in self.cfg.contact_sensors_dict:
            self.num_contacts += 1

        # Variable to store contacts between prims
        self.contacts = torch.empty(self.num_envs, self.num_contacts).fill_(False).to(self.device)

        # Obtain the ranges in which sample reset poses
        self.ee_pose_ranges = torch.tensor([[ [(i + cfg.apply_range[idx]*inc[0]), (i + cfg.apply_range[idx]*inc[1])] for i, inc in zip(poses, cfg.ee_pose_incs)] for idx, poses in enumerate(cfg.ee_init_pose)]).to(self.device)
        self.target_pose_ranges = torch.tensor([[ [(i + cfg.apply_range_tgt*inc[0]), (i + cfg.apply_range_tgt*inc[1])] for i, inc in zip(poses, cfg.target_poses_incs)] for poses in cfg.target_pose]).to(self.device)
        self.target_pose_ranges2 = torch.tensor([[ [(i + cfg.apply_range_tgt*inc[0]), (i + cfg.apply_range_tgt*inc[1])] for i, inc in zip(poses, cfg.target_poses_incs2)] for poses in cfg.target_pose_2]).to(self.device)
        
        # Displacement in the end effector of the robot
        self.z_displ = torch.tensor([0.0, 0.0, -0.21]).to(self.device).repeat(self.num_envs, 1)

        # Previous distance
        self.prev_dist = torch.tensor(torch.inf).repeat(self.num_envs).to(self.device)

        # Target reached flag
        self.interm_reached = torch.zeros(self.num_envs).to(self.device).bool()
        self.target_reached = torch.zeros(self.num_envs).to(self.device).bool()
        self.grasp_reached = torch.zeros(self.num_envs).to(self.device).bool()
        self.end_reached = torch.zeros(self.num_envs).to(self.device).bool()
        self.end2_reached = torch.zeros(self.num_envs).to(self.device).bool()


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
        self.normalize = normalizes[cfg.representation]                         # Normalization function
        self.identities = identities[cfg.representation]
        self.identity = torch.tensor(identities[cfg.representation]).repeat(self.num_envs, 1).to(self.device).float()   
        
        # Identity of the poses
        self.pose_group_r = torch.tensor(self.identities).to(self.device).repeat(self.num_envs, 1).float()
        self.target_pose_r_group2 = torch.tensor(self.identities).to(self.device).repeat(self.num_envs, 1).float()
        self.target_pose_r_group = torch.tensor(self.identities).to(self.device).repeat(self.num_envs, 1).float()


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








        self.end_target_pose_r = torch.tensor([[-0.4308,  0.1459,  0.4802,  0.1308, -0.4781, -0.8669, -0.0536]], device=self.device).repeat(self.num_envs, 1)
        self.end_target_pose_r_group = self.convert_to_group(self.end_target_pose_r[:, :3], self.end_target_pose_r[:, 3:])
        self.end_target_pose_r_lie = self.log(self.end_target_pose_r_group)

        # For v5.0.0
        teacher_path = "/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/manager_based/aurova_reinforcement_learning/rl_manipulation/train/logs/sb3/Isaac-RL-Manipulation-Direct-reach-v0"
        # teacher_path = "/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/manager_based/aurova_reinforcement_learning/rl_manipulation/train/logs/"


        # Pretrained model
        self.teacher_model = PPO.load(os.path.join(teacher_path, self.cfg.path_to_pretrained))
        self.teacher_model.policy.eval()

        self.student_action = self.actions.clone()
        self.teacher_action = self.actions.clone()

        self.g_action = torch.zeros((self.num_envs)).to(self.device)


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

        # Correct collision sensors 
        self.cfg = update_collisions(self.cfg, num_envs = self.num_envs)
        for idx, sensor_cfg in self.cfg.contact_sensors_dict.items():
            self.scene.sensors[idx] = ContactSensor(sensor_cfg)

        # Add object
        self.scene.rigid_objects["object"] = RigidObject(self.cfg.object_cfg)

        # Add extras (markers, ...)
        self.scene.extras["markers"] = VisualizationMarkers(self.cfg.marker_cfg)

        # Add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)


    # Method to preprocess the actions so they have a proper format
    def _preprocess_actions(self, actions: torch.Tensor, gripper = True, aux=False) -> torch.Tensor:
        '''
        In:
            - actions - torch.Tensor (N, m): incremental actions in the Lie algebra

        Out:
            - actions - torch.Tensor: preprocessed actions.
        '''

        # Clamp actions
        # Clamp actions
        # if not gripper:
        if aux:
            actions[:, :3] = torch.clamp(actions[:, :3], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])
            actions[:, 3:] = torch.clamp(actions[:, 3:], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])

            return actions
        
        if self.cfg.representation == self.cfg.MAT and (self.cfg.mapping == 0 or self.cfg.mapping == 2):
            actions[:, :3] = torch.clamp(actions[:, :3], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])
            actions[:, 4:7] = torch.clamp(actions[:, 4:7], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])
            actions[:, 8:11] = torch.clamp(actions[:, 8:11], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])

            actions[:, 3] = torch.clamp(actions[:,3], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])
            actions[:, 7] = torch.clamp(actions[:, 7], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])
            actions[:, 11] = torch.clamp(actions[:, 11], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])
            
       


        else:
            actions[:, :3] = torch.clamp(actions[:, :3], -self.cfg.action_scaling[0], self.cfg.action_scaling[0])
            
            if gripper:
                actions[:, 3:-1] = torch.clamp(actions[:, 3:-1], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])
                actions[:, -1] = torch.clamp(actions[:, -1], -self.cfg.grip_scaling, self.cfg.grip_scaling)

            else:
                actions[:, 3:] = torch.clamp(actions[:, 3:], -self.cfg.action_scaling[1], self.cfg.action_scaling[1])

        return actions
    
    
    # Obtain the end effector pose of the robot in the base frame
    def _get_ee_pose(self):
        '''
        In: 
            - idx - int(0,1): index of the robot.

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
            - actions - torch.tensor(N, 6+1): the increment to be performed to the actual pose in the Lie algebra.

        Out:
            - None
        '''

        # Separate the robot action from the gripper action        
        grip_action = actions[:, -1]
        self.g_action = grip_action.squeeze(-1)
        actions = self.teacher_action
        # actions = actions[:, :-1].clone()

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
        action_pose = self.exp_dist(actions, so3=True, compensate=False)

        # action_pose.view(-1,4,4)[:, :3, 3] /= 2.5
        
        pose_lab = self.convert_to_Lab(self.pose_group_r)
        action_pose = self.mul_operator_dist(self.to_group_dist(t = pose_lab[:, :3], r = pose_lab[:, 3:]), action_pose)
        action_pose = self.normalize_dist(action_pose)
        action_pose_lab = self.convert_to_Lab_dist(action_pose)

        # COMENTADO 5
        # actions = self.exp(actions)
        # actions = self._preprocess_actions(actions, gripper=False)
        # actions += self.identity

        # action_pose = self.normalize(actions)
        # action_pose = self.mul_operator(self.pose_group_r, action_pose)
        # action_pose = self.normalize(action_pose)
        # action_pose_lab = self.convert_to_Lab(action_pose)
        

        # Set the command for the IKDifferentialController
        self.controller.set_command(action_pose_lab)
                
        # Obtains the poses
        ee_pos_r, ee_quat_r, jacobian, joint_pos = self._get_ee_pose()
        
        # Get the actions for the robot. Concatenates:
        #   - the joint coordinates for the action computed by the IKDifferentialController and
        #   - the joint coordinates for the hand.
        self.actions[:, :6] = self.controller.compute(ee_pos_r, ee_quat_r, jacobian, joint_pos)
        


        # --- Update gripper position ---
        actual_gripper_pos = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.joint_pos[:, self._hand_joints_idx]
        
        move_hand = ((self.hand_pose*140) < 85.0).unsqueeze(-1)

        self.actions[:, 6:] = 100*move_hand * grip_action.unsqueeze(-1) * self.cfg.moving_joints_gripper
        self.actions[:, 8:11] += actual_gripper_pos[:, 2:5]


    # Method called before executing control actions on the simulation --> Overrides method of DirecRLEnv
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        '''
        In: 
            - actions - torch.tensor(N, 6+1): actions to apply to the environment.

        Out:
            - None
        '''
        
        # Obtain theacher action
        obs = copy.deepcopy(self.teacher_input)
        obs[:, :3] /= 1.64       # TQ norel 0.851 # DQ+ norel # 1.0   # T+so3 norel: 3.2  # MAT norel: 3.127 # DQ norel: 2.42  # T+Q: 0.43 # DQ: 1.0 , T+SO3: 1.57 MATNEW: 1.64 # DQ+: 0.74
        obs[:, 3:6] /= 0.43      # TQ norel 1.0   # DQ+ norel # 0.364 # T+so3 norel: 0.83 # MAT norel: 1.317 # DQ norel: 1.47  # T+Q: 1.0  # DQ:  1.0, T+SO3: 0.4 MATNEW: 0.43 # DQ+: 0.24
        # obs = obs[:, :9].view(-1, 3, 3)
        # obs[:, :, -1] /= 0.768
        # obs = obs.view(-1, 9)
                
        self.teacher_action = torch.tensor(self.teacher_model.predict(obs.cpu().numpy(), deterministic = True)[0]).to(self.device)
        self.teacher_action = self._preprocess_actions(self.teacher_action, gripper = False, aux=True)
        
        # Preprocessing actions
        actions = self._preprocess_actions(actions, aux=True)
        self.student_action = actions[:, :-1].clone()
        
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
        
        # Obtains a tensor of indices (a tensor containing tensors from 0 to the number of markers)
        marker_indices = torch.arange(self.scene.extras["markers"].num_prototypes).repeat(self.num_envs)

        # Updates poses in simulation
        self.scene.extras["markers"].visualize(translations = torch.cat((
                                                                         self.debug_robot_ee_pose_w[:, :3],
                                                                         self.debug_target_pose_w[:, :3],
                                                                         self.debug_end_pose_w[:, :3],
                                                                         self.debug_interm_pose_w[:, :3])), 
                                                orientations = torch.cat((
                                                                          self.debug_robot_ee_pose_w[:, 3:], 
                                                                          self.debug_target_pose_w[:, 3:],
                                                                          self.debug_end_pose_w[:, 3:],
                                                                          self.debug_interm_pose_w[:, 3:]),), 
                                                marker_indices=marker_indices)


    # Method to filter collisions according to the force matrix
    def filter_collisions(self):
        '''
        In:
            - None
        
        Out:
            - None
        '''

        # Loop through all the contact sensors configuration for the indexes
        for idx, (key, __) in enumerate(self.cfg.contact_sensors_dict.items()):

            # Obtain the matrix -> reshape it -> sum the last two dimensions -> 
            #    -> if the value is greater than 0, there is force so  there is contact
            self.contacts[:, idx] = torch.abs(self.scene.sensors[key].data.force_matrix_w).view(self.num_envs, -1, 3).sum(dim = (1,2), keepdim = True).squeeze((-2, -1)) > 0.0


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

        # Obtain the pose of the end effector in the robot's root frame
        robot_rot_ee_pos_r, robot_rot_ee_quat_r = subtract_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                                            t02 = self.debug_robot_ee_pose_w[:, :3], q02 = self.debug_robot_ee_pose_w[:, 3:])

        # Fix double cover
        neg_idx = robot_rot_ee_quat_r[:, 0] < 0.0
        robot_rot_ee_quat_r[neg_idx] *= -1


        # Build the group object
        self.pose_group_r = self.convert_to_group(robot_rot_ee_pos_r, robot_rot_ee_quat_r)

        # Debug robot poses
        robot_pos_rot_w, robot_rot_rot_w  = combine_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                                        t12 = robot_rot_ee_pos_r,            q12 = robot_rot_ee_quat_r)

        self.debug_robot_ee_pose_w  = torch.cat((robot_pos_rot_w, robot_rot_rot_w), dim = -1)




        
        # --- Target pose ---
        # Obtain the pose for the target in the world frame
        tgt_pose_w = self.scene.rigid_objects["object"].data.body_state_w[:, :, :7].squeeze(-2)

        grasp_point_obj_pos_r, grasp_point_obj_quat_r = subtract_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                                                  t02 = tgt_pose_w[:, :3], q02 = tgt_pose_w[:, 3:])
        
        # Displace the target point so it is on top of the object
        grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot = combine_frame_transforms(t01 = grasp_point_obj_pos_r, q01 = grasp_point_obj_quat_r,
                                                                                         t12 = self.z_displ, q12 = self.cfg.rot_45_z_pos_quat)

        # Fix double cover
        neg_idx = grasp_point_obj_quat_r_rot[:, 0] < 0.0
        grasp_point_obj_quat_r_rot[neg_idx] *= -1


        _, grasp_point_obj_quat_r_rot_180 = combine_frame_transforms(t01 = grasp_point_obj_pos_r, q01 = grasp_point_obj_quat_r,
                                                                     t12 = torch.zeros_like(self.z_displ), q12 = self.cfg.rot_180_z_pos_quat)


        # Target pose to the Lie Algebra
        self.target_pose_r_180 = torch.cat((grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot_180), dim = -1)
        self.target_pose_r_group_180 = self.convert_to_group(grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot_180)
        self.target_pose_r_lie_180 = self.log(self.target_pose_r_group_180)

        self.target_pose_r = torch.cat((grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot), dim = -1)
        self.target_pose_r_group = self.convert_to_group(grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot)
        self.target_pose_r_lie = self.log(self.target_pose_r_group)

        # Debug object poses
        tgt_pos_rot_w, tgt_rot_rot_w  = combine_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                                 t12 = grasp_point_obj_pos_r_rot, q12 = grasp_point_obj_quat_r_rot)
    
        self.debug_target_pose_w = torch.cat((tgt_pos_rot_w, tgt_rot_rot_w), dim = -1)


        dist = self.compute_distance(self.pose_group_r, self.target_pose_r, self.convert_to_Lab, self.to_group_dist,
                                     self.dist_function, self.log_dist, self.diff_operator)

        dist_180 = self.compute_distance(self.pose_group_r, self.target_pose_r_180, self.convert_to_Lab, self.to_group_dist,
                                         self.dist_function, self.log_dist, self.diff_operator)


        flag = (dist < dist_180).unsqueeze(-1)

        self.target_pose_r = self.target_pose_r * flag + torch.logical_not(flag) * self.target_pose_r_180
        self.target_pose_r_group = self.target_pose_r_group * flag + torch.logical_not(flag) * self.target_pose_r_group_180
        self.target_pose_r_lie = self.target_pose_r_lie * flag + torch.logical_not(flag) * self.target_pose_r_lie_180


        # --- Intermediate poses ---
        # Builds the intermediate pose
        self.interm_target_pose_r = self.target_pose_r.clone()
        self.interm_target_pose_r[:, 2] += 0.2

        # Transform to the group and its Lie Algebra
        self.interm_target_pose_r_group = self.convert_to_group(self.interm_target_pose_r[:, :3], self.interm_target_pose_r[:, 3:])
        self.interm_target_pose_r_lie = self.log(self.interm_target_pose_r_group)

        # Debug robot poses
        interm_pos_rot_w, interm_rot_rot_w  = combine_frame_transforms(t01 = self.robot_root_pose_w[:, :3],    q01 = self.robot_root_pose_w[:, 3:],
                                                                       t12 = self.interm_target_pose_r[:, :3], q12 = self.interm_target_pose_r[:, 3:])
        
        self.debug_interm_pose_w  = torch.cat((interm_pos_rot_w, interm_rot_rot_w), dim = -1)


        # --- Lie observations --- 
        # Transform to the Lie algebra leveraging symmetry
        self.robot_rot_ee_pose_r_lie = self.log(self.pose_group_r)
        diff = self.diff_operator(self.target_pose_r_group, self.pose_group_r)
        self.robot_rot_ee_pose_r_lie_rel = self.log(diff)

        diff_interm = self.diff_operator(self.interm_target_pose_r_group, self.pose_group_r)
        self.interm_robot_rot_ee_pose_r_lie_rel = self.log(diff_interm)

        diff_end = self.diff_operator(self.end_target_pose_r_group, self.pose_group_r)
        self.end_robot_rot_ee_pose_r_lie_rel = self.log(diff_end)


        pose_group_se3 = self.to_group_dist(robot_rot_ee_pos_r, robot_rot_ee_quat_r)
        target_group_se3 = self.to_group_dist(self.target_pose_r[:, :3], self.target_pose_r[:, 3:])
        interm_group_se3 = self.to_group_dist(self.interm_target_pose_r[:, :3], self.interm_target_pose_r[:, 3:])
        end_group_se3 = self.to_group_dist(self.end_target_pose_r[:, :3], self.end_target_pose_r[:, 3:])

        # Transform to the Lie algebra
        diff = self.diff_operator_dist(target_group_se3, pose_group_se3)
        self.robot_rot_ee_pose_r_lie_rel2 = self.log_dist(diff, so3 = False)

        diff_interm = self.diff_operator_dist(interm_group_se3, pose_group_se3)
        self.interm_robot_rot_ee_pose_r_lie_rel2 = self.log_dist(diff_interm, so3 = False)

        diff_end = self.diff_operator_dist(end_group_se3, pose_group_se3)
        self.end_robot_rot_ee_pose_r_lie_rel2 = self.log_dist(diff_end, so3 = False) 



        # Select teacher input according to the phase
        self.teacher_input = self.interm_robot_rot_ee_pose_r_lie_rel2 * torch.logical_not(self.interm_reached).unsqueeze(-1) + \
                             self.robot_rot_ee_pose_r_lie_rel2 * torch.logical_and(self.interm_reached.unsqueeze(-1), torch.logical_not(self.grasp_reached).unsqueeze(-1)) + \
                             self.end_robot_rot_ee_pose_r_lie_rel2 * self.grasp_reached.unsqueeze(-1)
        


        # Hand observations
        self.hand_joints_pos = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.joint_pos[:, self._hand_joints_idx]
        self.hand_pose = torch.round(self.hand_joints_pos[:, 2] / self.cfg.m[0], decimals = 0) / 140.0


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

        # Obtain boolean values for collisions
        self.filter_collisions()

        # In case it is necessary to use a different representation from the teacher
        lab_rob = self.convert_to_Lab(self.exp(self.robot_rot_ee_pose_r_lie))
        so3_rob = dq_from_tr(lab_rob[:, :3], lab_rob[:, 3:])
        log_rob = log_stereo(so3_rob) #, so3 = False)

        lab_tgt = self.convert_to_Lab(self.exp(self.target_pose_r_lie))
        so3_tgt = dq_from_tr(lab_tgt[:, :3], lab_tgt[:, 3:])
        log_tgt = log_stereo(so3_tgt) #, so3 = False)

        lab_end = self.convert_to_Lab(self.exp(self.end_target_pose_r_lie))
        so3_end = dq_from_tr(lab_end[:, :3], lab_end[:, 3:])
        log_end = log_stereo(so3_end) #, so3 = False)


        # diff = mat_diff(so3_tgt, so3_rob)
        # robot_rel = log_gram_se3(diff)# , so3 = False)

        # diff_end = mat_diff(so3_end, so3_rob)
        # end_rel = log_gram_se3(diff_end)# , so3 = False)
        
        obs = torch.cat((self.robot_rot_ee_pose_r_lie_rel,
                         self.end_robot_rot_ee_pose_r_lie_rel), dim = -1)

        # obs[:, :3]  /= 1.64      # TQ norel 0.851 # DQ+ norel # 1.0   # T+so3 norel: 3.2  # MAT norel: 3.127 # DQ norel: 2.42  # T+Q: 0.43 # DQ: 1.0 , T+SO3: 1.57 MATNEW: 1.64 # DQ+: 0.74
        # obs[:, 3:6] /= 0.43     # TQ norel 1.0   # DQ+ norel # 0.364 # T+so3 norel: 0.83 # MAT norel: 1.317 # DQ norel: 1.47  # T+Q: 1.0  # DQ:  1.0, T+SO3: 0.4 MATNEW: 0.43 # DQ+: 0.24

        # obs[:, 6:9]  /= 1.64      # TQ norel 0.851 # DQ+ norel # 1.0   # T+so3 norel: 3.2  # MAT norel: 3.127 # DQ norel: 2.42  # T+Q: 0.43 # DQ: 1.0 , T+SO3: 1.57 MATNEW: 1.64 # DQ+: 0.74
        # obs[:, 9:] /= 0.43     # TQ norel 1.0   # DQ+ norel # 0.364 # T+so3 norel: 0.83 # MAT norel: 1.317 # DQ norel: 1.47  # T+Q: 1.0  # DQ:  1.0, T+SO3: 0.4 MATNEW: 0.43 # DQ+: 0.24


        obs1 = obs[:, :9].view(-1, 3, 3)
        obs1[:, :, -1] /= 0.768
        obs1 = obs1.view(-1, 9)

        obs2 = obs[:, 9:].view(-1, 3, 3)
        obs2[:, :, -1] /= 0.768
        obs2 = obs2.view(-1, 9)

        obs = torch.cat((obs1, obs2), dim = -1)
                

        # Builds the dictionary
        observations = {"policy": obs}
        
        # Updates markers
        if self.cfg.debug_markers:
            self.update_markers()

        return observations


    def compute_distance(self, pose_group, target_lab, convert_lab, convert_group, dist, log, diff):
        pose_lab = convert_lab(pose_group)
        
        pose_se3 = convert_group(t = pose_lab[:, :3], r = pose_lab[:, 3:])
        tgt_se3  = convert_group(t = target_lab[:, :3], r = target_lab[:, 3:])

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

        return dist(pose_se3, tgt_se3, log, diff)

    # Computes the reward of the transition --> Overrides method of DirectRLEnv
    def _get_rewards(self) -> torch.Tensor:
        '''
        In:
            - None

        Out:
            - compute_rewards() - torch.tensor(N,1): reward for each environment.
        '''  


        # ---- Distance computation ----
        if not self.cfg.se3_dist:
            dist = self.dist_function(self.pose_group_r, self.target_pose_r_group, self.log, self.diff_operator)
            interm_dist = self.dist_function(self.pose_group_r, self.interm_target_pose_r_group, self.log, self.diff_operator)    
            end_dist = self.dist_function(self.pose_group_r, self.end_target_pose_r_group, self.log, self.diff_operator)    
                                                                              
        else:
            
            dist = self.compute_distance(self.pose_group_r, self.target_pose_r, self.convert_to_Lab, self.to_group_dist,
                                         self.dist_function, self.log_dist, self.diff_operator)
            
            interm_dist = self.compute_distance(self.pose_group_r, self.interm_target_pose_r, self.convert_to_Lab, self.to_group_dist,
                                                     self.dist_function, self.log_dist, self.diff_operator)
            
            end_dist = self.compute_distance(self.pose_group_r, self.end_target_pose_r, self.convert_to_Lab, self.to_group_dist,
                                                     self.dist_function, self.log_dist, self.diff_operator)            
        
        
        # --- Contacts ---
        contacts_w = (self.contacts * self.cfg.contact_matrix).sum(-1)
        is_contact = contacts_w > 1.2

        # Action difference between teacher and student
        # diff_actions = (2*(self.teacher_action == self.student_action) - 1).sum(-1) / 6  

        # Target reached flag
        self.interm_reached = torch.logical_or(interm_dist < self.cfg.interm_distance_thres, self.interm_reached)
        self.target_reached = torch.logical_and(torch.logical_or(torch.logical_and(dist < self.cfg.distance_thres, self.hand_pose < 0.17), self.target_reached), self.interm_reached)
        self.grasp_reached = torch.logical_and(self.target_reached, is_contact)
        self.end_reached = torch.logical_or(torch.logical_and(torch.logical_and(self.target_reached, self.hand_pose > 0.3), end_dist < self.cfg.interm_distance_thres), self.end_reached)
        self.end2_reached = torch.logical_and(self.end_reached, self.hand_pose < 0.15)


        # ---- Distance reward ----
        # Reward for each phase
        reward = (torch.logical_not(self.target_reached) * (self.g_action < 0.0)).float()        
        reward += (torch.logical_and(self.target_reached, torch.logical_not(self.end_reached)) * (self.g_action > 0.0)).float()
        reward += contacts_w * self.target_reached * torch.logical_not(self.end_reached)
        reward += (self.end_reached * (self.g_action < 0.0)).float()
        reward += (self.end2_reached * self.cfg.bonus_tgt_reached).float()

        # reward += diff_actions

        # Negative reward if the phase fails
        reward[reward == 0.0] = 0.1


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
        terminated = torch.logical_or(time_out, self.end2_reached)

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


    def reset_target(self, env_ids, targets, ranges):
        '''
        In:
            - env_ids - torch.tensor(m): IDs for the 'm' environments that need to be resetted.
            - targets - torch.tensor(N, ...): the target pose of the object.
            - ranges - torch.tensor(N, 2, 6): the top and bottom ranges accepatble for the new target.
        
        Out:
            - target_pose_r - torch.tensor(N, 7): new target pose as Translation+Quaternion.
            - target_pose_r_group - torch.tensor(N, ...): new target pose in the group.
            - target_pose_r_lie - torch.tensor(N,6): new target pose in the Lie Algebra.
        '''

        # Clone to get the shape
        target_pose_r = targets[0].clone()
        target_pose_r_group = targets[1].clone()
        target_pose_r_lie = targets[2].clone()

        # Randomize
        target_init_pose = sample_uniform(
            ranges[0, :, 0],
            ranges[0, :, 1],
            [self.num_envs, ranges[0, :, 0].shape[0]],
            self.device,
        )

        # Transforms Euler to quaternion
        quat = quat_from_euler_xyz(roll = target_init_pose[:, 3],
                                    pitch = target_init_pose[:, 4],
                                    yaw = target_init_pose[:, 5])
        
        # Builds the new initial pose for the target
        target_pose_r[env_ids] = torch.cat((target_init_pose[:, :3], quat), dim = -1)[env_ids].float()
        target_pose_r_group[env_ids] = self.convert_to_group(target_init_pose[:, :3], quat)[env_ids]
        target_pose_r_lie[env_ids] = self.log(self.target_pose_r_group)[env_ids]

        return target_pose_r, target_pose_r_group, target_pose_r_lie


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

        # Reset the count
        self.count = 0

        # --- Reset the robot ---
        # Reset the robot first to the default joint position so the IK is easier to compute afterwards
        self.reset_robot(env_ids = env_ids)

        # Reset the robot to a random Euclidean position
        self.reset_robot_ee(env_ids = env_ids)
        

        self.pose_group_r[env_ids] = self.convert_to_group(self.reset_robot_poses_r[:, :3], self.reset_robot_poses_r[:, 3:])[env_ids]
        self.robot_rot_ee_pose_r_lie[env_ids] = self.log(self.pose_group_r)[env_ids]

        # self.obs_seq_vel_lie[env_ids] = torch.zeros((self.num_envs, self.cfg.seq_len, 6)).to(self.device).float()[env_ids]

        # --- Reset controller ---
        self.controller.reset()
        
        # --- Reset target ---
        # Samples the new initial pose for the object
        self.target_pose_r, self.target_pose_r_group, self.target_pose_r_lie = self.reset_target(env_ids = env_ids,
                                                                                                 targets=(self.target_pose_r, 
                                                                                                          self.target_pose_r_group, 
                                                                                                          self.target_pose_r_lie),
                                                                                                 ranges = self.target_pose_ranges)

        # Samples the initial pose for the end target
        self.end_target_pose_r, self.end_target_pose_r_group, self.end_target_pose_r_lie = self.reset_target(env_ids = env_ids,
                                                                                                             targets=(self.end_target_pose_r, 
                                                                                                                      self.end_target_pose_r_group, 
                                                                                                                      self.end_target_pose_r_lie),
                                                                                                             ranges = self.target_pose_ranges2)
        
        end_target_pos_w, end_target_quat_w =  combine_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                                        t12 = self.end_target_pose_r[:, :3], q12 = self.end_target_pose_r[:, 3:])
        self.debug_end_pose_w[env_ids] = torch.cat((end_target_pos_w, end_target_quat_w), dim = -1)[env_ids]
        
        

        grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot = combine_frame_transforms(t01 = self.target_pose_r[:, :3], q01 = self.target_pose_r[:, 3:],
                                                                                         t12 = 0*self.z_displ.to(self.device), q12 = self.cfg.rot_45_z_pos_quat)
        

        target_pose_r = torch.cat((grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot), dim = -1)
        target_pose_r_group = self.convert_to_group(grasp_point_obj_pos_r_rot, grasp_point_obj_quat_r_rot)
        target_pose_r_lie = self.log(target_pose_r_group)

        obs_rel = self.diff_operator(target_pose_r_group, self.pose_group_r)

        self.robot_rot_ee_pose_r_lie_rel = self.log(obs_rel)

        self.target_pose_r[env_ids] = target_pose_r[env_ids]
        self.target_pose_r_group[env_ids] = target_pose_r_group[env_ids]
        self.target_pose_r_lie[env_ids] = target_pose_r_lie[env_ids]


        self.interm_target_pose_r[env_ids] = self.target_pose_r[env_ids]
        self.interm_target_pose_r[env_ids, 2] += 0.3

        self.interm_target_pose_r_group[env_ids] = self.convert_to_group(self.interm_target_pose_r[:, :3], self.interm_target_pose_r[:, 3:])[env_ids]
        self.interm_target_pose_r_lie[env_ids] = self.log(self.interm_target_pose_r_group)[env_ids]

        
        # Target to worlds frame in order to spawn the object
        tgt_pos_w, tgt_quat_w = combine_frame_transforms(t01 = self.robot_root_pose_w[:, :3], q01 = self.robot_root_pose_w[:, 3:],
                                                         t12 = self.target_pose_r[:, :3], q12 = self.target_pose_r[:, 3:])


        # Writes the new object position to the simulation
        self.scene.rigid_objects["object"].write_root_pose_to_sim(root_pose = torch.cat((tgt_pos_w, 
                                                                                         tgt_quat_w), dim = -1)[env_ids], env_ids = env_ids)
        self.scene.rigid_objects["object"].write_root_velocity_to_sim(root_velocity = torch.zeros((self.num_envs, 6), device=self.device)[env_ids], env_ids = env_ids)


        # Relative poses
        obs_rel = self.diff_operator(self.target_pose_r_group, self.pose_group_r)
        self.robot_rot_ee_pose_r_lie_rel[env_ids] = self.log(obs_rel)[env_ids]

        # --- Reset flag previous values ---
        # Reset previous distances
        self.prev_dist[env_ids] = torch.tensor(torch.inf).repeat(self.num_envs).to(self.device)[env_ids]
        self.target_reached[env_ids] = torch.zeros(self.num_envs).bool().to(self.device)[env_ids]        
        self.interm_reached[env_ids] = torch.zeros(self.num_envs).bool().to(self.device)[env_ids]
        self.grasp_reached[env_ids] = torch.zeros(self.num_envs).bool().to(self.device)[env_ids]
        self.end_reached[env_ids] = torch.zeros(self.num_envs).bool().to(self.device)[env_ids]
        self.end2_reached[env_ids] = torch.zeros(self.num_envs).bool().to(self.device)[env_ids]

        
        self.contacts[env_ids] = torch.empty(self.num_envs, self.num_contacts).fill_(False).to(self.device)[env_ids]

        # Updates the poses 
        self.update_new_poses()  

        # Reset teacher input
        # self.teacher_input[env_ids] = self.interm_robot_rot_ee_pose_r_lie_rel[env_ids]




        # --- IN CASE AN ADVANCE RESET IS DESIRED (RESETTING TO AN INTERMEDIATE POSE) ---
        # advance_reset = env_ids[torch.rand(env_ids.shape[0]) > 0.5]


        # self.target_reached[advance_reset] = torch.ones(self.num_envs).bool().to(self.device)[advance_reset]        
        # self.interm_reached[advance_reset] = torch.ones(self.num_envs).bool().to(self.device)[advance_reset]
        # self.teacher_input[advance_reset] = self.robot_rot_ee_pose_r_lie_rel[advance_reset]

        
        # advance_reset_pose = self.target_pose_r
        # advance_reset_pose[:, 2] += 0.01 
        # # Set the command for the IKDifferentialController
        # self.controller.set_command(advance_reset_pose)
                
        # # Obtains the poses
        # ee_pos_r, ee_quat_r, jacobian, joint_pos = self._get_ee_pose()
        
        # # Obtains the joint positions to reset. Concatenates:
        # #   - the joint coordinates for the action computed by the IKDifferentialController and
        # #   - the joint coordinates for the hand.
        # joint_pos = torch.cat((self.controller.compute(ee_pos_r, ee_quat_r, jacobian, joint_pos), 
        #                        self.default_joint_pos[:, (6):]), 
        #                        dim=-1)[advance_reset] 
        
        # joint_vel = self.scene.articulations[self.cfg.keys[self.cfg.robot]].data.default_joint_vel[advance_reset]
        
        # # Writes the state to the simulation
        # self.scene.articulations[self.cfg.keys[self.cfg.robot]].write_joint_state_to_sim(joint_pos, joint_vel, None, advance_reset)

        # self.update_new_poses()  

