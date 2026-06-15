#!/usr/bin/env python3

import rospy
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState
from std_srvs.srv import Empty
import tf
import time
import random

class SwarmPPOEnv(gym.Env):
    def __init__(self, num_robots=4):
        super(SwarmPPOEnv, self).__init__()
        self.num_robots = num_robots
        
        if rospy.get_name() == '/unnamed':
            rospy.init_node('swarm_ppo_node', anonymous=True)

        # 1. Action Space: 4 robots, each has 3 discrete actions [Forward, Left, Right]
        # For multi-agent, we treat this as a single joint action space for the 'Trainer'
        self.action_space = spaces.MultiDiscrete([3] * num_robots)

        # 2. Observation Space: 18 features per robot (Total 72 for the trainer)
        # We flatten this for standard PPO or keep it (num_robots, 18) for MAPPO
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(num_robots * 18,), dtype=np.float32
        )

        # ROS Communication Setup
        self.pubs = [rospy.Publisher(f'/tb3_{i}/cmd_vel', Twist, queue_size=1) for i in range(num_robots)]
        self.scans = [None] * num_robots
        self.positions = [np.array([0.0, 0.0]) for _ in range(num_robots)]
        self.yaws = [0.0] * num_robots

        # Subscriptions
        for i in range(num_robots):
            rospy.Subscriber(f'/tb3_{i}/scan', LaserScan, self._scan_cb, i)
            rospy.Subscriber(f'/tb3_{i}/odom', Odometry, self._odom_cb, i)

        # Gazebo Proxies
        self.reset_world_proxy = rospy.ServiceProxy('/gazebo/reset_world', Empty)
        self.unpause_proxy = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause_proxy = rospy.ServiceProxy('/gazebo/pause_physics', Empty)

        # Define 4 different goals to prevent robots from crowding one spot
        self.goals = [
            np.array([3.0, 1.5]), 
            np.array([3.0, 0.5]), 
            np.array([3.0, -0.5]), 
            np.array([3.0, -1.5])
        ]
        
        self.max_steps = 600
        self.current_step = 0

    def _scan_cb(self, msg, robot_id):
        data = np.array(msg.ranges)
        data[data == float('inf')] = 3.5
        data[np.isnan(data)] = 0
        self.scans[robot_id] = [np.min(s) for s in np.array_split(data, 10)]

    def _odom_cb(self, msg, robot_id):
        self.positions[robot_id] = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        q = msg.pose.pose.orientation
        euler = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.yaws[robot_id] = euler[2]

    def _get_robot_obs(self, robot_id):
        """Build the 18-feature vector for a specific robot."""
        pos = self.positions[robot_id]
        yaw = self.yaws[robot_id]
        goal = self.goals[robot_id]
        
        # 1. Own Navigation (12 values)
        dist_to_goal = np.linalg.norm(goal - pos)
        angle_to_goal = np.arctan2(goal[1]-pos[1], goal[0]-pos[0]) - yaw
        # Normalize angle to [-pi, pi]
        angle_to_goal = (angle_to_goal + np.pi) % (2 * np.pi) - np.pi
        
        # 10 LiDAR + Dist + Heading
        obs = list(np.array(self.scans[robot_id]) / 3.5)
        obs.append(dist_to_goal / 5.0)
        obs.append(angle_to_goal / np.pi)
        
        # 2. Neighbor Information (6 values: Dist/Angle to the other 3 robots)
        for j in range(self.num_robots):
            if robot_id == j:
                continue
            rel_pos = self.positions[j] - pos
            dist_neigh = np.linalg.norm(rel_pos)
            angle_neigh = np.arctan2(rel_pos[1], rel_pos[0]) - yaw
            angle_neigh = (angle_neigh + np.pi) % (2 * np.pi) - np.pi
            
            obs.append(dist_neigh / 5.0)
            obs.append(angle_neigh / np.pi)
            
        return np.array(obs, dtype=np.float32)

    def step(self, actions):
        self.current_step += 1
        
        # 1. Apply actions to all 4 robots
        for i in range(self.num_robots):
            move = Twist()
            if actions[i] == 0:   # Forward
                move.linear.x = 0.2
            elif actions[i] == 1: # Left
                move.linear.x = 0.1
                move.angular.z = 0.5
            elif actions[i] == 2: # Right
                move.linear.x = 0.1
                move.angular.z = -0.5
            self.pubs[i].publish(move)

        try:
            rospy.sleep(0.1)
        except:
            pass

        # 2. Collect Observations and Individual Rewards
        individual_rewards = []
        dones = [False] * self.num_robots
        
        for i in range(self.num_robots):
            # Reward based on distance to goal
            dist = np.linalg.norm(self.goals[i] - self.positions[i])
            r = -dist * 0.1 # Constant pressure to reach goal
            
            # Collision penalty (Hitting walls or other robots)
            if np.min(self.scans[i]) < 0.20:
                r -= 150
                dones[i] = True
                
            # Goal reached reward
            if dist < 0.35:
                r += 200
                dones[i] = True
                
            individual_rewards.append(r)

        # 3. APPLY SHARED REWARD (Equation 2 from your paper)
        # Each agent shares its reward with its neighbors to encourage cooperation
        final_shared_rewards = []
        for i in range(self.num_robots):
            # Calculate the average reward of everyone else
            other_rewards = [individual_rewards[j] for j in range(self.num_robots) if i != j]
            avg_others = np.mean(other_rewards)
            
            # Weighted shared reward (0.5 weight as per paper logic)
            # Robot i = (its own success) + (0.5 * average success of teammates)
            shared_r = individual_rewards[i] + 0.5 * avg_others
            final_shared_rewards.append(shared_r)

        # 4. Final state processing
        all_obs = [self._get_robot_obs(i) for i in range(self.num_robots)]
        flattened_obs = np.concatenate(all_obs)
        
        # Episode ends if ANY robot crashes or reaches goal, or timeout
        terminated = any(dones)
        truncated = self.current_step >= self.max_steps
        
        # For standard PPO, we return the average shared reward
        total_reward = np.mean(final_shared_rewards)

        return flattened_obs, total_reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        self.current_step = 0
        rospy.wait_for_service('/gazebo/reset_world')
        self.reset_world_proxy()
        
        time.sleep(0.8) # Wait for Gazebo to settle
        
        # Ensure LiDAR is ready
        while None in self.scans:
            time.sleep(0.1)
            
        all_obs = [self._get_robot_obs(i) for i in range(self.num_robots)]
        return np.concatenate(all_obs), {}