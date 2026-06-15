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

class TurtleBotPPOEnv(gym.Env):
    def __init__(self):
        super(TurtleBotPPOEnv, self).__init__()
        
        # 1. Initialize ROS node
        if rospy.get_name() == '/unnamed':
            rospy.init_node('ppo_env_node', anonymous=True)

        # 2. Action Space: [0: Forward, 1: Left, 2: Right]
        self.action_space = spaces.Discrete(3)

        # 3. Observation Space (Total 12 values):
        # - 10 LiDAR sectors (normalized 0 to 1)
        # - 1 Distance to Goal
        # - 1 Heading Error (angle to goal)
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(12,), 
            dtype=np.float32
        )

        # ROS Communication
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.scan_sub = rospy.Subscriber('/scan', LaserScan, self._scan_callback)
        self.odom_sub = rospy.Subscriber('/odom', Odometry, self._odom_callback)

        # Gazebo Services
        self.reset_world_proxy = rospy.ServiceProxy('/gazebo/reset_world', Empty)
        self.set_state_proxy = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
        self.unpause_proxy = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause_proxy = rospy.ServiceProxy('/gazebo/pause_physics', Empty)

        # Episode Settings
        self.max_steps = 500
        self.current_step = 0
        
        # Internal State Variables
        self.goal_x = 3.0 
        self.goal_y = 0.0
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.scan_data = None
        self.last_distance = 0.0

    def _odom_callback(self, msg):
        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y
        quaternion = (
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w)
        euler = tf.transformations.euler_from_quaternion(quaternion)
        self.robot_yaw = euler[2]

    def _scan_callback(self, msg):
        raw_ranges = np.array(msg.ranges)
        raw_ranges[raw_ranges == float('inf')] = 3.5
        raw_ranges[np.isnan(raw_ranges)] = 0
        sectors = np.array_split(raw_ranges, 10)
        self.scan_data = np.array([np.min(s) for s in sectors])

    def _get_goal_info(self):
        # Calculate distance to goal
        dist = np.hypot(self.goal_x - self.robot_x, self.goal_y - self.robot_y)
        
        # Calculate angle to goal
        skew_x = self.goal_x - self.robot_x
        skew_y = self.goal_y - self.robot_y
        desired_yaw = np.arctan2(skew_y, skew_x)
        
        # Heading error
        heading_error = desired_yaw - self.robot_yaw
        if heading_error > np.pi: heading_error -= 2 * np.pi
        elif heading_error < -np.pi: heading_error += 2 * np.pi
            
        return dist, heading_error

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # 1. Generate Random Start Position (-0.5 to 0.5) and Random Yaw
        rx = random.uniform(-0.8, 0.8)
        ry = random.uniform(-0.8, 0.8)
        ryaw = random.uniform(-np.pi, np.pi)
        
        # 2. Generate Random Goal Position (Between 2.5m and 3.5m away)
        self.goal_x = random.uniform(2.5, 3.5)
        self.goal_y = random.uniform(-1.2, 1.2)
        
        # 3. Teleport Robot using set_model_state
        rospy.wait_for_service('/gazebo/set_model_state')
        quat = tf.transformations.quaternion_from_euler(0, 0, ryaw)
        
        state_msg = ModelState()
        state_msg.model_name = 'turtlebot3_burger'
        state_msg.pose.position.x = rx
        state_msg.pose.position.y = ry
        state_msg.pose.position.z = 0.0
        state_msg.pose.orientation.x = quat[0]
        state_msg.pose.orientation.y = quat[1]
        state_msg.pose.orientation.z = quat[2]
        state_msg.pose.orientation.w = quat[3]
        
        try:
            self.set_state_proxy(state_msg)
        except rospy.ServiceException:
            print("set_model_state failed")

        # 4. Clear any existing momentum
        self.cmd_vel_pub.publish(Twist())

        # 5. Unpause physics and wait for sensors
        rospy.wait_for_service('/gazebo/unpause_physics')
        self.unpause_proxy()
        
        time.sleep(0.6) # Wall clock wait
        
        while self.scan_data is None:
            time.sleep(0.1)
            
        dist, heading = self._get_goal_info()
        self.last_distance = dist
        
        print(f"DEBUG: New Episode. Start:({rx:.1f},{ry:.1f}) Goal:({self.goal_x:.1f},{self.goal_y:.1f})")
        
        state = np.append(self.scan_data / 3.5, [dist, heading])
        return state.astype(np.float32), {}

    def step(self, action):
        self.current_step += 1
        
        # Map Action
        move_cmd = Twist()
        if action == 0:   # FORWARD
            move_cmd.linear.x = 0.2
            move_cmd.angular.z = 0.0
        elif action == 1: # LEFT
            move_cmd.linear.x = 0.1
            move_cmd.angular.z = 0.6
        elif action == 2: # RIGHT
            move_cmd.linear.x = 0.1
            move_cmd.angular.z = -0.6
        
        self.cmd_vel_pub.publish(move_cmd)
        
        try:
            rospy.sleep(0.1)
        except:
            pass 

        dist, heading = self._get_goal_info()
        terminated = False
        truncated = False
        
        # Reward: Distance Progress
        reward = (self.last_distance - dist) * 150 
        self.last_distance = dist

        # Reward: Goal Reached
        if dist < 0.3:
            reward = 250.0
            terminated = True
            print("--- SUCCESS: Goal Reached! ---")

        # Reward: Collision
        if np.min(self.scan_data) < 0.18:
            reward = -200.0
            terminated = True
            print("--- CRASH: Collision! ---")

        # Time Limit
        if self.current_step >= self.max_steps:
            truncated = True
            print("--- TIMEOUT ---")

        state = np.append(self.scan_data / 3.5, [dist, heading])
        return state.astype(np.float32), reward, terminated, truncated, {}

    def close(self):
        self.cmd_vel_pub.publish(Twist())
        rospy.signal_shutdown("Closing")