import os
import torch
import torch.nn as nn
import numpy as np
import functools
from pettingzoo import ParallelEnv
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from gymnasium import spaces

# 1. REMOTE HEADLESS CONFIG
os.environ['SDL_VIDEODRIVER'] = 'dummy'

# ==========================================================
# 2. THE PRECISION ENVIRONMENT (Fixed for SuperSuit)
# ==========================================================
class SwarmPrecisionV6(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "expert_swarm_v6"}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode # FIX: Explicitly assign render_mode
        self.n_agents = 9
        self.bound, self.dt = 60, 0.1
        self.possible_agents = [f"agent_{i}" for i in range(self.n_agents)]
        self.agents = self.possible_agents[:]
        
        # Geometry setup
        size = 240
        v1, v2, v3 = np.array([0, -size/1.7]), np.array([-size/2, size/3.4]), np.array([size/2, size/3.4])
        self.d_offsets = []
        for i in range(3): self.d_offsets.append(v1 + (v2-v1)*(i/3)) 
        for i in range(3): self.d_offsets.append(v2 + (v3-v2)*(i/3)) 
        for i in range(3): self.d_offsets.append(v3 + (v1-v3)*(i/3)) 
        
        self._observation_spaces = {a: spaces.Box(low=-1, high=1, shape=(12,), dtype=np.float32) for a in self.possible_agents}
        self._action_spaces = {a: spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32) for a in self.possible_agents}
        self.state = {a: np.zeros(5) for a in self.possible_agents}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent): return self._observation_spaces[agent]
    @functools.lru_cache(maxsize=None)
    def action_space(self, agent): return self._action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        for a in self.agents:
            pos = np.array([400.0, 400.0]) + np.random.uniform(-150, 150, size=2)
            self.state[a] = np.array([pos[0], pos[1], np.random.uniform(0, 2*np.pi), 0.0, 0.0])
        return self._get_obs(), {a: {} for a in self.agents}

    def _get_obs(self):
        obs = {}
        for idx, a in enumerate(self.possible_agents):
            x, y, th, v, omega = self.state[a]
            target_w = np.array([400, 400]) + self.d_offsets[idx]
            rel_w = target_w - np.array([x, y])
            
            cos_th, sin_th = np.cos(th), np.sin(th)
            loc_x = (rel_w[0] * cos_th + rel_w[1] * sin_th) / 400.0
            loc_y = (-rel_w[0] * sin_th + rel_w[1] * cos_th) / 400.0
            
            nb_list = []
            for o in self.possible_agents:
                if a == o: continue
                nb_w = self.state[o][:2] - self.state[a][:2]
                nb_lx = (nb_w[0] * cos_th + nb_w[1] * sin_th) / 400.0
                nb_ly = (-nb_w[0] * sin_th + nb_w[1] * cos_th) / 400.0
                nb_list.append((np.linalg.norm(nb_w), nb_lx, nb_ly))
            nb_list.sort()
            top4 = []
            for i in range(4): top4.extend([nb_list[i][1], nb_list[i][2]])
            obs[a] = np.array([v/30.0, omega/4.0, loc_x, loc_y] + top4, dtype=np.float32)
        return obs

    def step(self, actions):
        raw_rewards = {}
        for idx, a in enumerate(self.possible_agents):
            act = actions.get(a, np.zeros(2))
            self.state[a][3] = np.clip(self.state[a][3] + act[0] * 1.0, -25, 25)
            self.state[a][4] = np.clip(self.state[a][4] + act[1] * 0.5, -3.0, 3.0)
            self.state[a][0] = np.clip(self.state[a][0] + self.state[a][3] * np.cos(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][1] = np.clip(self.state[a][1] + self.state[a][3] * np.sin(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][2] += self.state[a][4] * 0.1

            dist = np.linalg.norm(self.state[a][:2] - (np.array([400, 400]) + self.d_offsets[idx]))
            
            reward = -0.2 * dist 
            if dist < 15:
                reward += 15.0 * (1.0 - (dist/15.0)) 
                reward += 5.0 * (1.0 - abs(self.state[a][3]/25.0))
            for o in self.possible_agents:
                if a != o and np.linalg.norm(self.state[a][:2]-self.state[o][:2]) < 25: reward -= 60.0
            raw_rewards[a] = reward

        shared = {a: raw_rewards[a] + 0.1 * np.mean([raw_rewards[o]-raw_rewards[a] for o in self.agents if o != a]) for a in self.agents}
        return self._get_obs(), shared, {a:False for a in self.agents}, {a:False for a in self.agents}, {a:{} for a in self.agents}

# ==========================================================
# 3. TRAINING CORE
# ==========================================================
# ... (Keep the SwarmPrecisionV6 class and QuantumSwarmBrain as they are)

if __name__ == "__main__":
    def make_env():
        env = SwarmPrecisionV6(render_mode=None)
        env = ss.pettingzoo_env_to_vec_env_v1(env)
        return ss.concat_vec_envs_v1(env, 16, num_cpus=16, base_class="stable_baselines3")

    # FILE NAMES
    START_MODEL = "ppo_20M.zip" # Your current 20M model
    MILESTONES = [40000000, 60000000] # Targets: 40M and 60M
    
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))

    # LOAD THE CURRENT BRAIN
    if os.path.exists(START_MODEL):
        print(f" LOADING 20M MODEL: {START_MODEL}")
        model = PPO.load(START_MODEL, env=make_env(), device="cuda")
    else:
        print("ERROR: BOSS_V6_FINAL.zip not found. Check your file names!")
        exit()

    # LOOP THROUGH THE MILESTONES
    for target in MILESTONES:
        current_steps = model.num_timesteps
        remaining_for_this_block = target - current_steps
        
        if remaining_for_this_block <= 0:
            print(f"Skipping milestone {target}, already reached {current_steps}")
            continue

        print(f"\n SPRINTING TO {target // 1000000}M STEPS ({remaining_for_this_block} more to go)...")
        
        # reset_num_timesteps=False is CRITICAL to keep the memory of previous training
        model.learn(total_timesteps=remaining_for_this_block, reset_num_timesteps=False)
        
        # Save unique milestone file
        save_path = f"ppo_{target // 1000000}M.zip"
        model.save(save_path)
        print(f" MILESTONE REACHED: Saved as {save_path}")

    print("\n ALL MILESTONES COMPLETE. The swarm is now a Super-Expert.")