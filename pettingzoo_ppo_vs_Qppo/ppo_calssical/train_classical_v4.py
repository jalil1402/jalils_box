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

# 1. HEADLESS SETUP
os.environ['SDL_VIDEODRIVER'] = 'dummy'

# ==========================================================
# 2. EXPERT 9-AGENT ENVIRONMENT
# ==========================================================
class ExpertSwarmEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "expert_swarm_v4"}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.n_agents, self.bound, self.dt = 9, 60, 0.1
        self.possible_agents = [f"agent_{i}" for i in range(self.n_agents)]
        self.agents = self.possible_agents[:]
        
        # Triangle Geometry
        size = 240
        v1, v2, v3 = np.array([0, -size/1.7]), np.array([-size/2, size/3.4]), np.array([size/2, size/3.4])
        self.d_offsets = []
        for i in range(3): self.d_offsets.append(v1 + (v2-v1)*(i/3)) 
        for i in range(3): self.d_offsets.append(v2 + (v3-v2)*(i/3)) 
        for i in range(3): self.d_offsets.append(v3 + (v1-v3)*(i/3)) 
        
        self._observation_spaces = {a: spaces.Box(low=-1, high=1, shape=(8,), dtype=np.float32) for a in self.agents}
        self._action_spaces = {a: spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32) for a in self.agents}
        self.state = {a: np.zeros(5) for a in self.agents}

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
        for idx, a in enumerate(self.agents):
            x, y, th, v, _ = self.state[a]
            target = np.array([400, 400]) + self.d_offsets[idx]
            rel = (target - np.array([x, y])) / 400.0
            dists = sorted([np.linalg.norm(self.state[a][:2] - self.state[o][:2]) for o in self.agents if o != a])
            obs[a] = np.array([v/45.0, np.sin(th), np.cos(th), rel[0], rel[1], np.linalg.norm(rel), dists[0]/400.0, dists[1]/400.0], dtype=np.float32)
        return obs

    def step(self, actions):
        raw_rewards = {}
        for idx, a in enumerate(self.agents):
            act = actions.get(a, np.zeros(2))
            self.state[a][3] = np.clip(self.state[a][3] + act[0] * 1.5, -45, 45)
            self.state[a][4] = act[1] * 4.5
            self.state[a][0] = np.clip(self.state[a][0] + self.state[a][3] * np.cos(self.state[a][2]) * self.dt, self.bound, 800-self.bound)
            self.state[a][1] = np.clip(self.state[a][1] + self.state[a][3] * np.sin(self.state[a][2]) * self.dt, self.bound, 800-self.bound)
            self.state[a][2] += self.state[a][4] * self.dt

            target = np.array([400, 400]) + self.d_offsets[idx]
            dist = np.linalg.norm(self.state[a][:2] - target)
            
            # Distance Penalty + Gaussian Lock
            reward = -0.0015 * (dist**2) + 12.0 * np.exp(-(dist**2)/(12**2))
            # Velocity damping when near target
            if dist < 25: reward -= 0.15 * (self.state[a][3]**2)
            # Neighbor Safety
            for o in self.agents:
                if a != o:
                    d_o = np.linalg.norm(self.state[a][:2] - self.state[o][:2])
                    if d_o < 35: reward -= 60.0 / (d_o + 1.0)
            raw_rewards[a] = reward

        shared = {a: raw_rewards[a] + 0.1 * np.mean([raw_rewards[o]-raw_rewards[a] for o in self.agents if o != a]) for a in self.agents}
        return self._get_obs(), shared, {a:False for a in self.agents}, {a:False for a in self.agents}, {a:{} for a in self.agents}

# ==========================================================
# 3. RUNTIME STEPS: TMUX + RESUME LOGIC
# ==========================================================
if __name__ == "__main__":
    def make_env():
        env = ExpertSwarmEnv()
        env = ss.pettingzoo_env_to_vec_env_v1(env)
        # Vectorize 16 envs for RTX 3060 power
        return ss.concat_vec_envs_v1(env, 16, num_cpus=16, base_class="stable_baselines3")

    BLOCK_STEPS = 6000000 
    TOTAL_STEPS = 18000000 # Let it run for 18M total
    MAIN_SAVE = "EXPERT_CLASSICAL_FINAL.zip"
    RUPTURE_SAVE = "INTERRUPTED_EXPERT_CLASSICAL.zip"

    # Deep Policy Architecture [512, 512, 256]
    policy_kwargs = dict(net_arch=dict(pi=[512, 512, 256], vf=[512, 512, 256]), activation_fn=nn.Tanh)

    # RESUME LOGIC
    if os.path.exists(RUPTURE_SAVE):
        print(f"Resuming from emergency save: {RUPTURE_SAVE}")
        model = PPO.load(RUPTURE_SAVE, env=make_env(), device="cuda")
    elif os.path.exists(MAIN_SAVE):
        print(f"Resuming from main model: {MAIN_SAVE}")
        model = PPO.load(MAIN_SAVE, env=make_env(), device="cuda")
    else:
        print("Starting fresh 18 Million step training sequence...")
        model = PPO("MlpPolicy", make_env(), policy_kwargs=policy_kwargs, batch_size=2048, n_steps=2048, learning_rate=0.0003, verbose=1, device="cuda")

    # Checkpoints every 1 Million steps
    ckpt = CheckpointCallback(save_freq=1000000, save_path='./expert_classical_checkpoints/', name_prefix='expert_classical')

    try:
        current_progress = 0
        while current_progress < TOTAL_STEPS:
            model.learn(total_timesteps=BLOCK_STEPS, callback=ckpt, reset_num_timesteps=False)
            current_progress += BLOCK_STEPS
            model.save(f"Classical_Milestone_{current_progress // 1000000}M")
            print(f"✅ Saved Milestone: {current_progress // 1000000}M steps.")
        
        model.save(MAIN_SAVE)
    except KeyboardInterrupt:
        print("\nSaving progress before exiting...")
        model.save(RUPTURE_SAVE)