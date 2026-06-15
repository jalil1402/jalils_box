import os
import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
import functools
from pettingzoo import ParallelEnv
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces

# 1. REMOTE VM & HEADLESS CONFIG
os.environ['SDL_VIDEODRIVER'] = 'dummy'

# PennyLane Device (Using default.qubit for VM compatibility)
n_qubits = 6 
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # Angle Encoding: State features mapped to rotation angles
    for i in range(n_qubits): qml.RY(inputs[i], wires=i)
    # Strongly Entangling Layers (The Swarm Intelligence)
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# ==========================================================
# 2. HYBRID QUANTUM FEATURE EXTRACTOR
# ==========================================================
class QuantumPrecisionBrain(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 6):
        super().__init__(observation_space, features_dim)
        
        # Pre-processing: 12 Body-Frame features -> 6 Qubits
        self.pre_net = nn.Sequential(
            nn.Linear(observation_space.shape[0], 32),
            nn.ReLU(),
            nn.Linear(32, n_qubits),
            nn.Tanh()
        )
        # Trainable Quantum Weights (2 Layers for speed)
        self.q_weights = nn.Parameter(torch.randn(2, n_qubits, 3) * 0.01)

    def forward(self, observations):
        q_in = self.pre_net(observations) * np.pi
        q_in_cpu = q_in.detach().cpu()
        if q_in_cpu.ndim == 1:
            q_out = torch.as_tensor(quantum_circuit(q_in_cpu, self.q_weights.cpu()))
        else:
            q_out = torch.stack([torch.as_tensor(quantum_circuit(x, self.q_weights.cpu())) for x in q_in_cpu])
        return q_out.float().to(observations.device)

# ==========================================================
# 3. V6 BODY-FRAME ENVIRONMENT
# ==========================================================
class SwarmPrecisionV6(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "expert_qppo_v6"}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.n_agents, self.bound, self.dt = 9, 60, 0.1
        self.possible_agents = [f"agent_{i}" for i in range(self.n_agents)]
        self.agents = self.possible_agents[:]
        
        # Geometry setup
        size = 240
        v1, v2, v3 = np.array([0, -size/1.7]), np.array([-size/2, size/3.4]), np.array([size/2, size/3.4])
        self.d_offsets = []
        for i in range(3): self.d_offsets.append(v1 + (v2-v1)*(i/3)) 
        for i in range(3): self.d_offsets.append(v2 + (v3-v2)*(i/3)) 
        for i in range(3): self.d_offsets.append(v3 + (v1-v3)*(i/3)) 
        
        # 12 Features: [v, omega, local_target_x/y, 4_neighbors_local_x/y]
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
            pos = np.array([400.0, 400.0]) + np.random.uniform(-160, 160, size=2)
            self.state[a] = np.array([pos[0], pos[1], np.random.uniform(0, 2*np.pi), 0.0, 0.0])
        return self._get_obs(), {a: {} for a in self.agents}

    def _get_obs(self):
        obs = {}
        for idx, a in enumerate(self.possible_agents):
            x, y, th, v, omega = self.state[a]
            target_w = np.array([400, 400]) + self.d_offsets[idx]
            rel_w = target_w - np.array([x, y])
            # Rotation to Body Frame
            cos_th, sin_th = np.cos(th), np.sin(th)
            loc_x = (rel_world[0] * cos_th + rel_world[1] * sin_th) / 400.0 if 'rel_world' in locals() else 0 # Placeholder for rotation logic
            # Correcting local transform logic
            lx = (rel_w[0] * cos_th + rel_w[1] * sin_th) / 400.0
            ly = (-rel_w[0] * sin_th + rel_w[1] * cos_th) / 400.0
            nb_list = []
            for o in self.possible_agents:
                if a == o: continue
                nw = self.state[o][:2] - self.state[a][:2]
                nb_list.append((np.linalg.norm(nw), (nw[0]*cos_th + nw[1]*sin_th)/400.0, (-nw[0]*sin_th + nw[1]*cos_th)/400.0))
            nb_list.sort()
            top4 = []
            for i in range(4): top4.extend([nb_list[i][1], nb_list[i][2]])
            obs[a] = np.array([v/30.0, omega/4.0, lx, ly] + top4, dtype=np.float32)
        return obs

    def step(self, actions):
        raw_rewards = {}
        for idx, a in enumerate(self.possible_agents):
            act = actions.get(a, np.zeros(2))
            # Delta Control Physics
            self.state[a][3] = np.clip(self.state[a][3] + act[0] * 1.0, -25, 25)
            self.state[a][4] = np.clip(self.state[a][4] + act[1] * 0.5, -3.0, 3.0)
            self.state[a][0] = np.clip(self.state[a][0] + self.state[a][3] * np.cos(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][1] = np.clip(self.state[a][1] + self.state[a][3] * np.sin(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][2] += self.state[a][4] * 0.1
            dist = np.linalg.norm(self.state[a][:2] - (np.array([400, 400]) + self.d_offsets[idx]))
            # Reward
            reward = -0.2 * dist 
            if dist < 15: reward += 15.0 * (1.0 - (dist/15.0)) + 5.0 * (1.0 - abs(self.state[a][3]/25.0))
            for o in self.possible_agents:
                if a != o and np.linalg.norm(self.state[a][:2]-self.state[o][:2]) < 25: reward -= 60.0
            raw_rewards[a] = reward
        shared = {a: raw_rewards[a] + 0.1 * np.mean([raw_rewards[o]-raw_rewards[a] for o in self.agents if o != a]) for a in self.agents}
        return self._get_obs(), shared, {a:False for a in self.agents}, {a:False for a in self.agents}, {a:{} for a in self.agents}

# ==========================================================
# 4. OVERNIGHT EXECUTION & RESUME LOGIC
# ==========================================================
if __name__ == "__main__":
    def make_env():
        env = SwarmPrecisionV6(render_mode=None)
        env = ss.pettingzoo_env_to_vec_env_v1(env)
        return ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3") # Parallel limited to 1 for Quantum CPU stability

    MAIN_SAVE = "BOSS_QPPO_V6_FINAL.zip"
    RUPTURE_SAVE = "BOSS_QPPO_V6_RUPTURE.zip"
    TARGET = 20000000 

    policy_kwargs = dict(features_extractor_class=QuantumPrecisionBrain, features_extractor_kwargs=dict(features_dim=6), net_arch=dict(pi=[32], qf=[32]))

    if os.path.exists(RUPTURE_SAVE):
        model = PPO.load(RUPTURE_SAVE, env=make_env(), device="cuda")
    elif os.path.exists(MAIN_SAVE):
        model = PPO.load(MAIN_SAVE, env=make_env(), device="cuda")
    else:
        model = PPO("MlpPolicy", make_env(), policy_kwargs=policy_kwargs, learning_rate=0.0003, verbose=1, device="cuda")

    ckpt = CheckpointCallback(save_freq=500000, save_path='./qppo_boss_checkpoints/', name_prefix='qppo_v6')

    try:
        model.learn(total_timesteps=TARGET, callback=ckpt, reset_num_timesteps=False)
        model.save(MAIN_SAVE)
    except KeyboardInterrupt:
        model.save(RUPTURE_SAVE)