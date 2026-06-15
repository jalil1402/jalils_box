import os
import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt
from pettingzoo import ParallelEnv
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces
import functools

# 1. HEADLESS REMOTE CONFIG
os.environ['SDL_VIDEODRIVER'] = 'dummy'

# ==========================================================
# 2. QUANTUM ARCHITECTURE (Must match Training exactly)
# ==========================================================
n_qubits = 6 
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    for i in range(n_qubits): qml.RY(inputs[i], wires=i)
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class QuantumPrecisionBrain(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 6):
        super().__init__(observation_space, features_dim)
        self.pre_net = nn.Sequential(nn.Linear(observation_space.shape[0], 32), nn.ReLU(), nn.Linear(32, n_qubits), nn.Tanh())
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
# 3. PRECISION ENVIRONMENT (9 Agents, Body-Frame)
# ==========================================================
class SwarmBenchV6(ParallelEnv):
    def __init__(self):
        super().__init__()
        self.n_agents, self.bound, self.dt = 9, 60, 0.1
        self.possible_agents = [f"agent_{i}" for i in range(self.n_agents)]
        size = 240
        v1, v2, v3 = np.array([0, -size/1.7]), np.array([-size/2, size/3.4]), np.array([size/2, size/3.4])
        self.d_offsets = []
        for i in range(3): self.d_offsets.append(v1 + (v2-v1)*(i/3)) 
        for i in range(3): self.d_offsets.append(v2 + (v3-v2)*(i/3)) 
        for i in range(3): self.d_offsets.append(v3 + (v1-v3)*(i/3)) 
        self.observation_spaces = {a: spaces.Box(low=-1, high=1, shape=(12,), dtype=np.float32) for a in self.possible_agents}
        self.state = {a: np.zeros(5) for a in self.possible_agents}

    def reset(self):
        self.agents = self.possible_agents[:]
        for a in self.agents:
            pos = np.array([400.0, 400.0]) + np.random.uniform(-180, 180, size=2)
            self.state[a] = np.array([pos[0], pos[1], np.random.uniform(0, 2*np.pi), 0.0, 0.0])
        return self._get_obs(), {}

    def _get_obs(self):
        obs = {}
        for idx, a in enumerate(self.possible_agents):
            x, y, th, v, omega = self.state[a]
            target_w = np.array([400, 400]) + self.d_offsets[idx]
            rel_w = target_w - np.array([x, y])
            cos_th, sin_th = np.cos(th), np.sin(th)
            lx, ly = (rel_w[0]*cos_th + rel_w[1]*sin_th)/400.0, (-rel_w[0]*sin_th + rel_w[1]*cos_th)/400.0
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
        for a in self.possible_agents:
            act = actions.get(a, np.zeros(2))
            self.state[a][3] = np.clip(self.state[a][3] + act[0] * 1.0, -25, 25)
            self.state[a][4] = np.clip(self.state[a][4] + act[1] * 0.5, -3.0, 3.0)
            self.state[a][0] = np.clip(self.state[a][0] + self.state[a][3] * np.cos(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][1] = np.clip(self.state[a][1] + self.state[a][3] * np.sin(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][2] += self.state[a][4] * 0.1
        return self._get_obs(), {}, {a:False for a in self.possible_agents}, {a:False for a in self.possible_agents}, {a:{} for a in self.possible_agents}

# ==========================================================
# 4. STATISTICAL ANALYSIS (30 RANDOM TRIES)
# ==========================================================
def run_benchmark(model_path, label="QPPO 20M Steps"):
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found."); return

    print(f"\n--- EVALUATING MODEL: {label} ---")
    model = PPO.load(model_path)
    env = SwarmBenchV6()
    
    final_errors, rmse_curves, collision_curves = [], [], []

    for trial in range(30):
        obs, _ = env.reset()
        h_rmse, h_coll, cum_coll = [], [], 0
        active_collisions = set() 
        
        for _ in range(800):
            actions = {a: model.predict(obs[a], deterministic=True)[0] for a in env.possible_agents}
            obs, _, _, _, _ = env.step(actions)
            
            # RMSE
            errs = [np.linalg.norm(env.state[a][:2] - (np.array([400, 400]) + env.d_offsets[idx]))**2 for idx, a in enumerate(env.possible_agents)]
            h_rmse.append(np.sqrt(np.mean(errs)))
            
            # Event-Based Collisions
            for i, a in enumerate(env.possible_agents):
                for b in env.possible_agents[i+1:]:
                    dist = np.linalg.norm(env.state[a][:2] - env.state[b][:2])
                    pair = tuple(sorted((a, b)))
                    if dist < 25:
                        if pair not in active_collisions:
                            cum_coll += 1
                            active_collisions.add(pair)
                    else:
                        if pair in active_collisions: active_collisions.remove(pair)
            h_coll.append(cum_coll)

        final_errors.append(h_rmse[-1])
        rmse_curves.append(h_rmse)
        collision_curves.append(h_coll)
        if (trial + 1) % 10 == 0: print(f"  Processed trial {trial+1}/30")

    # --- PRINT TABLE ---
    print("\n" + "="*40)
    print(f" REPORT TABLE: {label}")
    print("="*40)
    print(f"Moyenne RMSE:   {np.mean(final_errors):.4f}")
    print(f"Variance:       {np.var(final_errors):.4f}")
    print(f"Ecart-Type:     {np.std(final_errors):.4f}")
    print(f"Avg Collisions: {np.mean([c[-1] for c in collision_curves]):.2f}")
    print("="*40)

    # --- GENERATE FIGURES ---
    # --- GENERATE FIGURES (RESEARCH QUALITY) ---
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.dpi": 300
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Time axis in seconds (0.1s per step)
    time_axis = np.linspace(0, 800 * 0.1, 800)

    # 1. RMSE Convergence Plot
    m_rmse, s_rmse = np.mean(rmse_curves, axis=0), np.std(rmse_curves, axis=0)
    ax1.plot(time_axis, m_rmse, color='blue', lw=1.5, label='Mean RMSE')
    ax1.fill_between(time_axis, m_rmse - s_rmse, m_rmse + s_rmse, alpha=0.15, color='blue', edgecolor='none')
    ax1.set_xlabel("Time [$s$]")
    ax1.set_ylabel("RMSE [$px$]")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlim(0, 80)
    # ax1.legend() # Optional: Research papers often use legends if multiple models are present

    # 2. Cumulative Collisions Plot
    m_coll = np.mean(collision_curves, axis=0)
    s_coll = np.std(collision_curves, axis=0)
    ax2.plot(time_axis, m_coll, color='red', lw=1.5)
    ax2.fill_between(time_axis, m_coll - s_coll, m_coll + s_coll, alpha=0.15, color='red', edgecolor='none')
    ax2.set_xlabel("Time [$s$]")
    ax2.set_ylabel("Cumulative Collisions [count]")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.set_xlim(0, 80)

    plt.tight_layout()
    
    filename = f"Report_{label.replace(' ', '_')}.pdf" # PDF is better for LaTeX papers
    plt.savefig(filename, bbox_inches='tight')
    plt.savefig(filename.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"✅ Research-ready figures saved: {filename} (PDF and PNG)")
if __name__ == "__main__":
    run_benchmark("BOSS_QPPO_V6_FINAL.zip")