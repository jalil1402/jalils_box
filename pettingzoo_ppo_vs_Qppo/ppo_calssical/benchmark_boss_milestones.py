import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pettingzoo import ParallelEnv
from stable_baselines3 import PPO
from gymnasium import spaces
import functools

# 1. HEADLESS REMOTE CONFIG
os.environ['SDL_VIDEODRIVER'] = 'dummy'

# ==========================================================
# 2. V6 PRECISION ENVIRONMENT (Body-Frame & Delta-Control)
# ==========================================================
class ExpertBenchV6(ParallelEnv):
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
        
        # 12 Features: [v, omega, local_target_x/y, 4_neighbors_local_x/y]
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
        for a in self.possible_agents:
            act = actions.get(a, np.zeros(2))
            self.state[a][3] = np.clip(self.state[a][3] + act[0] * 1.0, -25, 25)
            self.state[a][4] = np.clip(self.state[a][4] + act[1] * 0.5, -3.0, 3.0)
            self.state[a][0] = np.clip(self.state[a][0] + self.state[a][3] * np.cos(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][1] = np.clip(self.state[a][1] + self.state[a][3] * np.sin(self.state[a][2]) * 0.1, self.bound, 800-self.bound)
            self.state[a][2] += self.state[a][4] * 0.1
        return self._get_obs(), {}, {a:False for a in self.possible_agents}, {a:False for a in self.possible_agents}, {a:{} for a in self.possible_agents}

# ==========================================================
# 3. EVALUATION CORE
# ==========================================================
def run_milestone_evaluation(model_path, label, num_trials=30):
    if not os.path.exists(model_path):
        print(f"⚠️ Milestone {label} skipped: File {model_path} not found.")
        return

    print(f"\n--- EVALUATING MILESTONE: {label} ---")
    model = PPO.load(model_path)
    env = ExpertBenchV6()
    
    final_point_errors = []
    rmse_curves = []
    collision_curves = []

    for trial in range(num_trials):
        obs, _ = env.reset()
        h_rmse, h_coll, cum_coll = [], [], 0
        active_collisions = set() 
        
        for _ in range(800):
            # Deterministic for precision metrics
            actions = {a: model.predict(obs[a], deterministic=True)[0] for a in env.possible_agents}
            obs, _, _, _, _ = env.step(actions)
            
            # RMSE
            errs = [np.linalg.norm(env.state[a][:2] - (np.array([400, 400]) + env.d_offsets[idx]))**2 for idx, a in enumerate(env.possible_agents)]
            h_rmse.append(np.sqrt(np.mean(errs)))
            
            # Professional Event-Based Collision Logic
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

        final_point_errors.append(h_rmse[-1])
        rmse_curves.append(h_rmse)
        collision_curves.append(h_coll)
        if (trial + 1) % 10 == 0: print(f"  Processed trial {trial+1}/30")

    # --- INDIVIDUAL STATISTICAL TABLE ---
    print("\n" + "="*40)
    print(f" REPORT TABLE: {label}")
    print("="*40)
    print(f"{'Metric':<15} | {'Value':<12}")
    print("-"*40)
    print(f"{'Moyenne RMSE':<15} | {np.mean(final_point_errors):.4f}")
    print(f"{'Variance':<15} | {np.var(final_point_errors):.4f}")
    print(f"{'Ecart-Type':<15} | {np.std(final_point_errors):.4f}")
    print(f"{'Avg Event Coll':<15} | {np.mean([c[-1] for c in collision_curves]):.2f}")
    print("="*40)
# --- INDIVIDUAL FIGURE (RESEARCH QUALITY) ---
    plt.rcParams.update({
        "font.family": "serif",     # Standard academic serif font
        "font.size": 12,            # Readable size for paper columns
        "axes.labelsize": 14,       # Slightly larger axis labels
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "figure.dpi": 300           # High resolution
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Time axis in seconds (Steps * dt)
    time_axis = np.linspace(0, 800 * 0.1, 800)

    # 1. RMSE Precision Plot
    m_rmse = np.mean(rmse_curves, axis=0)
    std_rmse = np.std(rmse_curves, axis=0)
    
    ax1.plot(time_axis, m_rmse, color='blue', lw=1.5)
    ax1.fill_between(time_axis, m_rmse - std_rmse, m_rmse + std_rmse, alpha=0.15, color='blue', edgecolor='none')
    ax1.set_xlabel("Time [$s$]")
    ax1.set_ylabel("RMSE [$px$]")
    ax1.set_xlim(0, 80)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 2. Cumulative Collisions Plot
    m_coll = np.mean(collision_curves, axis=0)
    std_coll = np.std(collision_curves, axis=0)
    
    ax2.plot(time_axis, m_coll, color='red', lw=1.5)
    ax2.fill_between(time_axis, m_coll - std_coll, m_coll + std_coll, alpha=0.15, color='red', edgecolor='none')
    ax2.set_xlabel("Time [$s$]")
    ax2.set_ylabel("Cumulative Collisions [count]")
    ax2.set_xlim(0, 80)
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    
    # Save in both formats (PDF is preferred for LaTeX papers)
    clean_label = label.replace(' ', '_')
    plt.savefig(f"{clean_label}.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{clean_label}.pdf", bbox_inches='tight')
    
    print(f" ✅ Saved research figures: {clean_label}.png and {clean_label}.pdf")

if __name__ == "__main__":
    # Milestone list (adjust paths if they are in different folders)
    targets = [
        ("ppo_20M.zip", "20 Million Steps"),
        ("ppo_40M.zip", "40 Million Steps"),
    ]

    for path, label in targets:
        run_milestone_evaluation(path, label)