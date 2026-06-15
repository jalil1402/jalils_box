import matplotlib
matplotlib.use('Agg') # Headless fix for VM
import numpy as np
import matplotlib.pyplot as plt
import torch as th
import torch.nn as nn
import os
import supersuit as ss
from swarm_env import SwarmOfficeBeliefEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# =================================================================
# 1. NETWORK ARCHITECTURE (Must match your train.py exactly)
# =================================================================
class ResearchExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=512):
        super().__init__(observation_space, features_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.mlp = nn.Sequential(nn.Linear(5, 64), nn.ReLU())
        with th.no_grad():
            sample = observation_space.sample()
            n_flatten = self.cnn(th.as_tensor(sample["image"][None]).float()).shape[1]
        self.combined = nn.Linear(n_flatten + 64, features_dim)

    def forward(self, obs):
        return th.relu(self.combined(th.cat([
            self.cnn(obs["image"].float() / 255.0), 
            self.mlp(obs["belief"])
        ], dim=1)))

# =================================================================
# 2. EVALUATION CORE
# =================================================================
def run_research_benchmark(model_path, num_episodes=5, max_steps=1500):
    # Setup Env
    # We keep 'raw_env' as a local variable. Python passes by reference,
    # so when the wrappers step the env, THIS object is updated.
    raw_env = SwarmOfficeBeliefEnv(dim=60)
    
    # Wrap it for the model
    env = ss.pettingzoo_env_to_vec_env_v1(raw_env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3")
    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.)

    print(f"Loading Model: {model_path}")
    custom_objects = {
        "policy_kwargs": {
            "features_extractor_class": ResearchExtractor,
            "net_arch": [256, 256] 
        }
    }
    model = PPO.load(model_path, env=env, custom_objects=custom_objects)

    all_cov, all_unc, all_disp = [], [], []

    for ep in range(num_episodes):
        obs = env.reset()
        
        # Reset internal raw_env states manually to ensure symmetry breaking
        # We access 'raw_env' directly because the wrappers don't copy the object
        for a in raw_env.possible_agents:
            raw_env.agent_states[a] = np.array([
                30.0 + np.random.uniform(-2, 2), 
                30.0 + np.random.uniform(-2, 2), 
                np.random.uniform(0, 2*np.pi)
            ])
            raw_env.agent_traces[a] = 0.01

        ep_cov, ep_unc, ep_disp = [], [], []
        print(f"Running Episode {ep+1}...")

        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = env.step(action)

            # --- DATA EXTRACTION DIRECTLY FROM raw_env ---
            total_free = np.sum(raw_env.walls == 0)
            cov = (np.sum(raw_env.shared_map) / total_free) * 100
            
            avg_trace = np.mean(list(raw_env.agent_traces.values()))
            
            poses = np.array([raw_env.agent_states[a][:2] for a in raw_env.possible_agents])
            centroid = np.mean(poses, axis=0)
            dispersion = np.mean(np.linalg.norm(poses - centroid, axis=1))

            ep_cov.append(cov)
            ep_unc.append(avg_trace)
            ep_disp.append(dispersion)

        all_cov.append(ep_cov)
        all_unc.append(ep_unc)
        all_disp.append(ep_disp)

    return np.array(all_cov), np.array(all_unc), np.array(all_disp)

def plot_research_figures(cov, unc, disp):
    steps = np.arange(cov.shape[1])
    plt.style.use('ggplot')
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    axes[0].plot(steps, np.mean(cov, axis=0), color='royalblue', lw=2.5)
    axes[0].set_title("Exploration Efficiency", fontsize=14, fontweight='bold')
    axes[0].set_ylabel("Coverage %")

    axes[1].plot(steps, np.mean(unc, axis=0), color='crimson', lw=2.5)
    axes[1].set_title("SLAM Belief Stability", fontsize=14, fontweight='bold')
    axes[1].set_ylabel("Mean Trace")
    axes[1].set_ylim(0, 1.1)

    m_disp = np.mean(disp, axis=0)
    smoothed_disp = np.convolve(m_disp, np.ones(50)/50, mode='same')
    axes[2].plot(steps, smoothed_disp, color='forestgreen', lw=2.5)
    axes[2].set_title("Swarm Elasticity", fontsize=14, fontweight='bold')
    axes[2].set_ylabel("Dispersion")

    plt.tight_layout()
    plt.savefig("research_results_15M.png", dpi=300)
    print("\nSUCCESS: results saved to research_results_15M.png")

if __name__ == "__main__":
    MODEL_PATH = "/home/jalil/swarm_slam_cordination/models/swarm_v2_15000000_steps.zip"
    
    if os.path.exists(MODEL_PATH):
        cov_data, unc_data, disp_data = run_research_benchmark(MODEL_PATH)
        plot_research_figures(cov_data, unc_data, disp_data)
    else:
        print(f"Error: Model not found at {MODEL_PATH}")