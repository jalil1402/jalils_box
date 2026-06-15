import torch as th
import torch.nn as nn
from swarm_env import SwarmOfficeBeliefEnv
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class ResearchExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=512):
        super().__init__(observation_space, features_dim)
        # Deep CNN for Frontier/Map Analysis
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
        return th.relu(self.combined(th.cat([self.cnn(obs["image"].float() / 255.0), self.mlp(obs["belief"])], dim=1)))

def train():
    # 1. Multi-Agent Vectorization (16 Envs)
    env = SwarmOfficeBeliefEnv(dim=60)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 16, num_cpus=8, base_class="stable_baselines3")
    
    # 2. Observation/Reward Normalization (Critical for Stability)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    checkpoint_callback = CheckpointCallback(save_freq=312500, save_path="./models/", name_prefix="swarm_v2")

    # 3. PPO Hyperparameters (Fixes value clipping and log-prob accuracy)
    model = PPO(
        "MultiInputPolicy", env,
        policy_kwargs=dict(features_extractor_class=ResearchExtractor, net_arch=[256, 256]),
        batch_size=2048,
        n_steps=2048,
        learning_rate=2e-4,
        ent_coef=0.01,         # Encourage exploration of new rooms
        clip_range=0.2,        # Standard clipping
        target_kl=0.015,       # Early stopping for stability
        verbose=1, device="cuda"
    )

    print("Beginning 50M Step Production Run...")
    model.learn(total_timesteps=50_000_000, callback=checkpoint_callback)
    model.save("swarm_office_final_v2")

if __name__ == "__main__":
    train()