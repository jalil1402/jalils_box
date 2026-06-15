from stable_baselines3 import PPO
import os
from turtlebot_env import TurtleBotPPOEnv
from multi_turtlebot_env import SwarmPPOEnv
# 1. Initialize environment
env = SwarmPPOEnv()

# 2. Define the model
# We use a slightly faster learning rate and more steps per update (n_steps)
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    learning_rate=0.0005, 
    n_steps=2048, 
    batch_size=64, 
    n_epochs=10, 
    gamma=0.99
)

# 3. Train for 100,000 steps (This may take 1-2 hours)
print("Starting Long-Term Training...")
model.learn(total_timesteps=200000)

# 4. Save the final model
model.save("ppo_turtlebot_classical_final")
print("Training Complete! Model saved.")