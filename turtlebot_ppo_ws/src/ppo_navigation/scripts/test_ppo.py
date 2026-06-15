import time
from stable_baselines3 import PPO
from turtlebot_env import TurtleBotPPOEnv

# 1. Initialize the same environment
env = TurtleBotPPOEnv()

# 2. Load the trained model
# Replace "ppo_turtlebot_classical_final" with the actual name of your saved file
model_path = "ppo_turtlebot_classical_final.zip"
model = PPO.load(model_path)

print(f"Model {model_path} loaded. Starting Evaluation...")

for episode in range(10): # Test for 10 attempts
    obs, info = env.reset()
    done = False
    truncated = False
    score = 0
    
    while not (done or truncated):
        # Tell the model to pick the best action based on the observation
        action, _states = model.predict(obs, deterministic=True)
        
        # Take the step
        obs, reward, done, truncated, info = env.step(action)
        score += reward
        
    print(f"Episode {episode+1} Finished. Total Reward: {score:.2f}")
    time.sleep(1)

print("Evaluation Complete.")