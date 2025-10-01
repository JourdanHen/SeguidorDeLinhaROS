# rl/train_ppo.py
import gymnasium as gym
from stable_baselines3 import PPO
from line_follower_env import LineFollowerEnv

def main():
    env = LineFollowerEnv()

    model = PPO("MlpPolicy", env, verbose=1)

    # Treinamento (ex: 10 mil steps)
    model.learn(total_timesteps=10000)

    model.save("ppo_line_follower")

if __name__ == "__main__":
    main()
