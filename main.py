#!/usr/bin/env python3
"""
Run the single best agent (PPO Run 8) with Pygame GUI and terminal verbose output.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import sys
import time
from stable_baselines3 import PPO, DQN

# ------------------------------------------------------------
# 1. Custom Environment
# ------------------------------------------------------------
class FertilizerDroneEnv(gym.Env):
    def __init__(self, grid_size=10, max_steps=500):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(5)  # 0:up,1:down,2:left,3:right,4:apply

        self.observation_space = spaces.Dict({
            "position": spaces.Box(low=0, high=grid_size-1, shape=(2,), dtype=np.int32),
            "battery": spaces.Box(low=0, high=100, shape=(1,), dtype=np.float32),
            "tank": spaces.Box(low=0, high=100, shape=(1,), dtype=np.float32),
            "soil_nutrient": spaces.Box(low=0, high=100, shape=(grid_size, grid_size), dtype=np.float32),
            "growth_stage": spaces.Box(low=0, high=4, shape=(1,), dtype=np.float32),
            "weather": spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
        })

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.drone_pos = np.array([self.grid_size//2, self.grid_size//2], dtype=np.int32)
        self.battery = np.array([100.0], dtype=np.float32)
        self.tank = np.array([100.0], dtype=np.float32)
        self.soil_nutrient = np.random.uniform(20, 80, size=(self.grid_size, self.grid_size)).astype(np.float32)
        self.growth_stage = np.array([0.0], dtype=np.float32)
        self.weather = np.random.uniform(0.2, 0.9, size=(1,)).astype(np.float32)
        return self._get_obs(), {}

    def step(self, action):
        self.current_step += 1
        reward = 0.0
        terminated = False
        truncated = False

        # Movement
        if action < 4:
            new_pos = self.drone_pos.copy()
            if action == 0: new_pos[0] = max(0, self.drone_pos[0]-1)
            if action == 1: new_pos[0] = min(self.grid_size-1, self.drone_pos[0]+1)
            if action == 2: new_pos[1] = max(0, self.drone_pos[1]-1)
            if action == 3: new_pos[1] = min(self.grid_size-1, self.drone_pos[1]+1)
            energy_cost = 0.5 + 0.3 * self.weather[0]
            self.battery -= energy_cost
            self.drone_pos = new_pos
            reward -= 0.01

        # Apply fertilizer
        elif action == 4:
            if self.tank[0] > 0:
                deficiency = (80 - self.soil_nutrient[self.drone_pos[0], self.drone_pos[1]]) / 80.0
                optimal_rate = np.clip(deficiency * 0.5 + self.growth_stage[0] * 0.1, 0, 1)
                efficiency = 0.7 + 0.3 * self.weather[0]
                applied = min(10.0, self.tank[0]) * optimal_rate * efficiency
                self.tank -= applied
                self.soil_nutrient[self.drone_pos[0], self.drone_pos[1]] = min(
                    100, self.soil_nutrient[self.drone_pos[0], self.drone_pos[1]] + applied * 2
                )
                reward += 0.1 * applied
                if applied > 5:
                    reward -= 0.05 * (applied - 5)
            else:
                reward -= 0.5

        # Passive updates
        if self.current_step % 100 == 0 and self.growth_stage[0] < 4:
            self.growth_stage += 1
        self.battery -= 0.05 * (1 + self.weather[0])
        self.tank -= 0.02

        # Termination
        if self.battery <= 0 or self.tank <= 0 or self.current_step >= self.max_steps:
            terminated = True
            avg_nutrient = np.mean(self.soil_nutrient)
            nutrient_score = min(avg_nutrient / 80.0, 1.0)
            growth_score = self.growth_stage[0] / 4.0
            final_reward = (nutrient_score * 100) + (growth_score * 20)
            reward += final_reward
            if self.current_step >= self.max_steps:
                reward -= 20

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        return {
            "position": self.drone_pos.copy(),
            "battery": self.battery.copy(),
            "tank": self.tank.copy(),
            "soil_nutrient": self.soil_nutrient.copy(),
            "growth_stage": self.growth_stage.copy(),
            "weather": self.weather.copy(),
        }

# ------------------------------------------------------------
# 2. Pygame Renderer
# ------------------------------------------------------------
class PygameRenderer:
    def __init__(self, env, cell_size=50):
        self.env = env
        self.cell_size = cell_size
        self.width = env.grid_size * cell_size
        self.height = env.grid_size * cell_size + 150
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Best UAV Fertilizer Agent (PPO Run 8)")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 16)

    def render(self, obs, reward, step, total_reward):
        self.screen.fill((255, 255, 255))

        # Draw grid and soil nutrient colours
        nutrient = obs["soil_nutrient"]
        for i in range(self.env.grid_size):
            for j in range(self.env.grid_size):
                x = j * self.cell_size
                y = i * self.cell_size
                green_val = int(255 * (nutrient[i,j] / 100))
                red_val = 255 - green_val
                colour = (red_val, green_val, 0)
                pygame.draw.rect(self.screen, colour, (x, y, self.cell_size, self.cell_size))
                pygame.draw.rect(self.screen, (200,200,200), (x, y, self.cell_size, self.cell_size), 1)

        # Draw drone (blue circle)
        pos = obs["position"]
        cx = pos[1] * self.cell_size + self.cell_size//2
        cy = pos[0] * self.cell_size + self.cell_size//2
        pygame.draw.circle(self.screen, (0,0,255), (cx, cy), self.cell_size//3)

        info_y = self.env.grid_size * self.cell_size

        # Battery bar
        battery_pct = obs["battery"][0] / 100.0
        pygame.draw.rect(self.screen, (200,200,200), (10, info_y+10, 200, 20))
        pygame.draw.rect(self.screen, (0,255,0) if battery_pct>0.3 else (255,0,0),
                         (10, info_y+10, int(200*battery_pct), 20))
        bat_text = self.font.render(f"Battery: {obs['battery'][0]:.1f}%", True, (0,0,0))
        self.screen.blit(bat_text, (10, info_y+5))

        # Tank bar
        tank_pct = obs["tank"][0] / 100.0
        pygame.draw.rect(self.screen, (200,200,200), (10, info_y+40, 200, 20))
        pygame.draw.rect(self.screen, (0,0,255), (10, info_y+40, int(200*tank_pct), 20))
        tank_text = self.font.render(f"Fertilizer: {obs['tank'][0]:.1f}%", True, (0,0,0))
        self.screen.blit(tank_text, (10, info_y+35))

        # Growth stage
        grow_text = self.font.render(f"Growth stage: {int(obs['growth_stage'][0])}/4", True, (0,0,0))
        self.screen.blit(grow_text, (250, info_y+15))

        # Weather
        weather_text = self.font.render(f"Weather (rain prob): {obs['weather'][0]*100:.0f}%", True, (0,0,0))
        self.screen.blit(weather_text, (250, info_y+40))

        # Reward and step
        rew_text = self.font.render(f"Step reward: {reward:.2f}", True, (0,0,0))
        self.screen.blit(rew_text, (500, info_y+15))
        total_text = self.font.render(f"Total reward: {total_reward:.2f}", True, (0,0,0))
        self.screen.blit(total_text, (500, info_y+40))
        step_text = self.font.render(f"Step: {step}/{self.env.max_steps}", True, (0,0,0))
        self.screen.blit(step_text, (500, info_y+65))

        pygame.display.flip()
        self.clock.tick(10)   # 10 fps

    def close(self):
        pygame.quit()

# ------------------------------------------------------------
# 3. Main: load the best model (hardcoded) and run
# ------------------------------------------------------------
def main():
    MODEL_PATH = "models\ppo\ppo\ppo_run_8.zip"   # Best overall: PPO Run 8
    # MODEL_PATH = "models\dqn\dqn\dqn_run_5.zip"  # Ensure compatibility across OS
    # ----------------------------------------------------

    env = FertilizerDroneEnv(grid_size=10, max_steps=500)
    renderer = PygameRenderer(env, cell_size=50)

    # Load the trained PPO model
    try:
        model = PPO.load(MODEL_PATH)
        print(f"Loaded best model from: {MODEL_PATH}")
    except FileNotFoundError:
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Please check the path or train the model first.")
        sys.exit(1)

    obs, _ = env.reset()
    total_reward = 0
    step = 0
    done = False

    print("\n=== Running simulation with the overall best agent (PPO Run 8) ===")
    print("Close the Pygame window to stop early.\n")

    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                renderer.close()
                sys.exit(0)

        # Deterministic action (no exploration)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        step += 1

        renderer.render(obs, reward, step, total_reward)

        # Verbose terminal output every 5 steps or at termination
        if step % 5 == 0 or done:
            action_names = ["UP", "DOWN", "LEFT", "RIGHT", "APPLY"]
            print(f"Step {step:3d} | Action: {action_names[action]:5s} | "
                  f"Reward: {reward:+6.2f} | Total: {total_reward:+7.2f} | "
                  f"Battery: {obs['battery'][0]:5.1f}% | Tank: {obs['tank'][0]:5.1f}%")

        time.sleep(0.05)

    print(f"\nEpisode finished after {step} steps.")
    print(f"Final total reward: {total_reward:.2f}")
    print(f"Average soil nutrient: {np.mean(obs['soil_nutrient']):.2f}")
    input("Press Enter to close the window...")
    
    renderer.close()

if __name__ == "__main__":
    main()