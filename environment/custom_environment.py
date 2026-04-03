#!/usr/bin/env python3
"""
Run the Random Agent Demo with automatic virtual environment setup.
Works on Windows, macOS, and Linux.
"""

import os
import sys
import subprocess
import venv

# 1. Check if we are already inside a virtual environment
def in_venv():
    return (hasattr(sys, 'real_prefix') or
            (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix))

# 2. If not in venv, create one and re‑launch the script inside it
if not in_venv():
    print("No active virtual environment detected.")
    venv_dir = "rl_env"

    # Create the virtual environment if it doesn't exist
    if not os.path.exists(venv_dir):
        print(f"Creating virtual environment in '{venv_dir}'...")
        builder = venv.EnvBuilder(with_pip=True)
        builder.create(venv_dir)
        print("Virtual environment created.")
    else:
        print(f"Virtual environment '{venv_dir}' already exists.")

    # Determine the Python interpreter inside the venv
    if sys.platform == "win32":
        python_exe = os.path.join(venv_dir, "Scripts", "python.exe")
    else:
        python_exe = os.path.join(venv_dir, "bin", "python")

    # Install required packages inside the venv
    print("Installing required packages (pygame, gymnasium, numpy)...")
    subprocess.check_call([python_exe, "-m", "pip", "install", "pygame", "gymnasium", "numpy"])

    # Re‑run this same script using the venv Python
    print(f"Re‑launching the demo inside the virtual environment...\n")
    subprocess.run([python_exe, __file__] + sys.argv[1:])
    sys.exit(0)

# 3. Inside venv: run the actual random agent demo (Pygame version)
print("Running inside virtual environment. Starting random agent demo...\n")

import pygame
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import sys

# ------------------------------------------------------------
# Custom Environment (same as before, with Pygame rendering)
# ------------------------------------------------------------
class FertilizerDroneEnv(gym.Env):
    def __init__(self, grid_size=10, max_steps=500, render_mode=None):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(5)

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
# Pygame Renderer (same as before)
# ------------------------------------------------------------
class PygameRenderer:
    def __init__(self, env, cell_size=50):
        self.env = env
        self.cell_size = cell_size
        self.width = env.grid_size * cell_size
        self.height = env.grid_size * cell_size + 150
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("UAV Fertilizer Mission - Rwanda")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 16)

    def render(self, obs, reward, step):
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

        # Draw drone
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
        step_text = self.font.render(f"Step: {step}/{self.env.max_steps}", True, (0,0,0))
        self.screen.blit(step_text, (500, info_y+40))

        pygame.display.flip()
        self.clock.tick(10)

    def close(self):
        pygame.quit()

# ------------------------------------------------------------
# Random Agent Demo (with Pygame)
# ------------------------------------------------------------
def main():
    env = FertilizerDroneEnv(grid_size=10, max_steps=500)
    renderer = PygameRenderer(env, cell_size=50)

    obs, _ = env.reset()
    total_reward = 0
    step = 0
    done = False

    print("Starting random agent demonstration...")
    print("Close the Pygame window to stop early.\n")

    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        step += 1

        renderer.render(obs, reward, step)

        if step % 20 == 0:
            print(f"Step {step}: reward={reward:.2f}, total={total_reward:.2f}")

    print(f"\nEpisode finished after {step} steps.")
    print(f"Total reward: {total_reward:.2f}")
    print("Final soil nutrient map (average: {:.2f})".format(np.mean(obs["soil_nutrient"])))
    input("Press Enter to close the window...")
    renderer.close()

if __name__ == "__main__":
    main()