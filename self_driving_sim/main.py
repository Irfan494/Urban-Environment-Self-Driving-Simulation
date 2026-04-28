# main.py
from panda3d.core import Point3
from direct.showbase.ShowBase import ShowBase
from direct.task import Task
from panda3d.core import LVector3
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from tqdm import tqdm

# ===================== ENVIRONMENT ===================== #
class SelfDrivingSim(ShowBase):
    def __init__(self):
        super().__init__()
        self.disableMouse()

        # --- Road ---
        self.road = self.loader.loadModel("models/plane")  # simple plane
        self.road.setScale(10, 100, 1)
        self.road.reparentTo(self.render)

        # --- Car ---
        self.car = self.loader.loadModel("models/box")  # simple cube as car
        self.car.setScale(1, 2, 0.5)
        self.car.setPos(0, 0, 0.5)
        self.car.reparentTo(self.render)

        # --- Camera ---
        self.camera.setPos(self.car.getX(), self.car.getY() - 10, 5)
        self.camera.lookAt(self.car)

        # --- Obstacles ---
        self.obstacles = []
        for i in range(10):
            obs = self.loader.loadModel("models/box")
            obs.setScale(1, 2, 0.5)
            obs.setPos(np.random.randint(-3, 3), np.random.randint(10, 100), 0.5)
            obs.reparentTo(self.render)
            self.obstacles.append(obs)

        # --- Car parameters ---
        self.speed = 0.2

    # --- Sensor: distances front, left, right ---
    def get_state(self):
        car_pos = self.car.getPos()
        front_dist = 100
        left_dist = 100
        right_dist = 100
        for obs in self.obstacles:
            obs_pos = obs.getPos()
            dy = obs_pos.y - car_pos.y
            dx = obs_pos.x - car_pos.x
            if 0 < dy < front_dist and abs(dx) < 1:
                front_dist = dy
            if 0 < dy < front_dist and dx < 0:
                left_dist = min(left_dist, np.sqrt(dx**2 + dy**2))
            if 0 < dy < front_dist and dx > 0:
                right_dist = min(right_dist, np.sqrt(dx**2 + dy**2))
        return np.array([front_dist, left_dist, right_dist], dtype=np.float32)

    # --- Step function for RL ---
    def step(self, action):
        """
        action = 0: forward, 1: left, 2: right
        """
        if action == 1:
            self.car.setX(self.car.getX() - 0.5)
        elif action == 2:
            self.car.setX(self.car.getX() + 0.5)

        self.car.setY(self.car.getY() + self.speed)

        done = False
        reward = 0.1  # reward for moving forward

        for obs in self.obstacles:
            if (self.car.getPos() - obs.getPos()).length() < 1:
                done = True
                reward = -1  # penalty for crash

        return self.get_state(), reward, done

# ===================== DQN ===================== #
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# ===================== TRAINING ===================== #
def train_agent(env, episodes=200):
    state_dim = 3
    action_dim = 3
    model = DQN(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    memory = deque(maxlen=10000)

    gamma = 0.99
    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01
    batch_size = 64

    for ep in tqdm(range(episodes)):
        state = env.get_state()
        total_reward = 0
        done = False
        step_count = 0

        while not done and step_count < 200:
            # --- Choose action ---
            if random.random() < epsilon:
                action = random.randint(0, action_dim-1)
            else:
                with torch.no_grad():
                    action = torch.argmax(model(torch.tensor(state))).item()

            next_state, reward, done = env.step(action)
            total_reward += reward
            memory.append((state, action, reward, next_state, done))
            state = next_state
            step_count += 1

            # --- Train DQN ---
            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)

                states = torch.tensor(states)
                actions = torch.tensor(actions).unsqueeze(1)
                rewards = torch.tensor(rewards)
                next_states = torch.tensor(next_states)
                dones = torch.tensor(dones, dtype=torch.float32)

                q_values = model(states).gather(1, actions).squeeze()
                next_q_values = model(next_states).max(1)[0].detach()
                target = rewards + gamma * next_q_values * (1 - dones)

                loss = criterion(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

        # Reset car position for next episode
        env.car.setPos(0, 0, 0.5)

    print("Training complete!")
    return model

# ===================== MAIN ===================== #
if __name__ == "__main__":
    env = SelfDrivingSim()
    trained_model = train_agent(env, episodes=100)
    env.run()
