import numpy as np
import functools
import cv2
from gymnasium import spaces
from pettingzoo import ParallelEnv

def generate_office(dim=60):
    grid = np.ones((dim, dim), dtype=np.uint8) 
    rooms = [(4, 4, 16, 16), (36, 4, 56, 16), (4, 36, 24, 56), (36, 36, 56, 56)]
    for r in rooms: grid[r[1]:r[3], r[0]:r[2]] = 0
    grid[8:14, 16:36] = 0; grid[44:50, 24:36] = 0
    grid[16:36, 8:14] = 0; grid[16:36, 44:50] = 0
    return grid

class SwarmOfficeBeliefEnv(ParallelEnv):
    # Added 'render_modes' to metadata to satisfy SuperSuit
    metadata = {"name": "swarm_office_belief_v2", "render_modes": ["human"]}

    def __init__(self, dim=60, n_agents=3, render_mode=None):
        super().__init__()
        self.dim = dim
        self.n_agents = n_agents
        self.render_mode = render_mode  # <--- THIS FIXES THE ERROR
        self.possible_agents = [f"robot_{i}" for i in range(n_agents)]
        
        # 4 Channels: [SharedMap, SelfPos, TeamPos, Frontiers]
        self.observation_spaces = {
            a: spaces.Dict({
                "image": spaces.Box(low=0, high=255, shape=(4, dim, dim), dtype=np.uint8),
                "belief": spaces.Box(low=-5, high=5, shape=(5,), dtype=np.float32)
            }) for a in self.possible_agents
        }
        self.action_spaces = {
            a: spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32) 
            for a in self.possible_agents
        }

        self.walls = generate_office(self.dim)
        self.d_star = 10.0 
        self.sigma_base = 2.0
        self.agent_states = {a: np.zeros(3) for a in self.possible_agents}
        self.agent_traces = {a: 0.0 for a in self.possible_agents}
        self.shared_map = np.zeros((self.dim, self.dim), dtype=np.uint8)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent): return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent): return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.shared_map = np.zeros((self.dim, self.dim), dtype=np.uint8)
        # Center spawn
        self.agent_states = {a: np.array([float(self.dim/2), float(self.dim/2), np.random.uniform(0, 2*np.pi)]) for a in self.agents}
        self.agent_traces = {a: 0.01 for a in self.agents}
        return self._get_obs(), {a: {} for a in self.agents}

    def _get_frontiers(self):
        dilated = cv2.dilate(self.shared_map, np.ones((3,3), np.uint8), iterations=1)
        frontiers = (dilated == 1) & (self.shared_map == 0) & (self.walls == 0)
        return frontiers.astype(np.uint8) * 255

    def _get_obs(self):
        frontiers = self._get_frontiers()
        obs = {}
        for a in self.agents:
            img = np.zeros((4, self.dim, self.dim), dtype=np.uint8)
            img[0] = self.shared_map * 255
            q = self.agent_states[a]
            img[1, int(q[1]), int(q[0])] = 255
            for other in self.agents:
                if other != a:
                    oq = self.agent_states[other]
                    img[2, int(oq[1]), int(oq[0])] = 255
            img[3] = frontiers
            
            belief = [self.agent_traces[a]]
            for other in self.agents:
                if other != a:
                    diff = self.agent_states[other][:2] - q[:2]
                    dist = np.linalg.norm(diff) / self.dim
                    angle = (np.atan2(diff[1], diff[0]) - q[2]) / np.pi
                    belief.extend([dist, angle])
            obs[a] = {"image": img, "belief": np.array(belief, dtype=np.float32)}
        return obs

    def step(self, actions):
        prev_coverage = np.sum(self.shared_map)
        dt = 0.1
        
        for _ in range(10):
            for a in self.agents:
                v_in, w_in = actions[a]
                q = self.agent_states[a]
                v = (v_in + 1.0) * 1.0 
                w = w_in * 3.0         
                new_q = q + np.array([v * np.cos(q[2]), v * np.sin(q[2]), w]) * dt
                
                if 0 <= int(new_q[0]) < self.dim and 0 <= int(new_q[1]) < self.dim:
                    if self.walls[int(new_q[1]), int(new_q[0])] == 0:
                        self.agent_states[a] = new_q
                        drift = 0.0005 if a == "robot_0" else 0.015
                        self.agent_traces[a] = np.clip(self.agent_traces[a] + drift * v, 0, 1)

                ry, rx = np.clip(self.agent_states[a][:2].astype(int), 1, self.dim-2)
                self.shared_map[ry-1:ry+2, rx-1:rx+2] = 1

        for a in self.agents:
            for other in self.agents:
                if a != other:
                    d = np.linalg.norm(self.agent_states[a][:2] - self.agent_states[other][:2])
                    if (self.d_star - 2) < d < (self.d_star + 2):
                        self.agent_traces[a] *= 0.85

        new_coverage = np.sum(self.shared_map)
        r_disc = (new_coverage - prev_coverage) * 30.0
        
        rewards = {}
        for i in self.agents:
            dist_to_others = [np.linalg.norm(self.agent_states[i][:2] - self.agent_states[j][:2]) for j in self.agents if i != j]
            r_cohesion = sum([np.exp(-((d - self.d_star)**2) / (2 * self.sigma_base**2)) for d in dist_to_others])
            rewards[i] = float(r_disc + (5.0 * r_cohesion) - (self.agent_traces[i] * 10.0))

        done = new_coverage >= (np.sum(self.walls == 0) * 0.98)
        return self._get_obs(), rewards, {a: done for a in self.agents}, {a: False for a in self.agents}, {a: {} for a in self.agents}