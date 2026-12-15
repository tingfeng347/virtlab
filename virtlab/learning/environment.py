"""Gymnasium interface for external *training*, separate from formal evaluation."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .episodes import observations, randomized_scene, reward_weights, training_reward, world_factory


class PickPlaceEnv(gym.Env):
    """Metric 4-D Panda tool targets, sensor observations and terminal reward."""

    metadata: ClassVar = {"render_modes": []}

    def __init__(self, scene=None, config=None, reward=None):
        self.scene = scene
        self.config = dict(config or {})
        self.weights = reward_weights(reward)
        self.timeout = float(self.config.get("timeout", 10.0))
        self.world = None
        self.finished = True
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -0.25, 0.0]),
            high=np.array([1.0, 1.0, 1.5, 0.08]),
            dtype=np.float64,
        )
        channels = {
            "time": spaces.Box(0.0, np.inf, shape=(), dtype=np.float64),
            "pick": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
            "place": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
            "ee": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
            "grip": spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float64),
            "joints": spaces.Box(-np.inf, np.inf, shape=(9,), dtype=np.float64),
        }
        allowed = observations(self.config)
        self.observation_space = spaces.Dict({k: channels[k] for k in allowed})

    def _observe(self):
        obs = self.world.observe()
        return {k: np.array(obs[k], dtype=np.float64) for k in self.observation_space.spaces}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        trial_seed = int(self.np_random.integers(2**31))
        scene = randomized_scene(self.scene, trial_seed, split="train")
        if self.world is None:
            self.world = world_factory(scene, trial_seed, self.config)
        else:
            self.world.reset(scene=scene, seed=trial_seed)
        self.finished = False
        return self._observe(), {"seed": trial_seed}

    def step(self, action):
        if self.finished:
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode")
        action = np.asarray(action, dtype=np.float64)
        if not self.action_space.contains(action):
            raise ValueError("Action outside tool workspace or gripper limits")
        self.world.step(action.tolist())
        self.finished = self.world.time >= self.timeout - 1e-8
        reward, info = 0.0, {}
        if self.finished:
            score = self.world.score()
            reward = training_reward(score, self.weights)
            info = {"is_success": bool(score["success"]), "reason": score["reason"]}
        # The fixed end of this finite-horizon task is part of the MDP.
        return self._observe(), reward, self.finished, False, info

    def close(self):
        self.finished = True
        self.world = None
