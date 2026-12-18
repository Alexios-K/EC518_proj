"""PushT (low-dim state) environments for the action-chunking RL experiment.

Wrapper stack, from the inside out (identical for every k):
  gym_pusht/PushT-v0, obs_type="state"   obs [agent_x, agent_y, block_x, block_y, block_angle mod 2pi],
                                         reward clip(coverage / 0.95, 0, 1) every step, terminates when
                                         coverage > 0.95, TimeLimit truncates at 300 steps
  NoSuccessTermination (training only)   keep going after success; see the class docstring
  ChunkWrapper(k)                        one decision = k env actions, discounted reward sum
  StateFeatures                          scale positions to [-1, 1]; angle -> (sin, cos)
  RescaleAction(-1, 1)                   the agent acts in [-1, 1]^(2k); mapped to the env bounds [0, 512]
"""
import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the env)
import numpy as np
from gymnasium.wrappers import RescaleAction

GAMMA_STEP = 0.99      # per real env step; a decision of k steps uses gamma_chunk = GAMMA_STEP ** k


class NoSuccessTermination(gym.Wrapper):
    """Training only. The env pays up to 1 per step and ends the episode at success, so succeeding forfeits all
    future reward: hovering at 94% coverage until the 300-step limit is worth far more than finishing. Ignoring
    termination makes "reach the goal and stay there" optimal. Evaluation keeps the env's normal termination, so
    success / final coverage mean the same as in the imitation-learning results."""

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r, False, trunc, info


class ChunkWrapper(gym.Wrapper):
    """Action = k consecutive env actions (Box(2k) within the env's bounds). Executes them all, returns
    sum_i gamma^i r_i, and stops early if the episode ends mid-chunk. info["chunk_steps"] = env steps taken."""

    def __init__(self, env, k, gamma=GAMMA_STEP):
        super().__init__(env)
        self.k, self.gamma = k, gamma
        lo, hi = env.action_space.low, env.action_space.high
        self.action_space = gym.spaces.Box(np.tile(lo, k), np.tile(hi, k), dtype=env.action_space.dtype)

    def step(self, action):
        acts = np.asarray(action, dtype=self.env.action_space.dtype).reshape(self.k, -1)
        total, disc = 0.0, 1.0
        for i, a in enumerate(acts):
            obs, r, term, trunc, info = self.env.step(a)
            total += disc * r; disc *= self.gamma
            if term or trunc:
                break
        info["chunk_steps"] = i + 1
        return obs, total, term, trunc, info


class StateFeatures(gym.ObservationWrapper):
    """[ax, ay, bx, by, theta] -> [ax, ay, bx, by] / 256 - 1 and (sin theta, cos theta). The raw angle wraps at
    2pi, which would make nearly identical poses look maximally different to the network."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)

    def observation(self, o):
        return np.concatenate([o[:4] / 256.0 - 1.0, [np.sin(o[4]), np.cos(o[4])]]).astype(np.float32)


def make_env(k, train=True, terminate_on_success=False):
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    if train and not terminate_on_success:
        env = NoSuccessTermination(env)
    env = ChunkWrapper(env, k)
    env = StateFeatures(env)
    return RescaleAction(env, min_action=-1.0, max_action=1.0)
