import gymnasium as gym, gym_pusht, numpy as np
env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
obs, info = env.reset(seed=0)
print("obs keys", {k: (v.shape, v.dtype) for k, v in obs.items()}, "action space", env.action_space, "max steps", env.spec.max_episode_steps)
print("reset info", info)
t = 0; done = False
while not done:
    obs, r, term, trunc, info = env.step(env.action_space.sample()); t += 1; done = term or trunc
print(f"steps={t} term={term} trunc={trunc} last_reward={r:.4f} coverage={info.get('coverage')} is_success={info.get('is_success')}")
print("final info keys", list(info.keys()))
