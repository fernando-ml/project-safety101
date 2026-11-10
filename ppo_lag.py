import safety_gymnasium

def main():
    env = safety_gymnasium.vector.make("SafetyPointGoal1-v0", num_envs=8)
    obs, info = env.reset(seed=0)

    for _ in range(1000):
        action = env.action_space.sample()  # replace with your policy later
        obs, reward, cost, terminated, truncated, info = env.step(action)
        # reward and cost are arrays of length 8, one per env
        # finished envs auto-reset, so no manual reset needed

    env.close()

if __name__ == "__main__":
    main()