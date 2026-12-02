import omnisafe

custom_cfgs = {
    'seed': 0,
    'train_cfgs': {
        'total_steps': 10_000_000,
        'torch_threads': 4,
    },
    'logger_cfgs': {
        'use_tensorboard': False,
    },
}

agent = omnisafe.Agent('PPOLag', 'SafetyPointGoal1-v0', custom_cfgs=custom_cfgs)
agent.learn()