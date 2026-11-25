import pickle
import matplotlib.pyplot as plt

with open('history.pkl', 'rb') as f:
    h = pickle.load(f)

cost_limit = 25

fig, ax = plt.subplots(4, 2, figsize=(12, 12), sharex=True)
ax = ax.flatten()

ax[0].plot(h['steps'], h['ep_return']);        ax[0].set_title('Episode return')
ax[1].plot(h['steps'], h['ep_cost'])
ax[1].axhline(cost_limit, ls='--', c='r');     ax[1].set_title('Episode cost (dashed = limit)')
ax[2].plot(h['steps'], h['lambda']);           ax[2].set_title('Lambda')
ax[3].plot(h['steps'], h['std']);              ax[3].set_title('Policy std')
ax[4].plot(h['steps'], h['actor_loss']);       ax[4].set_title('Actor loss')
ax[5].plot(h['steps'], h['critic_loss']);      ax[5].set_title('Reward critic loss')
ax[6].plot(h['steps'], h['cost_critic_loss']); ax[6].set_title('Cost critic loss')

for a in ax[-2:]:
    a.set_xlabel('Timesteps')
plt.tight_layout()
plt.savefig('training.png')
plt.show()