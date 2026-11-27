import pickle
import matplotlib.pyplot as plt

with open('history.pkl', 'rb') as f:
    h = pickle.load(f)

cost_limit = 25

# Figure 1: return, cost, lambda, std
fig1, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
ax = ax.flatten()

ax[0].plot(h['steps'], h['ep_return'])
ax[0].set_title('Episode return')

ax[1].plot(h['steps'], h['ep_cost'])
ax[1].axhline(cost_limit, ls='--', c='r', label='cost limit')
ax[1].set_title('Episode cost')
ax[1].legend()

ax[2].plot(h['steps'], h['lambda'])
ax[2].set_title('Lagrange multiplier')
ax[2].set_xlabel('Timesteps')

ax[3].plot(h['steps'], h['std'])
ax[3].set_title('Policy std')
ax[3].set_xlabel('Timesteps')

fig1.tight_layout()
fig1.savefig('training_main.png', dpi=200, bbox_inches='tight')

# Figure 2: the three losses
fig2, ax2 = plt.subplots(1, 3, figsize=(14, 4), sharex=True)

ax2[0].plot(h['steps'], h['critic_loss'])
ax2[0].set_title('Reward critic loss')

ax2[1].plot(h['steps'], h['cost_critic_loss'])
ax2[1].set_title('Cost critic loss')

ax2[2].plot(h['steps'], h['actor_loss'])
ax2[2].set_title('Actor loss')

for a in ax2:
    a.set_xlabel('Timesteps')

fig2.tight_layout()
fig2.savefig('training_losses.png', dpi=200, bbox_inches='tight')

plt.show()