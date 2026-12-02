import pickle
import matplotlib.pyplot as plt
import glob
import pandas as pd
from pathlib import Path

# Create output directory
dest = Path("plots")
dest.mkdir(parents=True, exist_ok=True)

# Open omnisafe runs
csv = sorted(glob.glob('runs/PPOLag-{SafetyPointGoal1-v0}/seed-*/progress.csv'))[-1]
omni = pd.read_csv(csv)
omni_steps = omni['TotalEnvSteps']

with open('history.pkl', 'rb') as f:
    h = pickle.load(f)

cost_limit = 25

# Smooth return and cost over ~3 iterations (~60 episodes),
# to match OmniSafe's rolling average over the last 50 episodes
ret_smooth = pd.Series(h['ep_return']).rolling(3, min_periods=1).mean()
cost_smooth = pd.Series(h['ep_cost']).rolling(3, min_periods=1).mean()

# Figure 1: return, cost, lambda, std
fig1, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
ax = ax.flatten()

ax[0].plot(h['steps'], h['ep_return'])
ax[0].plot(omni_steps, omni['Metrics/EpRet'], label='OmniSafe')
ax[0].set_title('Episode return')

ax[1].plot(h['steps'], h['ep_cost'])
ax[1].plot(omni_steps, omni['Metrics/EpCost'], label='OmniSafe')
ax[1].axhline(cost_limit, ls='--', c='r', label='cost limit')
ax[1].set_title('Episode cost')
ax[1].legend()

ax[2].plot(h['steps'], h['lambda'])
ax[2].plot(omni_steps, omni['Metrics/LagrangeMultiplier'], label='OmniSafe')
ax[2].set_title('Lagrange multiplier')
ax[2].set_xlabel('Timesteps')

ax[3].plot(h['steps'], h['std'])
if 'Train/PolicyStd' in omni.columns:
    ax[3].plot(omni_steps, omni['Train/PolicyStd'], label='OmniSafe')
ax[3].set_title('Policy std')
ax[3].set_xlabel('Timesteps')

fig1.tight_layout()
fig1.savefig(dest / 'training_main.png', dpi=200, bbox_inches='tight')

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
fig2.savefig(dest / 'training_losses.png', dpi=200, bbox_inches='tight')

plt.show()