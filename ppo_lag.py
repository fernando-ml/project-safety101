import torch
import torch.nn as nn
import numpy as np
import safety_gymnasium
import matplotlib.pyplot as plt

from torch.optim import Adam
from torch.distributions import Normal

from network import FeedForwardNN

class PPOLag:

    def __init__(self, env):
        self.env = env
        self.obs_dim = env.observation_space.shape[0]
        self.act_dim = env.action_space.shape[0]
        self._init_hyperparameters()

        # STEP 1: Initialize actor and critic
        self.actor = FeedForwardNN(self.obs_dim, self.act_dim)
        self.critic = FeedForwardNN(self.obs_dim, 1)
        self.cost_critic = FeedForwardNN(self.obs_dim, 1)

        # Initialize the actor's standard deviation
        self.log_std = nn.Parameter(torch.full((self.act_dim,), -0.5))

        # Initialize the lagrangian in PPO-lag
        self.lagrange_param = nn.Parameter(torch.tensor(0.001))
        self.lambda_optim = Adam([self.lagrange_param], lr=0.035)


        # Initialize optimizers
        self.critic_optim = Adam(self.critic.parameters(), lr=self.lr)
        self.actor_optim = Adam(list(self.actor.parameters()) + [self.log_std], lr=self.lr)
        self.cost_critic_optim = Adam(self.cost_critic.parameters(), lr=self.lr)

        # Initialize history
        self.history = {
            'steps': [], 'ep_return': [], 'ep_cost': [],
            'lambda': [], 'std': [],
            'actor_loss': [], 'critic_loss': [], 'cost_critic_loss': []
        }

    def learn(self, timesteps):
        t_so_far = 0

        # STEP 2: Repeat for k = 0, 1, 2...
        while t_so_far < timesteps:

            # Collect batch data
            batch_obs, batch_acts, batch_log_probs, batch_advs, batch_returns, batch_cadvs, batch_creturns, batch_lens, batch_ep_costs, batch_ep_rews = self.rollout()

            # Calculate how many timesteps we collected this batch
            t_so_far += np.sum(batch_lens)

            # Update lambda once per iteration from the measured episode cost
            mean_ep_rew = np.mean(batch_ep_rews)
            mean_ep_cost = np.mean(batch_ep_costs)
            self.lambda_optim.zero_grad()
            (-self.lagrange_param * (mean_ep_cost - self.cost_limit)).backward()
            self.lambda_optim.step()
            with torch.no_grad():
                self.lagrange_param.clamp_(min=0.0)
            lam = self.lagrange_param.item()

            # STEP 5: Calculate advantage using GAE for everything
            A_r = (batch_advs - batch_advs.mean()) / (batch_advs.std() + 1e-10)
            c_std = batch_cadvs.std()
            A_c = (batch_cadvs - batch_cadvs.mean()) / (c_std + 1e-3) if c_std > 1e-3 else torch.zeros_like(batch_cadvs)
            A_k = (A_r - lam * A_c) / (1 + lam)

            n = batch_obs.shape[0]

            for _ in range(self.epochs_per_iteration):

                for mb in self.get_minibatch_indices(n):

                    # Pull out just this chunk's data
                    obs = batch_obs[mb]
                    acts = batch_acts[mb]
                    old_log_probs = batch_log_probs[mb]
                    adv = A_k[mb]
                    returns = batch_returns[mb]
                    creturns = batch_creturns[mb]

                    # Calculate pi_theta(a_t | s_t)
                    V, curr_log_probs = self.evaluate(obs, acts)
                    V_c = self.cost_critic(obs).squeeze(-1)

                    # Calculate ratios, undoes the log probs
                    ratios = torch.exp(curr_log_probs - old_log_probs)

                    # Calculate surrogate losses
                    surr1 = ratios * adv
                    surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * adv

                    actor_loss = (-torch.min(surr1, surr2)).mean()
                    critic_loss = nn.MSELoss()(V, returns)
                    cost_critic_loss = nn.MSELoss()(V_c, creturns)

                    # Calculate gradients and perform backward propagation for actor network
                    self.actor_optim.zero_grad()
                    actor_loss.backward()
                    self.actor_optim.step()

                    # Calculate gradients and perform backward propagation for reward critic network    
                    self.critic_optim.zero_grad()    
                    critic_loss.backward()    
                    self.critic_optim.step()

                    # Calculate gradients and perform backward propagation for cost critic network
                    self.cost_critic_optim.zero_grad()
                    cost_critic_loss.backward()
                    self.cost_critic_optim.step()

            print(f"steps {t_so_far} | reward {mean_ep_rew:.1f} | ep cost {mean_ep_cost:.1f} | lambda {lam:.3f} | "
                  f"std {torch.exp(self.log_std).mean().item():.3f} | A_c std {batch_cadvs.std().item():.4f} | "
                f"cost critic loss {cost_critic_loss.item():.3f}")

            self.history['steps'].append(t_so_far)
            self.history['ep_return'].append(np.mean(batch_ep_rews))
            self.history['ep_cost'].append(mean_ep_cost)
            self.history['lambda'].append(self.lagrange_param)
            self.history['std'].append(torch.exp(self.log_std).mean().item())
            self.history['actor_loss'].append(actor_loss.item())
            self.history['critic_loss'].append(critic_loss.item())
            self.history['cost_critic_loss'].append(cost_critic_loss.item())

    # Takes in batched states and batched actions
    # Outputs the current critic's value and current actor's value
    def evaluate(self, batch_obs, batch_acts):
        V = self.critic(batch_obs).squeeze(-1)

        # Calculate log probs of batch actions using most recent actor network
        mean = self.actor(batch_obs)
        dist = Normal(mean, torch.exp(self.log_std))
        log_probs = dist.log_prob(batch_acts).sum(-1)

        return V, log_probs

    # Collects experience. Stores 
    def rollout(self):
        # Batch data
        batch_obs = []              # batch observations
        batch_acts = []             # batch actions
        batch_log_probs = []        # log probs of each action
        batch_rews = []             # batch rewards (list of lists)
        batch_vals = []             # batch reward values predicted by reward critic
        batch_last_vals = []        # last reward value in the batch predicted by reward critic (GAE)
        batch_ep_rews = []          # total reward for an episode
        batch_costs = []            # batch costs (list of lists)
        batch_cvals = []            # batch cost values predicted by cost critic
        batch_last_cvals = []       # last cost value in the batch predicted by cost critic
        batch_ep_costs = []         # total cost for an episode
        batch_lens = []             # episodic lengths in batch

        # Number of timesteps run so far this batch
        t = 0
        while t < self.timesteps_per_batch:
            # Rewards this episode
            ep_rews, ep_vals = [], []
            ep_costs, ep_cvals = [], []
            obs, info = self.env.reset()
            done = False

            for ep_t in range(self.max_timesteps_per_episode):
                # Increment timesteps ran this batch so far
                t += 1

                # Collect observation
                batch_obs.append(obs)
                obs_t = torch.tensor(obs, dtype=torch.float)

                # Critic prediction for GAE
                with torch.no_grad():
                    ep_vals.append(self.critic(obs_t).item())
                    ep_cvals.append(self.cost_critic(obs_t).item())

                action, log_prob = self.get_action(obs)
                obs, rew, cost, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
  
                # Collect reward, action, and log prob
                ep_rews.append(rew)
                ep_costs.append(cost)
                batch_acts.append(action)
                batch_log_probs.append(log_prob)

                if done:
                    break

            if terminated:
                last_val = 0.0
                last_cval = 0.0
            else:
                obs_t = torch.tensor(obs, dtype=torch.float)
                with torch.no_grad():
                    last_val = self.critic(obs_t).item()
                    last_cval = self.cost_critic(obs_t).item()

            # Collect episodic length and rewards
            batch_lens.append(ep_t + 1) # plus 1 because timestep starts at 0
            batch_rews.append(ep_rews)
            batch_vals.append(ep_vals)
            batch_last_vals.append(last_val)
            batch_ep_rews.append(sum(ep_rews))
            batch_costs.append(ep_costs)
            batch_cvals.append(ep_cvals)
            batch_last_cvals.append(last_cval)
            batch_ep_costs.append(sum(ep_costs)) 
        
        # Reshape data as tensors in the shape specified before returning
        batch_obs = torch.tensor(np.array(batch_obs), dtype=torch.float)
        batch_acts = torch.tensor(np.array(batch_acts), dtype=torch.float)
        batch_log_probs = torch.tensor(np.array(batch_log_probs), dtype=torch.float)

        # STEP 4: Compute GAE
        batch_advs, batch_returns = self.compute_gae(batch_rews, batch_vals, batch_last_vals)
        batch_cadvs, batch_creturns = self.compute_gae(batch_costs, batch_cvals, batch_last_cvals)

        # Return the batch data
        return batch_obs, batch_acts, batch_log_probs, batch_advs, batch_returns, batch_cadvs, batch_creturns, batch_lens, batch_ep_costs, batch_ep_rews

    # Samples an action from the actor's current policy
    def get_action(self, obs):
        mean = self.actor(obs)
        dist = Normal(mean, torch.exp(self.log_std))
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action.detach().numpy(), log_prob.item()

    # Shuffles the indices and gives it to you in chunks of 64
    def get_minibatch_indices(self, n):
        idx = torch.randperm(n)
        chunks = []
        for start in range(0, n, self.minibatch_size):
            end = start + self.minibatch_size
            chunks.append(idx[start:end])
        return chunks

    # Computes GAE, returns advantages at each timestep and return (advantage + V(s))
    def compute_gae(self, batch_rews, batch_vals, batch_last_vals):
        batch_advs = []
        batch_returns = []

        for ep in reversed(range(len(batch_rews))):
            ep_rews = batch_rews[ep]
            ep_vals = batch_vals[ep]
            gae = 0
            next_val = batch_last_vals[ep]

            for i in reversed(range(len(ep_rews))):
                delta = ep_rews[i] + self.gamma * next_val - ep_vals[i]
                gae = delta + self.gamma * self.lam * gae
                batch_advs.insert(0, gae)
                batch_returns.insert(0, gae + ep_vals[i])
                next_val = ep_vals[i]

        batch_advs = torch.tensor(batch_advs, dtype=torch.float)
        batch_returns = torch.tensor(batch_returns, dtype=torch.float)
        return batch_advs, batch_returns

    def _init_hyperparameters(self):
        self.timesteps_per_batch = 20000            # timesteps per batch
        self.max_timesteps_per_episode = 1500       # timesteps per episode
        self.gamma = 0.99                           # discount factor
        self.epochs_per_iteration = 10              # epochs per iteration
        self.minibatch_size = 64                    # minibatch size
        self.clip = 0.2                             # epsilon
        self.lr = 0.0003                            # learning rate
        self.lam = 0.95                             # GAE estimator
        self.cost_limit = 25                        # cost limit
        self.lambda_lr = 0.001                      # learning rate for lagrangian

env = safety_gymnasium.make('SafetyPointGoal1-v0')
model = PPOLag(env)
model.learn(2000000)

# Test it out
env = safety_gymnasium.make("SafetyPointGoal1-v0", render_mode="human")
obs, _ = env.reset()

for i in range(10000):
    with torch.no_grad():
        action = model.actor(torch.tensor(obs, dtype=torch.float)).numpy()
    obs, rew, cost, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break

h = model.history
fig, ax = plt.subplots(4, 2, figsize=(12, 12), sharex=True)
ax = ax.flatten()

ax[0].plot(h['steps'], h['ep_return']);        ax[0].set_title('Episode return')
ax[1].plot(h['steps'], h['ep_cost'])
ax[1].axhline(model.cost_limit, ls='--', c='r'); ax[1].set_title('Episode cost (dashed = limit)')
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