import torch
import torch.nn as nn
import numpy as np
import safety_gymnasium

from torch.optim import Adam
from torch.distributions import MultivariateNormal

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

        # Initialize optimizers
        self.critic_optim = Adam(self.critic.parameters(), lr=self.lr)
        self.actor_optim = Adam(self.actor.parameters(), lr=self.lr)

        # Create covariance matrices
        self.cov_var = torch.full(size=(self.act_dim,), fill_value=0.5)
        self.cov_mat = torch.diag(self.cov_var)

    def learn(self, timesteps):
        t_so_far = 0

        # STEP 2: Repeat for k = 0, 1, 2...
        while t_so_far < timesteps:
            
            batch_obs, batch_acts, batch_log_probs, batch_advs, batch_returns, batch_lens = self.rollout()

            # Calculate how many timesteps we collected this batch
            t_so_far += np.sum(batch_lens)

            # Calculate V_(phi, k)
            V, _ = self.evaluate(batch_obs, batch_acts)

            # STEP 5: Calculate advantage using GAE
            A_k = (batch_advs - batch_advs.mean()) / (batch_advs.std() + 1e-10)

            for _ in range(self.epochs_per_iteration):

                # Calculate pi_theta(a_t | s_t)
                V, curr_log_probs = self.evaluate(batch_obs, batch_acts)

                # Calculate ratios
                ratios = torch.exp(curr_log_probs - batch_log_probs)

                # Calculate surrogate losses
                surr1 = ratios * A_k
                surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * A_k

                actor_loss = (-torch.min(surr1, surr2)).mean()
                critic_loss = nn.MSELoss()(V, batch_returns)

                # Calculate gradients and perform backward propagation for actor network
                self.actor_optim.zero_grad()
                actor_loss.backward()
                self.actor_optim.step()

                # Calculate V_phi and pi_theta(a_t | s_t)    
                V, curr_log_probs = self.evaluate(batch_obs, batch_acts)
                
                # Calculate gradients and perform backward propagation for critic network    
                self.critic_optim.zero_grad()    
                critic_loss.backward()    
                self.critic_optim.step()

    # Takes in batched states and batched actions
    # Outputs the current critic's value and current actor's value
    def evaluate(self, batch_obs, batch_acts):
        V = self.critic(batch_obs).squeeze()

        # Calculate log probs of batch actions using most recent actor network
        mean = self.actor(batch_obs)
        dist = MultivariateNormal(mean, self.cov_mat)
        log_probs = dist.log_prob(batch_acts)

        return V, log_probs

    # Collects experience. Stores 
    def rollout(self):
        # Batch data
        batch_obs = []              # batch observations
        batch_acts = []             # batch actions
        batch_log_probs = []        # log probs of each action
        batch_rews = []             # batch rewards (list of lists)
        batch_vals = []             # batch values predicted by critic
        batch_last_vals = []        # last value in the batch predicted by critic
        batch_lens = []             # episodic lengths in batch

        # Number of timesteps run so far this batch
        t = 0
        while t < self.timesteps_per_batch:
            # Rewards this episode
            ep_rews = []
            ep_vals = []
            obs, info = self.env.reset()
            done = False

            for ep_t in range(self.max_timesteps_per_episode):
                # Increment timesteps ran this batch so far
                t += 1

                # Collect observation
                batch_obs.append(obs)

                # Critic prediction for GAE
                with torch.no_grad():
                    val = self.critic(torch.tensor(obs, dtype=torch.float)).item()
                ep_vals.append(val)

                action, log_prob = self.get_action(obs)
                obs, rew, cost, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
  
                # Collect reward, action, and log prob
                ep_rews.append(rew)
                batch_acts.append(action)
                batch_log_probs.append(log_prob)

                if done:
                    break

            if terminated:
                last_val = 0.0
            else:
                with torch.no_grad():
                    last_val = self.critic(torch.tensor(obs, dtype=torch.float)).item()

            # Collect episodic length and rewards
            batch_lens.append(ep_t + 1) # plus 1 because timestep starts at 0
            batch_rews.append(ep_rews)
            batch_vals.append(ep_vals)
            batch_last_vals.append(last_val)

        
        # Reshape data as tensors in the shape specified before returning
        batch_obs = torch.tensor(np.array(batch_obs), dtype=torch.float)
        batch_acts = torch.tensor(np.array(batch_acts), dtype=torch.float)
        batch_log_probs = torch.tensor(np.array(batch_log_probs), dtype=torch.float)

        # STEP 4: Compute rewards-to-go
        batch_advs, batch_returns = self.compute_gae(batch_rews, batch_vals, batch_last_vals)

        # Return the batch data
        return batch_obs, batch_acts, batch_log_probs, batch_advs, batch_returns, batch_lens

    # Samples an action from the actor's current policy
    def get_action(self, obs):
        mean = self.actor(obs)
        dist = MultivariateNormal(mean, self.cov_mat)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.detach().numpy(), log_prob.detach()

    # Computes GAE, returns advantages at each timestep and return (advantage + V(s))
    def compute_gae(self, batch_rews, batch_vals, batch_last_vals):
        batch_advs = []
        batch_returns = []

        for ep_rews, ep_vals, last_val in zip(batch_rews, batch_vals, batch_last_vals):
            gae = 0
            next_val = last_val
            for i in reversed(range(len(ep_rews))):
                delta = ep_rews[i] + self.gamma * next_val - ep_vals[i]
                gae = delta + self.gamma * self.lam * gae
                batch_advs.append(gae)
                batch_returns.append(gae + ep_vals[i])
                next_val = ep_vals[i]
        batch_advs = torch.tensor(batch_advs, dtype=torch.float)
        batch_returns = torch.tensor(batch_returns, dtype=torch.float)
        return batch_advs, batch_returns

    
    def compute_rtgs(self, batch_rews):
        batch_rtgs = []
        for ep_rews in reversed(batch_rews):
            discounted_reward = 0
            for rew in reversed(ep_rews):
                discounted_reward = rew + discounted_reward * self.gamma
                batch_rtgs.insert(0, discounted_reward)
        batch_rtgs = torch.tensor(batch_rtgs, dtype=torch.float)
        return batch_rtgs

    def _init_hyperparameters(self):
        self.timesteps_per_batch = 4800             # timesteps per batch
        self.max_timesteps_per_episode = 1500       # timesteps per episode
        self.gamma = 0.95                           # discount factor
        self.epochs_per_iteration = 5               # epochs per iteration
        self.clip = 0.2                             # epsilon, recommended by paper
        self.lr = 0.005                             # learning rate
        self.lam = 0.95                             # GAE estimator

env = safety_gymnasium.make('SafetyPointGoal1-v0')
model = PPOLag(env)
model.learn(500000)

# Test it out
env = safety_gymnasium.make("SafetyPointGoal1-v0", render_mode="human")
obs, _ = env.reset()

for i in range(10000):
    action, log_prob = model.get_action(obs)
    obs, rew, cost, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break