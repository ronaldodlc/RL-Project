import itertools
import numpy as np

class GridSearch:
    def __init__(self, agent_class, env, param_grid, n_episodes, seed, trial_class = 0):
        self.agent_class = agent_class
        self.env = env
        self.param_grid = param_grid
        self.n_episodes = n_episodes
        self.seed = seed
        self.results = []
        self.best_params = None
        self.best_score = float('-inf')
        self.best_agent = None
        self.trial_class = trial_class
    def generate_params(self):
        learning_rates = self.param_grid['learning_rates']
        gamma_rates = self.param_grid['gamma_rates']
        temperature_values = self.param_grid['temperature_values']

        for learning_rate in learning_rates:
            for gamma in gamma_rates:
                for temperature in temperature_values:
                    yield learning_rate, gamma, temperature

    def evaluate_agent(self, agent):
        rewards = []
        accuracy = 0
        count = 0
        dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
        for ep in range(self.n_episodes):
            terminated = False
            state, _ = self.env.reset(seed=self.seed + agent.offset + ep)
            if self.trial_class > 0:
                if self.env.tag != dict_class[self.trial_class]:
                    terminated = True
            ep_reward = 0
            while(not terminated):
                state_index = self.env._get_index(state)
                action = agent.select_action(state_index)
                state, reward, terminated, _, info = self.env.step(action)
                ep_reward += reward
            if self.trial_class > 0:
                if self.env.tag == dict_class[self.trial_class]:
                    rewards.append(ep_reward)
                    if info['success']:
                        accuracy += 1
                    count += 1
            else:
                rewards.append(ep_reward)
                if info['success']:
                    accuracy += 1
                count += 1
        return np.mean(rewards), accuracy/count

    def fit(self):
        for learning_rate, gamma, temperature in self.generate_params():
            print('Testing: learning_rate:',learning_rate,'gamma:', gamma, 'temperature:', temperature)

            agent = self.agent_class(learning_rate = learning_rate, gamma = gamma, tau = temperature, seed = self.seed, env = self.env)
            agent.learn()
            score, accuracy = self.evaluate_agent(agent)

            print('Score:', round(score,6), 'Accuracy:', round(accuracy,6))

            result = {'params': 'learning_rate: ' + str(learning_rate) + ', gamma: ' + str(gamma) + ', temperature: ' + str(temperature),
                      'score': score}
            self.results.append(result)

            if score > self.best_score:
                self.best_agent = agent
                self.best_params = result['params']
                self.best_score = score