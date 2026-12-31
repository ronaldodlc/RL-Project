import numpy as np
import random
import pickle
import math

class QLearningAgent:

    def __init__(self, learning_rate = 0.1, gamma = 0.99, tau = 1, seed = 42, env = None):
        self.name = 'Q-Learning'
        self.env = env
        self.q_table = np.zeros((136*self.env.steps,3))
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.offset = 0
        self.seed = seed
        self.results = {'steps': 0, 
                        'successful_episodes': 0, 
                        'total_reward': 0, 
                        'reward_rate': [],
                        'accuracy_rate': [],
                        'average_steps': [],
                        'episodes': [],
                        'total_reward_easy': 0, 
                        'reward_rate_easy': [],
                        'episodes_easy': [],
                        'total_episodes_easy': 0,
                        'total_reward_ambiguous': 0, 
                        'reward_rate_ambiguous': [],
                        'episodes_ambiguous': [],
                        'total_episodes_ambiguous': 0,
                        'total_reward_misleading': 0, 
                        'reward_rate_misleading': [],
                        'episodes_misleading': [],
                        'total_episodes_misleading': 0,}
        self.histogram = {'all': np.zeros(16*self.env.steps), 
                          'easy': np.zeros(16*self.env.steps),
                          'ambiguous': np.zeros(16*self.env.steps),
                          'misleading': np.zeros(16*self.env.steps)}
        random.seed(seed)

    def select_action(self, state_index):
        probabilities = np.exp(self.q_table[state_index]/self.tau) / np.sum(np.exp(self.q_table[state_index]/self.tau))
        return random.choices([0,1,2], weights=probabilities)[0]# 0 - Left, 1 - Right, 2 - Do Nothing

    def update(self, state_index, action, reward, next_state_index, terminated):
        q_value = self.q_table[state_index, action]
        if terminated:
            target = reward
        else:
            target = (reward + self.gamma * max(self.q_table[next_state_index]))
        self.q_table[state_index, action] = q_value + self.learning_rate * (target - q_value)

    def update_results(self, state, reward, success, tag, ep):
        if success:
            self.results['successful_episodes'] += 1
        self.results['total_reward'] += reward
        self.results['steps'] += (15 - state[2]) * self.env.steps + state[3]
        self.histogram['all'][(15 - state[2]) * self.env.steps + state[3]] += 1
        self.histogram[tag][(15 - state[2]) * self.env.steps + state[3]] += 1
        self.results['total_reward_' + tag] += reward
        self.results['total_episodes_' + tag] += 1

        if ep % 100 == 0:
            self.results['reward_rate'].append(self.results['total_reward'] / (ep + 1))
            self.results['accuracy_rate'].append(self.results['successful_episodes'] / (ep + 1))
            self.results['average_steps'].append(self.results['steps'] / (ep + 1))
            self.results['episodes'].append(ep)
            self.results['reward_rate_' + tag].append(self.results['total_reward_' + tag] / self.results['total_episodes_' + tag])
            self.results['episodes_' + tag].append(self.results['total_episodes_' + tag])

    def learn(self, n_episodes = 50000):
        for ep in range(n_episodes):
            terminated = False
            state, _ = self.env.reset(seed=self.seed + self.offset + ep)
            ep_reward = 0
            while(not terminated):
                state_index = self.env._get_index(state)
                action = self.select_action(state_index)
                next_state, reward, terminated, _, info = self.env.step(action)
                next_state_index = self.env._get_index(next_state)
                self.update(state_index=state_index, action=action, reward=reward, next_state_index=next_state_index, terminated=terminated)
                state = next_state
                ep_reward += reward
            self.update_results(state, ep_reward, info['success'], info['tag'], ep)
        self.offset = n_episodes

    def save(self, id = ''):
        filename = '_episodes_' + str(self.offset) + '_lrate_' + str(self.learning_rate) + '_gamma_' + str(self.gamma) + \
                   '_tau_' + str(self.tau) + '_steps_' + str(self.env.steps) + '_slow_' + str(self.env.slow) + '_rvalue_' + str(self.env.r_value) + \
                   '_rratio_' + str(self.env.r_ratio) + '_rbeta1_' + str(self.env.r_beta1)  + '_rbeta2_' + str(self.env.r_beta2) + '_' + id + '.npy'   

        np.save('../data/' + filename, self.q_table)

        with open('../data/' +filename.split('.npy')[0]+'.pkl', "wb") as f:
            pickle.dump(random.getstate(), f)

    def load(self, filepath):
        split = filepath.split('_')
        self.offset = int(split[2])
        self.learning_rate = float(split[4])
        self.gamma = float(split[6])
        self.tau = int(split[8])
        self.env._set_steps(int(split[10]))
        self.env._set_slow(split[12] == 'True')

        self.q_table = np.load(filepath)

        with open(filepath.split('.npy')[0]+'.pkl', "rb") as f:
            random_state = pickle.load(f)

        random.setstate(random_state)

    def info(self):
        filename = 'episodes' + str(self.offset) + 'lrate' + str(self.learning_rate) + 'gamma' + str(self.gamma) + \
                           'tau' + str(self.tau) + 'steps' + str(self.env.steps) + 'slow' + str(self.env.slow) + 'rtime' + str(self.env.r_time) + \
                           'rvalue' + str(self.env.r_value) + 'rdiscount' + str(self.env.r_discount)
        return filename
    
class DoubleQLearningAgent:

    def __init__(self, learning_rate = 0.1, gamma = 0.99, tau = 1, seed = 42, env = None):
        self.name = 'Double Q-Learning'
        self.q1_table = np.zeros((136,3))
        self.q2_table = np.zeros((136,3))
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.seed = seed
        self.env = env
        self.results = {'steps': 0, 
                        'successful_episodes': 0, 
                        'total_reward': 0, 
                        'reward_rate': [],
                        'accuracy_rate': [],
                        'average_steps': [],
                        'episodes': []}

        random.seed(seed)

    def select_action(self, state_index):
        probabilities = np.exp((self.q1_table[state_index] + self.q2_table[state_index])/self.tau) / np.exp((self.q1_table[state_index] + self.q2_table[state_index])/self.tau)
        return random.choices([0,1,2], weights=probabilities)[0]# 0 - Left, 1 - Right, 2 - Do Nothing

    def update(self, state_index, action, reward, next_state_index, terminated):
        q1_value = self.q1_table[state_index, action]
        q2_value = self.q2_table[state_index, action]
        if terminated:
            target1 = reward
            target2 = reward
        else:
            target1 = reward + self.gamma * self.q1_table[next_state_index, np.argmax(self.q2_table[next_state_index])]
            target2 = reward + self.gamma * self.q2_table[next_state_index, np.argmax(self.q1_table[next_state_index])]
        if random.randint(0,1):
            self.q1_table[state_index, action] = q1_value + self.learning_rate * (target1 - q1_value)
        else:
            self.q2_table[state_index, action] = q2_value + self.learning_rate * (target2 - q2_value)

    def update_results(self, state, reward, success, ep):
        if success:
            self.results['successful_episodes'] += 1
        self.results['total_reward'] += reward
        self.results['steps'] += 15 - state[2]

        if ep % 100 == 0:
            self.results['reward_rate'].append(self.results['total_reward'] / (ep + 1))
            self.results['accuracy_rate'].append(self.results['successful_episodes'] / (ep + 1))
            self.results['average_steps'].append(self.results['steps'] / (ep + 1))
            self.results['episodes'].append(ep)

    def learn(self, total_episodes = 50000):
        sum16 = [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120]
        for ep in range(total_episodes):
            terminated = False
            state, _ = self.env.reset(seed=self.seed + ep)
            while(not terminated):
                state_index = sum16[15 - state[2]] + state[0]
                action = self.select_action(state_index)
                next_state, reward, terminated, _, info = self.env.step(action)
                next_state_index = sum16[15 - next_state[2]] + next_state[0]
                self.update(state_index=state_index, action=action, reward=reward, next_state_index=next_state_index, terminated=terminated)
                state = next_state
            self.update_results(state, reward, info['success'], ep)

class SarsaAgent:

    def __init__(self, learning_rate = 0.1, gamma = 0.99, tau = 1, seed = 42, env = None):
        self.name = 'Sarsa'
        self.q_table = np.zeros((136,3))
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.seed = seed
        self.env = env
        self.results = {'steps': 0, 
                        'successful_episodes': 0, 
                        'total_reward': 0, 
                        'reward_rate': [],
                        'accuracy_rate': [],
                        'average_steps': [],
                        'episodes': []}

        random.seed(seed)

    def select_action(self, state_index):
        probabilities = np.exp(self.q_table[state_index]/self.tau) / np.sum(np.exp(self.q_table[state_index]/self.tau))
        return random.choices([0,1,2], weights=probabilities)[0]# 0 - Left, 1 - Right, 2 - Do Nothing

    def update(self, state_index, action, reward, next_state_index, next_action, terminated):
        q_value = self.q_table[state_index, action]
        if terminated:
            target = reward
        else:
            target = (reward + self.gamma * self.q_table[next_state_index, next_action])
        self.q_table[state_index, action] = q_value + self.learning_rate * (target - q_value)

    def update_results(self, state, reward, success, ep):
        if success:
            self.results['successful_episodes'] += 1
        self.results['total_reward'] += reward
        self.results['steps'] += 15 - state[2]

        if ep % 100 == 0:
            self.results['reward_rate'].append(self.results['total_reward'] / (ep + 1))
            self.results['accuracy_rate'].append(self.results['successful_episodes'] / (ep + 1))
            self.results['average_steps'].append(self.results['steps'] / (ep + 1))
            self.results['episodes'].append(ep)

    def learn(self, total_episodes = 50000):
        sum16 = [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120]
        for ep in range(total_episodes):
            terminated = False
            state, _ = self.env.reset(seed=self.seed + ep)
            state_index = sum16[15 - state[2]] + state[0]
            action = self.select_action(state_index)
            while(not terminated):
                next_state, reward, terminated, _, info = self.env.step(action)
                next_state_index = sum16[15 - next_state[2]] + next_state[0]
                next_action = self.select_action(next_state_index)
                self.update(state_index=state_index, action=action, reward=reward, next_state_index=next_state_index, next_action=next_action, terminated=terminated)
                state = next_state
                state_index = sum16[15 - state[2]] + state[0]
                action = next_action
            self.update_results(state, reward, info['success'], ep)

class ExpectedSarsaAgent:

    def __init__(self, learning_rate = 0.1, gamma = 0.99, tau = 1, seed = 42, env = None):
        self.name = 'Expected Sarsa'
        self.q_table = np.zeros((136,3))
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.seed = seed
        self.env = env
        self.results = {'steps': 0, 
                        'successful_episodes': 0, 
                        'total_reward': 0, 
                        'reward_rate': [],
                        'accuracy_rate': [],
                        'average_steps': [],
                        'episodes': []}

        random.seed(seed)

    def select_action(self, state_index):
        probabilities = np.exp(self.q_table[state_index]/self.tau) / np.sum(np.exp(self.q_table[state_index]/self.tau))
        return random.choices([0,1,2], weights=probabilities)[0]# 0 - Left, 1 - Right, 2 - Do Nothing

    def update(self, state_index, action, reward, next_state_index, terminated):
        q_value = self.q_table[state_index, action]
        if terminated:
            target = reward
        else:
            probabilities = np.power(math.e, self.q_table[next_state_index]/self.tau) / np.sum(np.power(math.e, self.q_table[next_state_index]/self.tau))
            target = (reward + self.gamma * np.sum(probabilities * self.q_table[next_state_index]))
        self.q_table[state_index, action] = q_value + self.learning_rate * (target - q_value)

    def update_results(self, state, reward, success, ep):
        if success:
            self.results['successful_episodes'] += 1
        self.results['total_reward'] += reward
        self.results['steps'] += 15 - state[2]

        if ep % 100 == 0:
            self.results['reward_rate'].append(self.results['total_reward'] / (ep + 1))
            self.results['accuracy_rate'].append(self.results['successful_episodes'] / (ep + 1))
            self.results['average_steps'].append(self.results['steps'] / (ep + 1))
            self.results['episodes'].append(ep)

    def learn(self, total_episodes = 50000):
        sum16 = [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120]
        for ep in range(total_episodes):
            terminated = False
            state, _ = self.env.reset(seed=self.seed + ep)
            state_index = sum16[15 - state[2]] + state[0]
            action = self.select_action(state_index)
            while(not terminated):
                next_state, reward, terminated, _, info = self.env.step(action)
                next_state_index = sum16[15 - next_state[2]] + next_state[0]
                next_action = self.select_action(next_state_index)
                self.update(state_index=state_index, action=action, reward=reward, next_state_index=next_state_index, terminated=terminated)
                state = next_state
                state_index = sum16[15 - state[2]] + state[0]
                action = next_action
            self.update_results(state, reward, info['success'], ep)