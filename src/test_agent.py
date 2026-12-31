import gymnasium as gym
from tokentask import TokenTaskEnv
import random
import models
import plots as plt
import numpy as np

steps = 1
r_factor = 1
r_value = 10
env = TokenTaskEnv(slow=False, steps=steps)
episodes = 50000
learning_rate = 0.1
gamma = 0.9
temperature = 1
agent = models.QLearningAgent(seed=43, env=env, learning_rate=learning_rate, gamma=gamma, tau=temperature)
filepath = '../data/_episodes_100000_lrate_0.1_gamma_0.9872585449014338_tau_1_steps_4_slow_True_.npy'
loaded = False
if loaded:
    episodes = 0
    agent.load(filepath)
else:
    agent.learn(episodes)
    agent.save()
id = 'x4'
filename = '_episodes' + str(episodes + agent.offset) + 'lrate' + str(agent.learning_rate) + 'gamma' + str(agent.gamma) + 'tau' + str(agent.tau) + 'steps' + str(agent.env.steps) + 'slow' + str(agent.env.slow) + id + '.png'   
reward_file = '../results/rewards/Reward' + filename
hist_file = '../results/histograms/Histogram' + filename
print(hist_file)
show = True
show_conv = True
if(not loaded):
    results = agent.results
    reward_rate = results['reward_rate']
    accuracy_rate = results['accuracy_rate']
    average_steps = results['average_steps']
    eps = results['episodes']
    print(agent.name, 'reward:', results['total_reward']/episodes, 'steps:', (results['steps']/episodes)/steps, 'accuracy:',results['successful_episodes']/episodes, 'total_episodes:', episodes)
    plt.draw_rates(reward_rate, accuracy_rate, average_steps, eps, agent.name, 'Episodes', 'Reward Rate', 'Accuracy Rate', 'Average Steps', show_conv, reward_file)
    #plt.draw_histograms(agent.histogram['all'], agent.histogram['easy'], agent.histogram['ambiguous'], agent.histogram['misleading'])
if(True):
    n_episodes = 50000
    histogram = {'all': np.zeros(3600), 
                'easy': np.zeros(3600),
                'ambiguous': np.zeros(3600),
                'misleading': np.zeros(3600), 
                'err_easy': np.zeros(3600),
                'err_ambiguous': np.zeros(3600),
                'err_misleading': np.zeros(3600)}
    reward_rate = 0
    accuracy = 0
    st = steps
    steps = 0
    for ep in range(n_episodes):
        terminated = False
        state, _ = env.reset(seed=agent.seed + episodes + agent.offset + ep)
        while not terminated:
            state_index = env._get_index(state)
            action = agent.select_action(state_index)
            state, reward, terminated, _, info = env.step(action)
        #print(state, (15 - state[2]) * env.steps + state[3], reward, info['success'], info['tag'])
        reward_rate += reward
        steps += (15 - state[2]) * env.steps + state[3]
        noise = round(random.gauss(0, 100))
        time = round(200 * (15 - state[2]) + 200/env.steps * state[3] + noise)
        time = min(time,3599)
        if info['success']:
            accuracy += 1
        else:
            histogram['err_' + info['tag']][time] += 1
        histogram['all'][time] += 1
        histogram[info['tag']][time] += 1
    print('Reward Rate:', reward_rate/n_episodes, 'Accuracy:', accuracy/n_episodes, 'Mean Steps:', (steps/n_episodes)/st)
    x = [i for i in range(3600)]
    print(np.sum([histogram['easy'], histogram['ambiguous'], histogram['misleading']]))
    plt.draw_histogram([histogram['easy'], histogram['ambiguous'], histogram['misleading']], x, 10, show, hist_file)
    #plt.draw_histograms(histogram['all']/n_episodes, histogram['easy']/n_episodes, histogram['ambiguous']/n_episodes, histogram['misleading']/n_episodes)
    plt.draw_histograms_error(histogram['easy'], histogram['ambiguous'], histogram['misleading'], histogram['err_easy'], histogram['err_ambiguous'], histogram['err_misleading'], x, show, hist_file)
    plt.draw_histograms_error_smooth(histogram['easy'], histogram['ambiguous'], histogram['misleading'], histogram['err_easy'], histogram['err_ambiguous'], histogram['err_misleading'], x, show, hist_file)

