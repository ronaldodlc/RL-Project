import numpy as np
import pandas as pd
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from models import QLearningAgent
import plots as plt
from tokentask import TokenTaskEnv
import os 

def train_model(agent, n_episodes = 50000):
    agent.learn(n_episodes)
    agent.save()
    reward_file = '../results/rewards/Reward' + agent.info() + '.png'
    plt.draw_rates(agent.results['reward_rate'], agent.results['accuracy_rate'], agent.results['average_steps'], agent.results['episodes'], agent.name, 'Episodes', 'Reward Rate', 'Accuracy Rate', 'Average Steps', False, reward_file)

def evaluate_model(agent):
    dt = []
    correct = []
    for ep in range(50000):
        terminated = False
        state, _ = agent.env.reset(seed=agent.seed + agent.offset + ep)
        while(not terminated):
            state_index = agent.env._get_index(state)
            action = agent.select_action(state_index)
            state, reward, terminated, _, info = agent.env.step(action)
        time = round(200 * (15 - state[2]) + 200/agent.env.steps * state[3] + random.gauss(0, 100))
        time = max(time,0)
        dt.append(time)
        if info['success']:
            correct.append(1)
        else:
            correct.append(0)
    return dt, correct
        
def generate_data(r_value, r_ratio, r_beta1, r_beta2, slow = True, steps = 4):
    env = TokenTaskEnv(slow=slow, steps=steps,  r_value=r_value, r_ratio=r_ratio, r_beta1=r_beta1, r_beta2=r_beta2)
    agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
    agent.learn()
    agent.save()
    dt, correct = evaluate_model(agent)
    dt = np.array(dt, dtype=np.int16)
    correct = np.array(correct, dtype=np.int8)
    path = '../models/r_value' + str(r_value) + 'r_ratio' + str(r_ratio) + 'r_beta1' + str(r_beta1) + 'r_beta2' + str(r_beta2) + 'slow' + str(slow)
    np.save(path + 'DT.npy', dt)
    np.save(path + 'Correct.npy', correct)

def generate_params():
    rr_list = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
    rv_list = [5, 7, 9, 11, 14, 17, 20, 24]
    rb_list = [0.5, 1, 1.5, 2, 4, 6, 8, 10]

    r_value = []
    r_ratio = []
    r_beta1 = []
    r_beta2 = []

    for i in rv_list:
        for j in rr_list:
            for k in rb_list:
                for l in rb_list:
                    r_value.append(i)
                    r_ratio.append(j)
                    r_beta1.append(k)
                    r_beta2.append(l)
    return r_value, r_ratio, r_beta1, r_beta2

def generate_random_df():
    r_value, r_ratio, r_beta1, r_beta2 = generate_params()
    matrix = []
    path = '../models/models_random.parquet.gzip'
    for i in range(len(r_value)): 
        matrix.append([r_value[i], r_ratio[i], r_beta1[i], r_beta2[i], False])
        matrix.append([r_value[i], r_ratio[i], r_beta1[i], r_beta2[i], True])
    df = pd.DataFrame(matrix, columns=['r_value', 'r_ratio', 'r_beta1', 'r_beta2' , 'slow'])
    df.to_parquet(path, compression='gzip')

def func(cores = 1):
    r_value_l, r_ratio_l, r_beta1_l, r_beta2_l = generate_params()
    for i in range(0, len(r_value_l), cores):
        slow = [x+1 > cores for x in range(cores*2)]
        r_value = r_value_l[i:i+cores] + r_value_l[i:i+cores]
        r_ratio = r_ratio_l[i:i+cores] + r_ratio_l[i:i+cores]
        r_beta1 = r_beta1_l[i:i+cores] + r_beta1_l[i:i+cores]
        r_beta2 = r_beta2_l[i:i+cores] + r_beta2_l[i:i+cores]
        with ProcessPoolExecutor(max_workers=cores*2) as executor:
           list(executor.map(generate_data, r_value, r_ratio, r_beta1, r_beta2, slow))

if __name__ == '__main__':
    cores = 1
    generate_random_df()