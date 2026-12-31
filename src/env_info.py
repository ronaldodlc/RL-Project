from tokentask import TokenTaskEnv
import pandas as pd
import models
import numpy as np

def save_info():
    env = TokenTaskEnv(slow=True, steps=4)
    agent = models.QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
    filepath = '../data/_episodes_50000_lrate_0.1_gamma_0.9_tau_1_steps_4_slow_True_rtime_2.75_rvalue_25_rdiscount_25_.npy'
    agent.load(filepath)
    matrix = []
    for ep in range(50000):
        terminated = False
        state, _ = env.reset(seed=agent.seed + agent.offset + ep)
        matrix.append([env.hit, env.tag, env.states_list])

    df = pd.DataFrame(matrix, columns=['CorrectChoice', 'Class', 'StateList'])
    df.to_parquet('../models/EnviromentInfo.parquet.gzip', compression='gzip')

def load_info():
    df = pd.read_parquet('../models/EnviromentInfo.parquet.gzip')
    print(df)
    print(df['Class'].value_counts())

#save_info()
load_info()