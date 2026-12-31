import pandas as pd
import numpy as np
from PIL import Image
import plots as plt
from models import QLearningAgent
from finetune import GridSearch
from tokentask import TokenTaskEnv
from scipy.stats import gaussian_kde
from scipy.stats import norm
import os
import random 

def search_best_params(monkey = 1, slow = True):
    m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best_3classes.parquet.gzip'
    df = pd.read_parquet(m_path)
    df_min = df.groupby(['RewardValue','RewardRatio'])[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].min().reset_index()
    df_min['KSdistance'] = df_min[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].sum(axis=1)
    best = df_min.loc[df_min['KSdistance'].idxmin()]
    df_best = df[(df['RewardValue'] == best['RewardValue']) & (df['RewardRatio'] == best['RewardRatio'])]
    beta_easy = df_best.loc[df_best['KSdistance_easy'] == best['KSdistance_easy'], ['RewardBeta1', 'RewardBeta2', 'Mu_easy', 'Sigma_easy']]
    beta_ambi = df_best.loc[df_best['KSdistance_ambiguous'] == best['KSdistance_ambiguous'], ['RewardBeta1', 'RewardBeta2', 'Mu_ambiguous', 'Sigma_ambiguous']]
    beta_misl = df_best.loc[df_best['KSdistance_misleading'] == best['KSdistance_misleading'], ['RewardBeta1', 'RewardBeta2', 'Mu_misleading', 'Sigma_misleading']]
    print(best)
    print(beta_easy)
    print(beta_ambi)
    print(beta_misl)
    return best, beta_easy, beta_ambi, beta_misl

def search_best_global_params(monkey = 1, slow = True):
    m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best_3classes.parquet.gzip'
    df = pd.read_parquet(m_path)
    df_min = df[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].min().to_frame().T
    df_min['KSdistance'] = df_min[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].sum(axis=1)
    best_easy = df.loc[df['KSdistance_easy'] == df_min['KSdistance_easy'].iloc[0], ['RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2', 'Mu_easy', 'Sigma_easy']]
    best_ambi = df.loc[df['KSdistance_ambiguous'] == df_min['KSdistance_ambiguous'].iloc[0], ['RewardValue', 'RewardRatio','RewardBeta1', 'RewardBeta2', 'Mu_ambiguous', 'Sigma_ambiguous']]
    best_misl = df.loc[df['KSdistance_misleading'] == df_min['KSdistance_misleading'].iloc[0], ['RewardValue', 'RewardRatio','RewardBeta1', 'RewardBeta2', 'Mu_misleading', 'Sigma_misleading']]
    print(best_easy)
    print(best_ambi)
    print(best_misl)
    return best_easy, best_ambi, best_misl

def search_best_point_params(monkey = 1, slow = True):
    m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best_3classes.parquet.gzip'
    df = pd.read_parquet(m_path)
    best_idx = df['KSdistance'].idxmin()
    return df.loc[best_idx]

def agent_evaluation(agent, states_list_column, trial_class = 1):
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    filename = '_episodes_' + str(50000) + '_lrate_' + str(agent.learning_rate) + '_gamma_' + str(agent.gamma) + '_tau_' + str(agent.tau) + '_steps_' +\
            str(agent.env.steps) + '_slow_' + str(agent.env.slow) + '_rvalue_' + string(agent.env.r_value) + '_rratio_' + string(agent.env.r_ratio) +\
            '_rbeta1_' + string(agent.env.r_beta1)  + '_rbeta2_' + string(agent.env.r_beta2) + '_.npy' 
    path = '../data/' + filename
    agent.load(path)
    dt = []
    model_dt = []
    for states_list in states_list_column:
        states_list = [x.tolist() for x in states_list]
        state, _ = agent.env.reset(random = False)
        agent.env._set_states_list(states_list)
        terminated = False
        while(not terminated):
            state_index = agent.env._get_index(state)
            action = agent.select_action(state_index)
            state, reward, terminated, _, info = agent.env.step(action)
        model_time = round(200 * (15 - state[2]) + 200/agent.env.steps * state[3])
        time = round(model_time + random.gauss(0, 100))
        time = max(time,0)
        if trial_class > 0:
            if info['tag'] == dict_class[trial_class]:
                dt.append(time)
                model_dt.append(model_time)
        else:
            dt.append(time)
            model_dt.append(model_time)
    return dt, model_dt

def agent_evaluation_random(agent, trial_class = 1):
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    filename = '_episodes_' + str(50000) + '_lrate_' + str(agent.learning_rate) + '_gamma_' + str(agent.gamma) + '_tau_' + str(agent.tau) + '_steps_' +\
            str(agent.env.steps) + '_slow_' + str(agent.env.slow) + '_rvalue_' + string(agent.env.r_value) + '_rratio_' + string(agent.env.r_ratio) +\
            '_rbeta1_' + string(agent.env.r_beta1)  + '_rbeta2_' + string(agent.env.r_beta2) + '_.npy' 
    path = '../data/' + filename
    agent.load(path)
    dt = []
    model_dt = []
    for ep in range(50000):
        state, _ = agent.env.reset(seed=agent.seed + agent.offset + ep)
        terminated = False
        while(not terminated):
            state_index = agent.env._get_index(state)
            action = agent.select_action(state_index)
            state, reward, terminated, _, info = agent.env.step(action)
        model_time = round(200 * (15 - state[2]) + 200/agent.env.steps * state[3])
        time = round(model_time + random.gauss(0, 100))
        time = max(time,0)
        if trial_class > 0:
            if info['tag'] == dict_class[trial_class]:
                dt.append(time)
                model_dt.append(model_time)
        else:
            dt.append(time)
            model_dt.append(model_time)
    return dt, model_dt

def agent_evaluation_rewardrate_random(agent, trial_class = 1):
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    filename = '_episodes_' + str(50000) + '_lrate_' + str(agent.learning_rate) + '_gamma_' + str(agent.gamma) + '_tau_' + str(agent.tau) + '_steps_' +\
            str(agent.env.steps) + '_slow_' + str(agent.env.slow) + '_rvalue_' + string(agent.env.r_value) + '_rratio_' + string(agent.env.r_ratio) +\
            '_rbeta1_' + string(agent.env.r_beta1)  + '_rbeta2_' + string(agent.env.r_beta2) + '_.npy' 
    path = '../data/' + filename
    if os.path.exists(path):
        agent.load(path)
    else:
        agent.learn()
        agent.save()
    reward_dt = np.zeros(4000)
    reward_mdt = np.zeros(3100)
    counter_dt = np.zeros(4000)
    counter_mdt = np.zeros(3100)
    for ep in range(50000):
        state, _ = agent.env.reset(seed=agent.seed + agent.offset + ep)
        terminated = False
        ep_reward = 0
        if trial_class > 0:
            if agent.env.tag != dict_class[trial_class]:
                terminated = True
        while(not terminated):
            state_index = agent.env._get_index(state)
            action = agent.select_action(state_index)
            state, reward, terminated, _, info = agent.env.step(action)
            ep_reward += reward
        model_time = round(200 * (15 - state[2]) + 200/agent.env.steps * state[3])
        time = round(model_time + random.gauss(0, 100))
        time = max(time,0)
        if trial_class > 0:
            if agent.env.tag == dict_class[trial_class]:
                reward_dt[time] += ep_reward
                counter_dt[time] += 1
                reward_mdt[model_time] += ep_reward
                counter_mdt[model_time] += 1
        else:
            reward_dt[time] += ep_reward
            counter_dt[time] += 1
            reward_mdt[model_time] += ep_reward
            counter_mdt[model_time] += 1

    reward_rated_dt = np.divide(reward_dt, counter_dt, out=np.full_like(reward_dt, np.nan), where=counter_dt != 0)
    reward_rated_mdt = np.divide(reward_mdt, counter_mdt, out=np.full_like(reward_mdt, np.nan), where=counter_mdt != 0)
    return reward_rated_dt, reward_rated_mdt

def get_monkey_dt(df):
    trial_class = df['Class'].values.copy()
    easy_idx = np.array([i for i, val in enumerate(trial_class) if val == 'easy'])
    misl_idx = np.array([i for i, val in enumerate(trial_class) if val == 'misleading'])
    ambi_idx = np.array([i for i, val in enumerate(trial_class) if val == 'ambiguous'])
    mk_dt = df['DT'].values.copy()    
    mk_dte = np.array([mk_dt[i] for i in easy_idx])
    mk_dta = np.array([mk_dt[i] for i in ambi_idx])
    mk_dtm = np.array([mk_dt[i] for i in misl_idx])
    return mk_dte, mk_dta, mk_dtm

def model_comparison(df, monkey = 1, slow = True, search = 0, random = False):
    if slow:
        post = 150
    else:
        post = 50
    df = df[(df['idSubject'] == monkey) & (df['nPostInterval'] == post)]
    states_list_column = df['StatesList'].values
    if search == 1:
        best, beta_easy, beta_ambi, beta_misl =  search_best_params(monkey, slow)
        betas = [beta_easy, beta_ambi, beta_misl]
        r_value = int(best['RewardValue'])
        r_ratio = float(best['RewardRatio'])
    elif search == 0:
        best_easy, best_ambi, best_misl = search_best_global_params(monkey, slow)
        best_params = [best_easy, best_ambi, best_misl]
    elif search == 2:
        row = search_best_point_params(monkey, slow)
    mk_dte, mk_dta, mk_dtm = get_monkey_dt(df)
    mk_dts = [mk_dte, mk_dta, mk_dtm]
    dict_class = {1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
    dict_column = {1: '_easy', 2: '_ambiguous', 3: '_misleading'}
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_search = {0: 'global_search', 1: 'local_search', 2: 'point_search'}
    dict_random = {True: 'random_data', False: 'monkey_data'}
    path = '../models/comparison/Monkey ' + str(monkey) + '/' + dict_post[slow] + '/' + dict_search[search] + '/' + dict_random[random] + '/'
    if not os.path.exists(path):
        os.makedirs(path)
    dts = []
    model_dts = []
    mu_values = []
    sigma_values = []
    x_min = None
    x_max = None
    show = False
    for i in range(1,4):
        if search == 1:
            beta = betas[i-1]
            print(beta)
            env = TokenTaskEnv(slow, 4, r_value, r_ratio, beta['RewardBeta1'].item(), beta['RewardBeta2'].item())
            mu = beta['Mu' + dict_column[i]]
            sigma = beta['Sigma' + dict_column[i]]
        elif search == 0:
            best = best_params[i-1]
            print(best)
            env = TokenTaskEnv(slow, 4, best['RewardValue'].item(), best['RewardRatio'].item(), best['RewardBeta1'].item(), best['RewardBeta2'].item())
            mu = best['Mu' + dict_column[i]]
            sigma = best['Sigma' + dict_column[i]]
        elif search == 2:
            print(row.iloc[:8])
            env = TokenTaskEnv(slow, 4, row['RewardValue'], row['RewardRatio'], row['RewardBeta1'], row['RewardBeta2'])
            mu = row['Mu' + dict_column[i]]
            sigma = row['Sigma' + dict_column[i]]
        mu_values.append(mu)
        sigma_values.append(sigma)
        agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
        if not random:
            dt, model_dt = agent_evaluation(agent, states_list_column, i)
        else:
            dt, model_dt = agent_evaluation_random(agent, i)
        dts.append(dt)
        model_dts.append(model_dt)
        mk_dt = mk_dts[i-1]
        x_min = min(min(model_dt), min(dt), min(mk_dt))
        x_max = max(max(model_dt), max(dt), max(mk_dt))
        model_x = np.arange(x_min, x_max, 50)
        x = np.linspace(x_min, x_max, 1000)
        plot_path = path + str(i) + '_model_distribution_trial_class' + dict_column[i] + '.png'
        title = 'Monkey ' + str(monkey) + ' ' + dict_post[slow] + ' ( ' + dict_class[i] + ' trials )'
        plt.draw_multiple_pdf_cdf([model_dt, dt, mk_dt], [model_x, x, x], title, ['Model', 'Model with noise (MWN)', 'Monkey ' + str(monkey)], mu, sigma, show, plot_path)

    #Model vs Monkey
    model_x = np.arange(x_min, x_max, 50)
    x = np.linspace(x_min, x_max, 1000)
    title = 'Monkey ' + str(monkey) + ' vs Model ' + dict_post[slow] 
    label = ['Model', 'Monkey ' + str(monkey)]
    mk_pdf = []
    model_pdf = []
    mk_cdf = []
    model_cdf = []
    plot_path = path + '4_model_vs_monkey.png'
    for i in range(3):
        mk_cdf.append(np.searchsorted(np.sort(mk_dts[i]), x, side="right") / len(mk_dts[i]))
        mk_pdf.append(gaussian_kde(mk_dts[i])(x))
        model_cdf.append(np.searchsorted(np.sort(model_dts[i]), x, side="right") / len(model_dts[i]))
        model_pdf.append(gaussian_kde(model_dts[i])(model_x))
    plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [model_x, x], title, label, show, plot_path)

    #Model with noise vs Monkey
    x = np.linspace(x_min, x_max, 1000)
    title = 'Monkey ' + str(monkey) + ' vs Model with noise (MWN) ' + dict_post[slow] 
    label = ['Model with noise', 'Monkey ' + str(monkey)]
    mk_pdf = []
    model_pdf = []
    mk_cdf = []
    model_cdf = []
    plot_path = path + '5_model_with_noise_vs_monkey.png'
    for i in range(3):
        mk_cdf.append(np.searchsorted(np.sort(mk_dts[i]), x, side="right") / len(mk_dts[i]))
        mk_pdf.append(gaussian_kde(mk_dts[i])(x))
        model_cdf.append(np.searchsorted(np.sort(dts[i]), x, side="right") / len(dts[i]))
        model_pdf.append(gaussian_kde(dts[i])(x))
    plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)

    #Fitted normal (MWN) vs Monkey
    x = np.linspace(x_min, x_max, 1000)
    title = 'Monkey ' + str(monkey) + ' vs Fitted normal (MWN) ' + dict_post[slow] 
    label = ['Fitted normal (MWN)', 'Monkey ' + str(monkey)]
    mk_pdf = []
    model_pdf = []
    mk_cdf = []
    model_cdf = []
    plot_path = path + '6_fitted_normal_vs_monkey.png'
    for i in range(3):
        mk_cdf.append(np.searchsorted(np.sort(mk_dts[i]), x, side="right") / len(mk_dts[i]))
        mk_pdf.append(gaussian_kde(mk_dts[i])(x))
        model_cdf.append(norm.cdf(x, loc=mu_values[i], scale=sigma_values[i]))
        model_pdf.append(norm.pdf(x, loc=mu_values[i], scale=sigma_values[i]))
    plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)


def string(par):
    if float(par).is_integer():
        return str(int(par))
    return str(par) 

def create_collage(monkey = 1, slow = True, global_search = 0, random = False):
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_search = {0: 'global_search', 1: 'local_search', 2: 'point_search'}
    dict_random = {True: 'random_data', False: 'monkey_data'}
    path = '../models/comparison/Monkey ' + str(monkey) + '/' + dict_post[slow] + '/' + dict_search[global_search] + '/' + dict_random[random] + '/'
    folder = path
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith('.png'))

    images = [Image.open(os.path.join(folder, f)).convert('RGB') for f in files]
    width, height = images[0].size
    collage = Image.new('RGB', (3 * width, 2 * height), 'white')

    for i, img in enumerate(images): collage.paste(img, ((i % 3) * width, (i // 3) * height))

    save_path = '../models/comparison/Monkey ' + str(monkey) + '/' + 'Monkey_' + str(monkey) + dict_post[slow] +\
          '_' + dict_search[global_search] + '_' + dict_random[random] + '.png'
    collage.save(save_path)

def get_reward_rate(agent: QLearningAgent, trial_class = 0):
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    agent.learn()
    if trial_class > 0:
        reward_rate = agent.results['reward_rate_' + dict_class[trial_class]]
        episodes = agent.results['episodes_' + dict_class[trial_class]]
    else:
        reward_rate = agent.results['reward_rate']
        episodes = agent.results['episodes']
    return reward_rate[1:], episodes[1:] 

def get_reward_rate_by_class(agent: QLearningAgent, trial_class = 1):
    agent.learn()
    reward_rate = agent.results['reward_rate']
    episodes = agent.results['episodes']
    return reward_rate[1:], episodes[1:] 

def reward_rate_point_comparison(monkey = 1, slow = True):
    dict_post = {True: 'Slow', False: 'Fast'}
    df = pd.read_parquet('../models/Models_best_paramsMonkey' + str(monkey) + dict_post[slow] + 'point_search.parquet')
    show = False
    for row in df.itertuples():
        print(row[:7])
        env = TokenTaskEnv(slow, 4, r_value=row.RewardValue, r_ratio=row.RewardRatio, r_beta1=row.RewardBeta1, r_beta2=row.RewardBeta2)
        best_agent = QLearningAgent(learning_rate=row.LearningRate, gamma=row.GammaRate, tau=row.Temperature, seed=42, env=env)
        agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
        best_rr, best_eps = get_reward_rate(best_agent)
        rr, eps = get_reward_rate(agent)
        path = '../models/RewardRate/Monkey ' + str(monkey) + '/' + dict_post[slow] + '/point_search/'
        if not os.path.exists(path):
            os.makedirs(path)
        plot_path = path + 'RewardRateComparison_' + dict_post[slow] + '.png'
        label = ['Best Model', 'Model']
        title = 'Reward Rate Comparison During Learning'
        plt.draw_reward_rate_ep([best_rr, rr], eps, title, label, show, plot_path)

def reward_rate_comparison_learning(monkey = 1, slow = True, global_search = False):
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_global = {True: 'global_search', False: 'local_search'}
    df = pd.read_parquet('../models/Models_best_paramsMonkey' + str(monkey) + dict_post[slow] + dict_global[global_search] + '.parquet')
    dict_class = {1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
    path = '../models/RewardRate/Monkey ' + str(monkey) + '/' + dict_post[slow] + '/' + dict_global[global_search] + '/'
    if not os.path.exists(path):
        os.makedirs(path)
    show = False
    for row in df.itertuples():
        trial_class = next(k for k, v in dict_class.items() if v == row.TrialClass)
        env = TokenTaskEnv(slow, 4, row.RewardValue, row.RewardRatio, row.RewardBeta1, row.RewardBeta2)
        best_agent = QLearningAgent(learning_rate=row.LearningRate, gamma=row.GammaRate, tau=row.Temperature, seed=42, env=env)
        agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
        best_rr, best_eps = get_reward_rate(best_agent, trial_class)
        rr, eps = get_reward_rate(agent, trial_class)
        plot_path = path + 'RewardRateComparison_' + dict_post[slow] + '_' + dict_global[global_search] + '_TrialClass_' + dict_class[trial_class] + '.png'
        label = ['Best Model', 'Model']
        title = 'Reward Rate Comparison During Learning'
        plt.draw_reward_rate_ep([best_rr, rr], eps, title, label, show, plot_path)


def search_best_reward_rate_point(df, monkey = 1, slow = True):
    row = search_best_point_params(monkey, slow)
    env = TokenTaskEnv(slow, 4, row['RewardValue'], row['RewardRatio'], row['RewardBeta1'], row['RewardBeta2'])
    agent_class = QLearningAgent
    param_grid ={'learning_rates': [0.09, 0.1, 0.11],
                'gamma_rates': [round(0.80 + x * 0.025, 3) for x in range(9)],
                'temperature_values': [round(0.75 + x * 0.25, 3) for x in range(3)]}
    gridsearch = GridSearch(agent_class=agent_class, env=env, param_grid=param_grid, n_episodes=50000, seed=42, trial_class=i)
    gridsearch.fit()
    df.loc[len(df)] = [monkey, slow, row['RewardValue'], row['RewardRatio'], row['RewardBeta1'], row['RewardBeta2'],
                        gridsearch.best_agent.learning_rate, gridsearch.best_agent.gamma, gridsearch.best_agent.tau]

def init_search_rr_point(monkey = 1, slow = True):
    dict_post = {True: 'Slow', False: 'Fast'}
    df = pd.DataFrame(columns=['Monkey','Slow', 'RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2', 'LearningRate', 'GammaRate', 'Temperature'])
    search_best_reward_rate_point(df, monkey, slow)

    df.to_parquet('../models/Models_best_paramsMonkey' + str(monkey) + dict_post[slow] + 'point_search.parquet')



def search_best_reward_rate(df, monkey = 1, slow = True, global_search = False):
    if not global_search:
        best, beta_easy, beta_ambi, beta_misl =  search_best_params(monkey, slow)
        betas = [beta_easy, beta_ambi, beta_misl]
        r_value = int(best['RewardValue'])
        r_ratio = float(best['RewardRatio'])
    else:
        best_easy, best_ambi, best_misl = search_best_global_params(monkey, slow)
        best_params = [best_easy, best_ambi, best_misl]
    dict_class = {1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
    for i in range(1,4):
        reward_params = []
        if not global_search:
            beta = betas[i-1]
            print(beta)
            reward_params = [r_value, r_ratio, beta['RewardBeta1'].item(), beta['RewardBeta2'].item()]
            env = TokenTaskEnv(slow, 4, r_value, r_ratio, beta['RewardBeta1'].item(), beta['RewardBeta2'].item())
        else:
            best = best_params[i-1]
            print(best)
            reward_params = [best['RewardValue'].item(), best['RewardRatio'].item(), best['RewardBeta1'].item(), best['RewardBeta2'].item()]
            env = TokenTaskEnv(slow, 4, best['RewardValue'].item(), best['RewardRatio'].item(), best['RewardBeta1'].item(), best['RewardBeta2'].item())
        agent_class = QLearningAgent
        param_grid ={'learning_rates': [0.09, 0.1, 0.11],
                    'gamma_rates': [round(0.80 + x * 0.025, 3) for x in range(9)],
                    'temperature_values': [round(0.50 + x * 0.25, 3) for x in range(5)]}
        gridsearch = GridSearch(agent_class=agent_class, env=env, param_grid=param_grid, n_episodes=50000, seed=42, trial_class=i)
        gridsearch.fit()
        df.loc[len(df)] = [monkey, slow, global_search, dict_class[i], reward_params[0], reward_params[1], reward_params[2], reward_params[3],
                           gridsearch.best_agent.learning_rate, gridsearch.best_agent.gamma, gridsearch.best_agent.tau]

def reward_rate_comparison(monkey = 1, slow = True, global_search = False):
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_global = {True: 'global_search', False: 'local_search'}
    df = pd.read_parquet('../models/Models_best_paramsMonkey' + str(monkey) + dict_post[slow] + dict_global[global_search] + '.parquet')
    dict_class = {1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
    path = '../models/RewardRate/Monkey ' + str(monkey) + '/' + dict_post[slow] + '/' + dict_global[global_search] + '/DT/'
    if not os.path.exists(path):
        os.makedirs(path)
    show = False
    global_best_rr_dt = np.zeros(4000)
    global_rr_dt = np.zeros(4000)
    global_best_rr_mdt = np.zeros(3100)
    global_rr_mdt = np.zeros(3100)
    count_dt = np.zeros(4000)
    count_mdt = np.zeros(3100)
    count_best_dt = np.zeros(4000)
    count_best_mdt = np.zeros(3100)

    for row in df.itertuples():
        trial_class = next(k for k, v in dict_class.items() if v == row.TrialClass)
        env = TokenTaskEnv(slow, 4, row.RewardValue, row.RewardRatio, row.RewardBeta1, row.RewardBeta2)
        best_agent = QLearningAgent(learning_rate=row.LearningRate, gamma=row.GammaRate, tau=row.Temperature, seed=42, env=env)
        agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
        best_rr_dt, best_rr_mdt = agent_evaluation_rewardrate_random(best_agent, trial_class)
        rr_dt, rr_mdt = agent_evaluation_rewardrate_random(agent, trial_class)

        best_rr_dt_valid = ~np.isnan(best_rr_dt)
        best_rr_mdt_valid = ~np.isnan(best_rr_mdt)
        rr_dt_valid = ~np.isnan(rr_dt)
        rr_mdt_valid = ~np.isnan(rr_mdt)
        best_rr_dt_val = best_rr_dt[best_rr_dt_valid]
        best_rr_dt_idx = np.where(best_rr_dt_valid)[0]
        best_rr_mdt_val = best_rr_mdt[best_rr_mdt_valid]
        best_rr_mdt_idx = np.where(best_rr_mdt_valid)[0]
        rr_dt_val = rr_dt[rr_dt_valid]
        rr_dt_idx = np.where(rr_dt_valid)[0]
        rr_mdt_val = rr_mdt[rr_mdt_valid]
        rr_mdt_idx = np.where(rr_mdt_valid)[0]

        min_dt = min(np.nanmin(best_rr_dt), np.nanmin(rr_dt))
        max_dt = np.nanmax(best_rr_dt)
        min_mdt = min(np.nanmin(best_rr_mdt), np.nanmin(rr_mdt))
        max_mdt = np.nanmax(best_rr_mdt)
        best_rr_dt_val = (best_rr_dt_val - min_dt) / (max_dt - min_dt)
        rr_dt_val = (rr_dt_val - min_dt) / (max_dt - min_dt)
        best_rr_mdt_val = (best_rr_mdt_val - min_mdt) / (max_mdt - min_mdt)
        rr_mdt_val = (rr_mdt_val - min_mdt) / (max_mdt - min_mdt)

        title = 'Monkey ' + str(monkey) + ' ' + dict_post[slow] + ' Trial Class ' + dict_class[trial_class] + ' (Model With Noise)'
        plot_path = path + str(trial_class) + '_reward_rate_trial_class_' + dict_class[trial_class] + '.png'
        plt.draw_reward_rate_dt([best_rr_dt_val, rr_dt_val], [best_rr_dt_idx, rr_dt_idx], 10, title, show, plot_path)
        title = 'Monkey ' + str(monkey) + ' ' + dict_post[slow] + ' Trial Class ' + dict_class[trial_class] + ' (Model)'
        plot_path = path + str(trial_class + 4) + '_reward_rate_trial_class_' + dict_class[trial_class] + '.png'
        plt.draw_reward_rate_dt([best_rr_mdt_val, rr_mdt_val], [best_rr_mdt_idx, rr_mdt_idx], 1, title, show, plot_path)
        global_best_rr_dt += np.nan_to_num((best_rr_dt - min_dt) / (max_dt - min_dt))
        global_rr_dt += np.nan_to_num((rr_dt - min_dt) / (max_dt - min_dt))
        global_best_rr_mdt += np.nan_to_num((best_rr_mdt - min_mdt) / (max_mdt - min_mdt))
        global_rr_mdt += np.nan_to_num((rr_mdt - min_mdt) / (max_mdt - min_mdt))
        count_best_dt += ~np.isnan(best_rr_dt)
        count_dt += ~np.isnan(rr_dt)
        count_best_mdt += ~np.isnan(best_rr_mdt)
        count_mdt += ~np.isnan(rr_mdt)

    valid_best_dt = count_best_dt > 0
    valid_dt = count_dt > 0
    valid_best_mdt = count_best_mdt > 0
    valid_mdt = count_mdt > 0
    global_best_rr_dt[valid_best_dt] /= count_best_dt[valid_best_dt]
    global_rr_dt[valid_dt] /= count_dt[valid_dt]
    global_best_rr_mdt[valid_best_mdt] /= count_best_mdt[valid_best_mdt]
    global_rr_mdt[valid_mdt] /= count_mdt[valid_mdt]
    global_best_rr_dt[~valid_best_dt] = np.nan
    global_rr_dt[~valid_dt] = np.nan
    global_best_rr_mdt[~valid_best_mdt] = np.nan
    global_rr_mdt[~valid_mdt] = np.nan

    best_rr_dt_valid = ~np.isnan(global_best_rr_dt)
    best_rr_mdt_valid = ~np.isnan(global_best_rr_mdt)
    rr_dt_valid = ~np.isnan(global_rr_dt)
    rr_mdt_valid = ~np.isnan(global_rr_mdt)
    best_rr_dt_val = global_best_rr_dt[best_rr_dt_valid]
    best_rr_dt_idx = np.where(best_rr_dt_valid)[0]
    best_rr_mdt_val = global_best_rr_mdt[best_rr_mdt_valid]
    best_rr_mdt_idx = np.where(best_rr_mdt_valid)[0]
    rr_dt_val = global_rr_dt[rr_dt_valid]
    rr_dt_idx = np.where(rr_dt_valid)[0]
    rr_mdt_val = global_rr_mdt[rr_mdt_valid]
    rr_mdt_idx = np.where(rr_mdt_valid)[0]

    title = 'Monkey ' + str(monkey) + ' ' + dict_post[slow] + ' (Model With Noise)'
    plot_path = path + '0_reward_rate.png'
    plt.draw_reward_rate_dt([best_rr_dt_val, rr_dt_val],[best_rr_dt_idx, rr_dt_idx], 10, title, show, plot_path)
    title = 'Monkey ' + str(monkey) + ' ' + dict_post[slow] + ' (Model)'
    plot_path = path + '4_reward_rate.png'
    plt.draw_reward_rate_dt([best_rr_mdt_val, rr_mdt_val],[best_rr_mdt_idx, rr_mdt_idx], 1, title, show, plot_path)

def init_search_rr(monkey = 1, slow = True, global_search = False):
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_global = {True: 'global_search', False: 'local_search'}
    df = pd.DataFrame(columns=['Monkey','Slow','GlobalSearch', 'TrialClass', 'RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2', 'LearningRate', 'GammaRate', 'Temperature'])
    search_best_reward_rate(df, monkey, slow, global_search)

    df.to_parquet('../models/Models_best_paramsMonkey' + str(monkey) + dict_post[slow] + dict_global[global_search] + '.parquet')

def create_collage_rr(monkey = 1, slow = True, global_search = False,):
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_global = {True: 'global_search', False: 'local_search'}
    path = '../models/RewardRate/Monkey ' + str(monkey) + '/' + dict_post[slow] + '/' + dict_global[global_search] + '/'
    folder = path
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith('.png'))

    images = [Image.open(os.path.join(folder, f)).convert('RGB') for f in files]
    width, height = images[0].size
    collage = Image.new('RGB', (4 * width, 2 * height), 'white')

    for i, img in enumerate(images): collage.paste(img, ((i % 4) * width, (i // 4) * height))

    save_path = '../models/RewardRate/Monkey ' + str(monkey) + '/' + 'RewardRate_Monkey_' + str(monkey) + dict_post[slow] +\
          '_' + dict_global[global_search] + '.png'
    collage.save(save_path)


"""pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)"""
df = pd.read_parquet("../db/dftest.parquet.gzip")
for i in[True, False]:
    reward_rate_comparison_learning(2, False, i)

