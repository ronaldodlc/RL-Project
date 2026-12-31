import pandas as pd
import numpy as np
from interpolator import ModelInterpolator
from interpolator import MultiClassModelInterpolator
import os
from PIL import Image
from models import QLearningAgent
from tokentask import TokenTaskEnv
from scipy.stats import gaussian_kde
from finetune import GridSearch
from scipy.stats import kstest
from scipy.stats import norm
from scipy.optimize import minimize
import plots as plt
import random 

def minimize_distance(df_monkey,trial_class,monkey,slow,slow_monkey):
    interp = ModelInterpolator(trial_class, slow)
    dict_class = {0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    if slow_monkey:
        post = 150
    else:
        post = 50
    df_monkey = df_monkey[(df_monkey['idSubject'] == monkey) & (df_monkey['nPostInterval'] == post)]
    if trial_class > 0:
        df_monkey = df_monkey[df_monkey['Class'] == dict_class[trial_class]]
    dt = df_monkey['DT'].values.copy()
    r_value, r_ratio, r_beta1, r_beta2 = interp.minimize(dt, 5)
    print("Best Parameters:",r_value, r_ratio, r_beta1, r_beta2)
    mu, sigma = interp.interpolate(r_value, r_ratio, r_beta1, r_beta2)

    x = np.linspace(min(dt), max(dt), max(dt)-min(dt))
    pdf = gaussian_kde(dt)(x)
    cdf = np.searchsorted(np.sort(dt), x, side="right") / len(dt)
    pred_cdf = norm.cdf(x, loc=mu, scale=sigma)
    pred_pdf = norm.pdf(x, loc=mu, scale=sigma)

    print("Sigma:", sigma)
    print("Mu:", mu)
    print("Mean DT:", np.mean(dt))
    print("Std DT:", np.std(dt))
    result = kstest(dt, lambda x: norm.cdf(x, loc=mu, scale=sigma))
    print("KS Distance:",result.statistic)
    print("P-value:", result.pvalue)
    print("Max Dif:", np.max(abs(cdf - pred_cdf)))
    print("MAE CDF:", np.mean(abs(cdf - pred_cdf)))
    path = '../normals/distance/best/monkey' + str(monkey) + '/Distribution_Slow' + str(slow) + '_PostInterval_' + str(post) + '_'+ str(dict_class[trial_class]) + '.png'
    plt.draw_pdf_cdf(pdf, pred_pdf, cdf, pred_cdf, x, False, path)

    return [dict_class[trial_class], slow, monkey, post, r_value, r_ratio, r_beta1, r_beta2, mu, sigma, result.statistic, result.pvalue, np.max(abs(cdf - pred_cdf))]

def init_minimize():
    df_monkey = pd.read_parquet('../db/dftest.parquet.gzip')
    matrix = []
    for i in range(4):
        for l in range(4):
            for j in [True, False]:
                for k in [True, False]:
                    row = minimize_distance(df_monkey, i, l, 1, j , k)
                    matrix.append(row)
                    row = minimize_distance(df_monkey, i, l, 2, j , k)
                    matrix.append(row)
    path = '../normals/distance/best/DistanceModelsMonkey.csv'
    df = pd.DataFrame(matrix, columns=['TrialClass', 'ModelSlow', 'Monkey', 'PostInterval', 'RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2',
                                        'Mu', 'Sigma', 'KSdistance', 'KSpvalue', 'ApproxKSdistance'])
    df.to_csv(path, index=False)

def read_minimize(trial_class_monkey, slow_monkey):
    path = '../normals/distance/best/DistanceModelsMonkey.csv'
    df = pd.read_csv(path)
        
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    
    if slow_monkey:
        post = 150
    else:
        post = 50    
    dict_class = {0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    df = df[(df['MonkeyTrialClass'] == dict_class[trial_class_monkey]) & (df['PostInterval'] == post)]
    print(df.sort_values(by='ApproxKSdistance'))

def minimize_distance_multiclass(df_monkey, monkey, slow, method='linear'):
    interp = MultiClassModelInterpolator(slow, method)
    dict_class = {0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    if slow:
        post = 150
    else:
        post = 50
    df_monkey = df_monkey[(df_monkey['idSubject'] == monkey) & (df_monkey['nPostInterval'] == post)]
    df_easy = df_monkey[df_monkey['Class'] == dict_class[1]]
    df_ambi = df_monkey[df_monkey['Class'] == dict_class[2]]
    df_misl = df_monkey[df_monkey['Class'] == dict_class[3]]
    dt_easy = df_easy['DT'].values.copy()
    dt_ambi = df_ambi['DT'].values.copy()
    dt_misl = df_misl['DT'].values.copy()
    dt = [dt_easy, dt_ambi, dt_misl]
    r_value, r_ratio, r_beta1, r_beta2 = interp.minimize(dt, 5)
    print("Best Parameters:",r_value, r_ratio, r_beta1, r_beta2)
    mu_easy, sigma_easy, mu_ambi, sigma_ambi, mu_misl, sigma_misl = interp.interpolate(r_value, r_ratio, r_beta1, r_beta2)

    x_easy = np.linspace(min(dt[0]), max(dt[0]), 1000)
    pdf_easy = gaussian_kde(dt[0])(x_easy)
    cdf_easy = np.searchsorted(np.sort(dt[0]), x_easy, side="right") / len(dt[0])
    pred_cdf_easy = norm.cdf(x_easy, loc=mu_easy, scale=sigma_easy)
    pred_pdf_easy = norm.pdf(x_easy, loc=mu_easy, scale=sigma_easy)

    x_ambi = np.linspace(min(dt[1]), max(dt[1]), 1000)
    pdf_ambi = gaussian_kde(dt[1])(x_ambi)
    cdf_ambi = np.searchsorted(np.sort(dt[1]), x_ambi, side="right") / len(dt[1])
    pred_cdf_ambi = norm.cdf(x_ambi, loc=mu_ambi, scale=sigma_ambi)
    pred_pdf_ambi = norm.pdf(x_ambi, loc=mu_ambi, scale=sigma_ambi)

    x_misl = np.linspace(min(dt[2]), max(dt[2]), 1000)
    pdf_misl = gaussian_kde(dt[2])(x_misl)
    cdf_misl = np.searchsorted(np.sort(dt[2]), x_misl, side="right") / len(dt[2])
    pred_cdf_misl = norm.cdf(x_misl, loc=mu_misl, scale=sigma_misl)
    pred_pdf_misl = norm.pdf(x_misl, loc=mu_misl, scale=sigma_misl)

    print('Trial_class: Easy')
    print("Sigma:", sigma_easy)
    print("Mu:", mu_easy)
    print("Mean DT:", np.mean(dt[0]))
    print("Std DT:", np.std(dt[0]))
    result_easy = kstest(dt[0], lambda x: norm.cdf(x, loc=mu_easy, scale=sigma_easy))
    print("KS Distance:",result_easy.statistic)
    print("P-value:", result_easy.pvalue)
    print("Max Dif:", np.max(abs(cdf_easy - pred_cdf_easy)))
    print("MAE CDF:", np.mean(abs(cdf_easy - pred_cdf_easy)))
    path = '../normals/distance/best/monkey' + str(monkey) + '/' + method + '/'
    if not os.path.exists(path):
            os.makedirs(path)
    plot_path = path + 'Distribution_PostInterval_' + str(post) + '_'+ str(dict_class[1]) + '_multiclass.png'
    plt.draw_pdf_cdf(pdf_easy, pred_pdf_easy, cdf_easy, pred_cdf_easy, x_easy, False, plot_path)

    print('Trial_class: Ambiguous')
    print("Sigma:", sigma_ambi)
    print("Mu:", mu_ambi)
    print("Mean DT:", np.mean(dt[1]))
    print("Std DT:", np.std(dt[1]))
    result_ambi = kstest(dt[1], lambda x: norm.cdf(x, loc=mu_ambi, scale=sigma_ambi))
    print("KS Distance:", result_ambi.statistic)
    print("P-value:", result_ambi.pvalue)
    print("Max Dif:", np.max(abs(cdf_ambi - pred_cdf_ambi)))
    print("MAE CDF:", np.mean(abs(cdf_ambi - pred_cdf_ambi)))
    plot_path = path + 'Distribution_PostInterval_' + str(post) + '_' + str(dict_class[2]) + '_multiclass.png'
    plt.draw_pdf_cdf(pdf_ambi, pred_pdf_ambi, cdf_ambi, pred_cdf_ambi, x_ambi, False, plot_path)

    print('Trial_class: Misleading')
    print("Sigma:", sigma_misl)
    print("Mu:", mu_misl)
    print("Mean DT:", np.mean(dt[2]))
    print("Std DT:", np.std(dt[2]))
    result_misl = kstest(dt[2], lambda x: norm.cdf(x, loc=mu_misl, scale=sigma_misl))
    print("KS Distance:", result_misl.statistic)
    print("P-value:", result_misl.pvalue)
    print("Max Dif:", np.max(abs(cdf_misl - pred_cdf_misl)))
    print("MAE CDF:", np.mean(abs(cdf_misl - pred_cdf_misl)))
    plot_path = path + 'Distribution_PostInterval_' + str(post) + '_' + str(dict_class[3]) + '_multiclass.png'

    plt.draw_pdf_cdf(pdf_misl, pred_pdf_misl, cdf_misl, pred_cdf_misl, x_misl, False, plot_path)

    return [monkey, post, r_value, r_ratio, r_beta1, r_beta2, mu_easy, sigma_easy, mu_ambi, sigma_ambi, mu_misl, sigma_misl,
             result_easy.statistic, result_easy.pvalue, np.max(abs(cdf_easy - pred_cdf_easy)), 
             result_ambi.statistic, result_ambi.pvalue, np.max(abs(cdf_ambi - pred_cdf_ambi)),
             result_misl.statistic, result_misl.pvalue, np.max(abs(cdf_misl - pred_cdf_misl))]

def init_minimize_multiclass(method = 'linear'):
    df_monkey = pd.read_parquet('../db/dftest.parquet.gzip')
    matrix = []
    for i in range(1,3):
        for j in [True, False]:
                print(i,j)
                row = minimize_distance_multiclass(df_monkey, i, j, method)
                matrix.append(row)
    path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' +  method + '.csv'
    df = pd.DataFrame(matrix, columns=['Monkey', 'PostInterval', 'RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2',
                                        'MuEasy', 'SigmaEasy', 'MuAmbiguous', 'SigmaAmbiguous', 'MuMisleading', 'SigmaMisleading',
                                        'KSdistanceEasy', 'KSpvalueEasy', 'ApproxKSdistanceEasy',
                                        'KSdistanceAmbiguous', 'KSpvalueAmbiguous', 'ApproxKSdistanceAmbiguous',
                                        'KSdistanceMisleading', 'KSpvalueMisleading', 'ApproxKSdistanceMisleading'])
    df['KSdistance'] = df[['KSdistanceEasy', 'KSdistanceAmbiguous', 'KSdistanceMisleading']].sum(axis=1)
    df['ApproxKSdistance'] = df[['ApproxKSdistanceEasy', 'ApproxKSdistanceAmbiguous', 'ApproxKSdistanceMisleading']].sum(axis=1)
    df.to_csv(path, index=False)

def test_minimize_result_multiclass(method = 'linear'):
    dict_class = {0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' + method + '.csv'
    df = pd.read_csv(path)
    for row in df.itertuples():
        print(row[:7])
        slow = row.PostInterval == 150
        env = TokenTaskEnv(slow, 4, r_value=row.RewardValue, r_ratio=row.RewardRatio, r_beta1=row.RewardBeta1, r_beta2=row.RewardBeta2)
        agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
        dt, _ = agent_evaluation_random(agent)

        x_easy = np.linspace(min(dt[0]), max(dt[0]), 1000)
        pdf_easy = gaussian_kde(dt[0])(x_easy)
        cdf_easy = np.searchsorted(np.sort(dt[0]), x_easy, side="right") / len(dt[0])
        pred_cdf_easy = norm.cdf(x_easy, loc=row.MuEasy, scale=row.SigmaEasy)
        pred_pdf_easy = norm.pdf(x_easy, loc=row.MuEasy, scale=row.SigmaEasy)
    
        x_ambi = np.linspace(min(dt[1]), max(dt[1]), 1000)
        pdf_ambi = gaussian_kde(dt[1])(x_ambi)
        cdf_ambi = np.searchsorted(np.sort(dt[1]), x_ambi, side="right") / len(dt[1])
        pred_cdf_ambi = norm.cdf(x_ambi, loc=row.MuAmbiguous, scale=row.SigmaAmbiguous)
        pred_pdf_ambi = norm.pdf(x_ambi, loc=row.MuAmbiguous, scale=row.SigmaAmbiguous)
    
        x_misl = np.linspace(min(dt[2]), max(dt[2]), 1000)
        pdf_misl = gaussian_kde(dt[2])(x_misl)
        cdf_misl = np.searchsorted(np.sort(dt[2]), x_misl, side="right") / len(dt[2])
        pred_cdf_misl = norm.cdf(x_misl, loc=row.MuMisleading, scale=row.SigmaMisleading)
        pred_pdf_misl = norm.pdf(x_misl, loc=row.MuMisleading, scale=row.SigmaMisleading)

        path = '../normals/distance/best/test/monkey' + str(row.Monkey) + '/' + method + '/'
        os.makedirs(path, exist_ok=True)

        print('Trial_class: Easy')
        print("Sigma:", row.SigmaEasy)
        print("Mu:", row.MuEasy)
        print("Mean DT:", np.mean(dt[0]))
        print("Std DT:", np.std(dt[0]))
        result_easy = kstest(dt[0], lambda x: norm.cdf(x, loc=row.MuEasy, scale=row.SigmaEasy))
        print("KS Distance:", result_easy.statistic)
        print("P-value:", result_easy.pvalue)
        print("Max Dif:", np.max(abs(cdf_easy - pred_cdf_easy)))
        print("MAE CDF:", np.mean(abs(cdf_easy - pred_cdf_easy)))
        plot_path = path + 'Distribution_PostInterval_' + str(row.PostInterval) + '_' + str(dict_class[1]) + '_multiclass.png'
        plt.draw_pdf_cdf(pdf_easy, pred_pdf_easy, cdf_easy, pred_cdf_easy, x_easy, False, plot_path)

        print('Trial_class: Ambiguous')
        print("Sigma:", row.SigmaAmbiguous)
        print("Mu:", row.MuAmbiguous)
        print("Mean DT:", np.mean(dt[1]))
        print("Std DT:", np.std(dt[1]))
        result_ambi = kstest(dt[1], lambda x: norm.cdf(x, loc=row.MuAmbiguous, scale=row.SigmaAmbiguous))
        print("KS Distance:", result_ambi.statistic)
        print("P-value:", result_ambi.pvalue)
        print("Max Dif:", np.max(abs(cdf_ambi - pred_cdf_ambi)))
        print("MAE CDF:", np.mean(abs(cdf_ambi - pred_cdf_ambi)))
        plot_path = path + 'Distribution_PostInterval_' + str(row.PostInterval) + '_' + str(dict_class[2]) + '_multiclass.png'
        plt.draw_pdf_cdf(pdf_ambi, pred_pdf_ambi, cdf_ambi, pred_cdf_ambi, x_ambi, False, plot_path)

        print('Trial_class: Misleading')
        print("Sigma:", row.SigmaMisleading)
        print("Mu:", row.MuMisleading)
        print("Mean DT:", np.mean(dt[2]))
        print("Std DT:", np.std(dt[2]))
        result_misl = kstest(dt[2], lambda x: norm.cdf(x, loc=row.MuMisleading, scale=row.SigmaMisleading))
        print("KS Distance:", result_misl.statistic)
        print("P-value:", result_misl.pvalue)
        print("Max Dif:", np.max(abs(cdf_misl - pred_cdf_misl)))
        print("MAE CDF:", np.mean(abs(cdf_misl - pred_cdf_misl)))
        plot_path = path + 'Distribution_PostInterval_' + str(row.PostInterval) + '_' + str(dict_class[3]) + '_multiclass.png'
        plt.draw_pdf_cdf(pdf_misl, pred_pdf_misl, cdf_misl, pred_cdf_misl, x_misl, False, plot_path)

def agent_evaluation_random(agent):
    filename = '_episodes_' + str(50000) + '_lrate_' + str(agent.learning_rate) + '_gamma_' + str(agent.gamma) + '_tau_' + str(agent.tau) + '_steps_' +\
            str(agent.env.steps) + '_slow_' + str(agent.env.slow) + '_rvalue_' + str(agent.env.r_value) + '_rratio_' + str(agent.env.r_ratio) +\
            '_rbeta1_' + str(agent.env.r_beta1)  + '_rbeta2_' + str(agent.env.r_beta2) + '_.npy' 
    path = '../data/' + filename
    if os.path.exists(path):
        agent.load(path)
    else:
        agent.learn()
        agent.save()
    dt_easy = []
    dt_ambi = []
    dt_misl = []
    model_dt_easy = []
    model_dt_ambi = []
    model_dt_misl = []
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
        if info['tag'] == 'easy':
            dt_easy.append(time)
            model_dt_easy.append(model_time)
        elif info['tag'] == 'ambiguous':
            dt_ambi.append(time)
            model_dt_ambi.append(model_time)
        elif info['tag'] == 'misleading':
            dt_misl.append(time)
            model_dt_misl.append(model_time)
    return [dt_easy, dt_ambi, dt_misl], [model_dt_easy, model_dt_ambi, model_dt_misl]

def agent_evaluation(agent, states_list_column):
    filename = '_episodes_' + str(50000) + '_lrate_' + str(agent.learning_rate) + '_gamma_' + str(agent.gamma) + '_tau_' + str(agent.tau) + '_steps_' +\
            str(agent.env.steps) + '_slow_' + str(agent.env.slow) + '_rvalue_' + str(agent.env.r_value) + '_rratio_' + str(agent.env.r_ratio) +\
            '_rbeta1_' + str(agent.env.r_beta1)  + '_rbeta2_' + str(agent.env.r_beta2) + '_.npy' 
    path = '../data/' + filename
    if os.path.exists(path):
        agent.load(path)
    else:
        agent.learn()
        agent.save()
    dt_easy = []
    dt_ambi = []
    dt_misl = []
    model_dt_easy = []
    model_dt_ambi = []
    model_dt_misl = []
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
        if info['tag'] == 'easy':
            dt_easy.append(time)
            model_dt_easy.append(model_time)
        elif info['tag'] == 'ambiguous':
            dt_ambi.append(time)
            model_dt_ambi.append(model_time)
        elif info['tag'] == 'misleading':
            dt_misl.append(time)
            model_dt_misl.append(model_time)
    return [dt_easy, dt_ambi, dt_misl], [model_dt_easy, model_dt_ambi, model_dt_misl]

def get_reward_rate(agent: QLearningAgent):
    agent.learn()
    reward_rate = agent.results['reward_rate']
    episodes = agent.results['episodes']
    return reward_rate[1:], episodes[1:] 

def search_best_params_agent(method = 'linear'):
    path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' +  method + '.csv'
    df = pd.read_csv(path)
    learning_rates = []
    gamma_rates = []
    temperature_values = []
    for row in df.itertuples():
        slow = row.PostInterval == 150
        env = TokenTaskEnv(slow, 4, r_value=row.RewardValue, r_ratio=row.RewardRatio, r_beta1=row.RewardBeta1, r_beta2=row.RewardBeta2)
        agent_class = QLearningAgent
        param_grid ={'learning_rates': [0.09, 0.1, 0.11],
                    'gamma_rates': [round(0.80 + x * 0.025, 3) for x in range(9)],
                    'temperature_values': [round(0.75 + x * 0.25, 3) for x in range(3)]}
        gridsearch = GridSearch(agent_class=agent_class, env=env, param_grid=param_grid, n_episodes=50000, seed=42, trial_class=0)
        gridsearch.fit()    
        learning_rates.append(gridsearch.best_agent.learning_rate)
        gamma_rates.append(gridsearch.best_agent.gamma)
        temperature_values.append(gridsearch.best_agent.tau)
    df['LearningRate'] = learning_rates
    df['Gamma'] = gamma_rates
    df['Temperature'] = temperature_values
    save_path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' +  method + 'ModelParams.csv'
    df.to_csv(save_path, index=False)

def loss_func(params, x, cdf):
    mu = params[0]
    sigma = params[1]
    pred_cdf = norm.cdf(x, loc=mu, scale=sigma)
        
    return np.max(abs(pred_cdf - cdf))

def fit_normal(dt):
    x = np.linspace(min(dt), max(dt), 1000)
    cdf = np.searchsorted(np.sort(dt), x, side="right") / len(dt)
    initial_params = np.array([np.mean(dt), np.std(dt)])
    result = minimize(loss_func, initial_params, args=(x, cdf), method='Nelder-Mead')
    mu, sigma = result.x
    return mu, sigma

def best_model_comparison(method = 'linear'):
    df_monkey = pd.read_parquet("../db/dftest.parquet.gzip")
    df_path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' +  method + '.csv'
    df = pd.read_csv(df_path)
    show = False
    dict_column = {1: '_easy', 2: '_ambiguous', 3: '_misleading'}
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_class = {1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
    for row in df.itertuples():
        slow = row.PostInterval == 150
        env = TokenTaskEnv(slow, 4, r_value=row.RewardValue, r_ratio=row.RewardRatio, r_beta1=row.RewardBeta1, r_beta2=row.RewardBeta2)
        agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
        dfm = df_monkey[(df_monkey['idSubject'] == row.Monkey) & (df_monkey['nPostInterval'] == row.PostInterval)]
        mk_dt = list(get_monkey_dt(dfm))
        states_list_column = dfm['StatesList'].values
        dt_random, model_dt_random = agent_evaluation_random(agent)
        mu_easy, sigma_easy = fit_normal(dt_random[0])
        mu_ambi, sigma_ambi = fit_normal(dt_random[1])
        mu_misl, sigma_misl = fit_normal(dt_random[2])
        mu_fit = [mu_easy, mu_ambi, mu_misl]
        sigma_fit = [sigma_easy, sigma_ambi, sigma_misl]
        mu_interp = [row.MuEasy, row.MuAmbiguous, row.MuMisleading]
        sigma_interp = [row.SigmaEasy, row.SigmaAmbiguous, row.SigmaMisleading]
        dt, model_dt = agent_evaluation(agent, states_list_column)
        path = '../normals/distance/best/comparison/Monkey' + str(row.Monkey) + '/' + dict_post[slow] + '/monkey_data/'  
        if not os.path.exists(path):
            os.makedirs(path)
        for i in range(3):
            x_min = min(min(model_dt[i]), min(dt[i]), min(mk_dt[i]))
            x_max = max(max(model_dt[i]), max(dt[i]), max(mk_dt[i]))
            model_x = np.arange(x_min, x_max, 50)
            x = np.linspace(x_min, x_max, 1000)
            plot_path = path + str(i) + '_model_distribution_trial_class' + dict_column[i+1] + '.png'
            title = 'Monkey ' + str(row.Monkey) + ' ' + dict_post[slow] + ' ( ' + dict_class[i+1] + ' trials )'
            plt.draw_multiple_pdf_cdf_interpolation([model_dt[i], dt[i], mk_dt[i]], [model_x, x, x], title, ['Model', 'Model with noise (MWN)',
                                                    'Monkey ' + str(row.Monkey)], mu_fit[i], sigma_fit[i], mu_interp[i], sigma_interp[i], show, plot_path)

        #Model vs Monkey
        x_min = min(np.min(array) for array in model_dt + dt + mk_dt)
        x_max = max(np.max(array) for array in model_dt + dt + mk_dt)
        model_x = np.arange(x_min, x_max, 50)
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Model ' + dict_post[slow] 
        label = ['Model', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '4_model_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(np.searchsorted(np.sort(model_dt[i]), x, side="right") / len(dt[i]))
            model_pdf.append(gaussian_kde(model_dt[i])(model_x))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [model_x, x], title, label, show, plot_path)

        #Model with noise vs Monkey
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Model with noise (MWN) ' + dict_post[slow] 
        label = ['Model with noise', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '5_model_with_noise_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(np.searchsorted(np.sort(dt[i]), x, side="right") / len(model_dt[i]))
            model_pdf.append(gaussian_kde(dt[i])(x))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)
    
        #Fitted normal (MWN) vs Monkey
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Fitted normal (MWN) ' + dict_post[slow] 
        label = ['Fitted normal (MWN)', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '6_fitted_normal_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(norm.cdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
            model_pdf.append(norm.pdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)

        #Interpolated normal vs Monkey
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Interpolated normal ' + dict_post[slow] 
        label = ['Interpolated normal', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '7_interpolated_normal_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(norm.cdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
            model_pdf.append(norm.pdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)

        #Interpolated normal vs Fitted normal (MWN)
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' Fitted normal (MWN) vs Interpolated normal ' + dict_post[slow] 
        label = ['Interpolated normal', 'Fitted normal (MWN)']
        model_cdf = []
        model_pdf = []
        f_model_cdf = []
        f_model_pdf = []
        plot_path = path + '3_interpolated_normal_vs_fitted_normal.png'
        for i in range(3):
            f_model_cdf.append(norm.cdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
            f_model_pdf.append(norm.pdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
            model_cdf.append(norm.cdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
            model_pdf.append(norm.pdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, f_model_pdf, f_model_cdf, [x, x], title, label, show, plot_path)

        path = '../normals/distance/best/comparison/Monkey' + str(row.Monkey) + '/' + dict_post[slow] + '/random_data/'  
        dt = dt_random
        model_dt = model_dt_random
        if not os.path.exists(path):
            os.makedirs(path)
        for i in range(3):
            x_min = min(min(model_dt[i]), min(dt[i]), min(mk_dt[i]))
            x_max = max(max(model_dt[i]), max(dt[i]), max(mk_dt[i]))
            model_x = np.arange(x_min, x_max, 50)
            x = np.linspace(x_min, x_max, 1000)
            plot_path = path + str(i) + '_model_distribution_trial_class' + dict_column[i+1] + '.png'
            title = 'Monkey ' + str(row.Monkey) + ' ' + dict_post[slow] + ' ( ' + dict_class[i+1] + ' trials )'
            plt.draw_multiple_pdf_cdf_interpolation([model_dt[i], dt[i], mk_dt[i]], [model_x, x, x], title, ['Model', 'Model with noise (MWN)',
                                                    'Monkey ' + str(row.Monkey)], mu_fit[i], sigma_fit[i], mu_interp[i], sigma_interp[i], show, plot_path)

        #Model vs Monkey
        x_min = min(np.min(array) for array in model_dt + dt + mk_dt)
        x_max = max(np.max(array) for array in model_dt + dt + mk_dt)
        model_x = np.arange(x_min, x_max, 50)
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Model ' + dict_post[slow] 
        label = ['Model', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '4_model_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(np.searchsorted(np.sort(model_dt[i]), x, side="right") / len(model_dt[i]))
            model_pdf.append(gaussian_kde(model_dt[i])(model_x))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [model_x, x], title, label, show, plot_path)

        #Model with noise vs Monkey
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Model with noise (MWN) ' + dict_post[slow] 
        label = ['Model with noise', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '5_model_with_noise_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(np.searchsorted(np.sort(dt[i]), x, side="right") / len(dt[i]))
            model_pdf.append(gaussian_kde(dt[i])(x))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)
    
        #Fitted normal (MWN) vs Monkey
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Fitted normal (MWN) ' + dict_post[slow] 
        label = ['Fitted normal (MWN)', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '6_fitted_normal_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(norm.cdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
            model_pdf.append(norm.pdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)

        #Interpolated normal vs Monkey
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' vs Interpolated normal ' + dict_post[slow] 
        label = ['Interpolated normal', 'Monkey ' + str(row.Monkey)]
        mk_pdf = []
        model_pdf = []
        mk_cdf = []
        model_cdf = []
        plot_path = path + '7_interpolated_normal_vs_monkey.png'
        for i in range(3):
            mk_cdf.append(np.searchsorted(np.sort(mk_dt[i]), x, side="right") / len(mk_dt[i]))
            mk_pdf.append(gaussian_kde(mk_dt[i])(x))
            model_cdf.append(norm.cdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
            model_pdf.append(norm.pdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, mk_pdf, mk_cdf, [x, x], title, label, show, plot_path)

        #Interpolated normal vs Fitted normal (MWN)
        x = np.linspace(x_min, x_max, 1000)
        title = 'Monkey ' + str(row.Monkey) + ' Fitted normal (MWN) vs Interpolated normal ' + dict_post[slow] 
        label = ['Interpolated normal', 'Fitted normal (MWN)']
        model_cdf = []
        model_pdf = []
        f_model_cdf = []
        f_model_pdf = []
        plot_path = path + '3_interpolated_normal_vs_fitted_normal.png'
        for i in range(3):
            f_model_cdf.append(norm.cdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
            f_model_pdf.append(norm.pdf(x, loc=mu_fit[i], scale=sigma_fit[i]))
            model_cdf.append(norm.cdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
            model_pdf.append(norm.pdf(x, loc=mu_interp[i], scale=sigma_interp[i]))
        plt.draw_pdf_cdf_vs_monkey(model_pdf, model_cdf, f_model_pdf, f_model_cdf, [x, x], title, label, show, plot_path)

def create_collage(monkey = 1, slow = True, random = False):
    dict_post = {True: 'Slow', False: 'Fast'}
    dict_random = {True: 'random_data', False: 'monkey_data'}
    path = '../normals/distance/best/comparison/Monkey' + str(monkey) + '/' + dict_post[slow] + '/' + dict_random[random] + '/'
    folder = path
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith('.png'))

    images = [Image.open(os.path.join(folder, f)).convert('RGB') for f in files]
    width, height = images[0].size
    collage = Image.new('RGB', (4 * width, 2 * height), 'white')

    for i, img in enumerate(images): collage.paste(img, ((i % 4) * width, (i // 4) * height))

    save_path = '../normals/distance/best/comparison/Monkey' + str(monkey) + '/' + 'Monkey_' + str(monkey) + dict_post[slow] +\
          '_' + dict_random[random] + '.png'
    collage.save(save_path)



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

def reward_rate_comparison(method = 'linear'):
    path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' +  method + 'ModelParams.csv'
    df = pd.read_csv(path)
    show = False
    for row in df.itertuples():
        print(row[:7])
        slow = row.PostInterval == 150
        env = TokenTaskEnv(slow, 4, r_value=row.RewardValue, r_ratio=row.RewardRatio, r_beta1=row.RewardBeta1, r_beta2=row.RewardBeta2)
        best_agent = QLearningAgent(learning_rate=row.LearningRate, gamma=row.Gamma, tau=row.Temperature, seed=42, env=env)
        agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)
        best_rr, best_eps = get_reward_rate(best_agent)
        rr, eps = get_reward_rate(agent)
        path = '../normals/distance/best/monkey' + str(row.Monkey) + '/reward_rate/'
        if not os.path.exists(path):
                os.makedirs(path)
        plot_path = path + 'RewardRateComparison_PostInterval_' + str(row.PostInterval) + '.png'
        label = ['Best Model', 'Model']
        title = 'Reward Rate Comparison During Learning'
        plt.draw_reward_rate_ep([best_rr, rr], eps, title, label, show, plot_path)

def read_minimize_multiclass(method = 'linear'):
    path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' +  method + '.csv'
    df = pd.read_csv(path)
        
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)  

    print(df)
    print(df[['Monkey', 'PostInterval', 'RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2']])


#init_minimize_multiclass()
#read_minimize_multiclass()
#test_minimize_result_multiclass()
#search_best_params_agent()
#best_model_comparison()
for i in range(1,3):
    for j in [True, False]:
        for k in [True, False]:
            create_collage(i,j,k)