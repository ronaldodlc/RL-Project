import numpy as np
import pandas as pd
import plots as plt
from scipy.optimize import minimize
from scipy.stats import gaussian_kde
from scipy.stats import kstest
from scipy.stats import norm

def loss_func(params, x, cdf):
    mu = params[0]
    sigma = params[1]
    pred_cdf = norm.cdf(x, loc=mu, scale=sigma)
        
    return np.max(abs(pred_cdf - cdf))

def create_pdf(dt):
    x = np.linspace(min(dt), max(dt), 1000)
    cdf = np.searchsorted(np.sort(dt), x, side="right") / len(dt)
    initial_params = np.array([np.mean(dt), np.std(dt)])
    result = minimize(loss_func, initial_params, args=(x, cdf), method='Nelder-Mead')
    mu, sigma = result.x
    result = kstest(dt, lambda x: norm.cdf(x, loc=mu, scale=sigma))
    
    pred_cdf = norm.cdf(x, loc=mu, scale=sigma)
    distance = np.max(abs(pred_cdf - cdf))
    if(False):
        pdf = gaussian_kde(dt)(x)
        pred_pdf = norm.pdf(x, loc=mu, scale=sigma)
        print("Sigma:", sigma)
        print("Mu:", mu)
        print("Mean DT:", np.mean(dt))
        print("Std DT:", np.std(dt))
        print("KS Distance:",result.statistic)
        print("KS P-value:", result.pvalue)
        print("Max Cdf Dif:", np.max(abs(cdf - pred_cdf)))
        plt.draw_pdf_cdf(pdf, pred_pdf, cdf, pred_cdf, x)

    return mu, sigma, result.statistic, result.pvalue, distance


def save_pdf(r_params, mu, sigma, slow, trial_class):
    r_value = r_params[0]
    r_ratio = r_params[1]
    r_beta1 = r_params[2]
    r_beta2 = r_params[3]

    dict_class = {0: 'all/', 1: 'easy/', 2: 'ambiguous/', 3: 'misleading/'}

    normal_path = '../normals/random/' + dict_class[trial_class] + 'r_value' + str(r_value) + 'r_ratio' + str(r_ratio) +\
                            'r_beta1' + str(r_beta1) + 'r_beta2' + str(r_beta2) + 'slow' + str(slow) + '.npy'

    normal = np.concatenate((r_params, [mu, sigma]))

    np.save(normal_path, normal)

def read_pdf(slow = True, trial_class = 0):    
    info_path = '../normals/distance/model/Distance_modelsRandomSlow' + str(slow) + '.parquet.gzip'
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    if trial_class > 0:
        info_path = '../normals/distance/model/Distance_modelsRandomSlow' + str(slow) + '_' + str(dict_class[trial_class]) + '.parquet.gzip'

    df = pd.read_parquet(info_path)
    
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)

    print('Kolmogorov-Smirnov Distance')
    print(df.sort_values(by='KSdistance', ascending=False).head(20))

    print('Approximation of Kolmogorov-Smirnov Distance')
    print(df.sort_values(by='ApproxKSdistance', ascending=False).head(20))

def init_models_approx(df, slow = True, trial_class = 0):
    matrix = []
    models_path = '../models/random/'
    info_path = '../normals/distance/model/Distance_modelsRandomSlow' + str(slow) + '.parquet.gzip'
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    if trial_class > 0:
        df_env = pd.read_parquet('../models/EnviromentInfo.parquet.gzip')
        df_class = df_env['Class'].values.copy()
        idx = np.array([i for i, val in enumerate(df_class) if val == dict_class[trial_class]])
        info_path = '../normals/distance/model/Distance_modelsRandomSlow' + str(slow) + '_' + str(dict_class[trial_class]) + '.parquet.gzip'

    for row in df.itertuples():
        print('Reward Value:', row.r_value, 'Reward Ratio:' , row.r_ratio, 'Reward Beta 1:', row.r_beta1, 'Reward Beta 2:', row.r_beta2, 'Class:', dict_class[trial_class])           
        dt_path = models_path + 'r_value' + str(row.r_value) + 'r_ratio' + string(row.r_ratio) + 'r_beta1' + string(row.r_beta1) + 'r_beta2' + string(row.r_beta2) + 'slow' + str(slow) + 'DT.npy'
        dt = np.load(dt_path)
        if trial_class > 0:
            dt = np.array([dt[i] for i in idx])
        mu, sigma, distance, pvalue, approx_distance = create_pdf(dt)
        save_pdf([row.r_value, row.r_ratio, row.r_beta1, row.r_beta2], mu, sigma, slow, trial_class)
        mean = np.mean(dt)
        std = np.std(dt)
        matrix.append([row.r_value, row.r_ratio, row.r_beta1, row.r_beta2, mu, sigma, mean, std, distance, pvalue, approx_distance])

    df_info = pd.DataFrame(matrix, columns=['RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2',  'Mu', 'Sigma', 'Mean DT', 'Std DT', 'KSdistance', 'KSpValue', 'ApproxKSdistance'])
    df_info.to_parquet(info_path, compression='gzip')

def models_distance(dt, mu, sigma):
    x = np.linspace(min(dt), max(dt), 1000)
    cdf = np.searchsorted(np.sort(dt), x, side="right") / len(dt)
    pred_cdf = norm.cdf(x, loc=mu, scale=sigma)
    result = kstest(dt, lambda x: norm.cdf(x, loc=mu, scale=sigma))
    if(False):
        pred_pdf = norm.pdf(x, loc=mu, scale=sigma)
        pdf = gaussian_kde(dt)(x)
        print("Sigma:", sigma)
        print("Mu:", mu)
        print("Mean DT:", np.mean(dt))
        print("Std DT:", np.std(dt))
        print("KS Distance:",result.statistic)
        print("KS P-value:", result.pvalue)
        print("Max Cdf Dif:", np.max(abs(cdf - pred_cdf)))
        plt.draw_pdf_cdf(pdf, pred_pdf, cdf, pred_cdf, x)
    return result.statistic, result.pvalue, np.max(np.abs(pred_cdf - cdf))

def init_models_distance(df, slow = True, trial_class = 0, monkey = 1):
    matrix = []
    distance_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '.parquet.gzip'
    if slow:
        post = 150
    else:
        post = 50
    df_monkey = pd.read_parquet('../db/dftest.parquet.gzip')
    df_monkey = df_monkey[(df_monkey['idSubject'] == monkey) & (df_monkey['nPostInterval'] == post)]
    dict_class = { 0: 'all/', 1: 'easy/', 2: 'ambiguous/', 3: 'misleading/'}
    if trial_class > 0:
        df_monkey = df_monkey[df_monkey['Class'] == dict_class[trial_class][:-1]]
        distance_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_' + str(dict_class[trial_class][:-1]) + '.parquet.gzip'
    dt = df_monkey['DT'].values.copy()
    for row in df.itertuples():
        print('Reward Value:', row.r_value, 'Reward Ratio:' , row.r_ratio, 'Reward Beta 1:', row.r_beta1, 'Reward Beta 2:', row.r_beta2, 'Class:', dict_class[trial_class][:-1]) 
        normal_path = '../normals/random/' + dict_class[trial_class] + 'r_value' + str(row.r_value) + 'r_ratio' + str(row.r_ratio) +\
                        'r_beta1' + str(row.r_beta1) + 'r_beta2' + str(row.r_beta2) + 'slow' + str(slow) + '.npy'
        normal = np.load(normal_path)
        mu, sigma = normal[-2:]
        distance, pvalue, approx_distance = models_distance(dt, mu, sigma)
        matrix.append([row.r_value, row.r_ratio, row.r_beta1, row.r_beta2, mu, sigma, distance, pvalue, approx_distance])
    df_distance = pd.DataFrame(matrix, columns=['RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2', 'Mu', 'Sigma', 'KSdistance', 'KSpValue', 'ApproxKSdistance'])
    df_distance.to_parquet(distance_path, compression='gzip')

def read_distance(slow = True, trial_class = 0, monkey = 1):
    distance_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '.parquet.gzip'
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    if trial_class > 0:
        distance_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_' + str(dict_class[trial_class]) + '.parquet.gzip'

    df = pd.read_parquet(distance_path)
    
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)

    print('Kolmogorov-Smirnov Distance')
    print(df.sort_values(by='KSdistance').head(5))

    print('Approximation of Kolmogorov-Smirnov Distance')
    print(df.sort_values(by='ApproxKSdistance').head(5))

def search_best_params_2classes(slow = True, monkey = 1):
    distance_path_e = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_easy.parquet.gzip'
    distance_path_a = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_ambiguous.parquet.gzip'
    df_easy = pd.read_parquet(distance_path_e)
    df_easy = df_easy.drop(columns=['KSpValue'])
    df_ambi = pd.read_parquet(distance_path_a)
    df_ambi = df_ambi.drop(columns=['KSpValue'])
    df = pd.merge(df_easy, df_ambi, on=['RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2'], how='inner', suffixes=('_easy', '_ambiguous'))
    df['KSdistance'] = df['KSdistance_easy'] + df['KSdistance_ambiguous']
    df['ApproxKSdistance'] = df['ApproxKSdistance_easy'] + df['ApproxKSdistance_ambiguous']
    path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best.parquet.gzip'
    df.to_parquet(path, compression='gzip')

def search_best_params_3classes(slow = True, monkey = 1):
    distance_path_e = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_easy.parquet.gzip'
    distance_path_a = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_ambiguous.parquet.gzip'
    distance_path_m = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_misleading.parquet.gzip'
    df_easy = pd.read_parquet(distance_path_e)
    df_easy = df_easy.drop(columns=['KSpValue'])
    df_ambi = pd.read_parquet(distance_path_a)
    df_ambi = df_ambi.drop(columns=['KSpValue'])
    df_misl = pd.read_parquet(distance_path_m)
    df_misl = df_misl.drop(columns=['KSpValue'])
    ids = ['RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2']
    df = (rename_df_columns(df_easy, 'easy').merge(rename_df_columns(df_ambi, 'ambiguous'), on=ids, how='inner').merge(rename_df_columns(df_misl, 'misleading'), on=ids, how='inner'))
    df['KSdistance'] = df['KSdistance_easy'] + df['KSdistance_ambiguous'] + df['KSdistance_misleading']
    df['ApproxKSdistance'] = df['ApproxKSdistance_easy'] + df['ApproxKSdistance_ambiguous'] + df['ApproxKSdistance_misleading']
    path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best_3classes.parquet.gzip'
    df.to_parquet(path, compression='gzip')

def rename_df_columns(df, suffix):
    ids = ['RewardValue', 'RewardRatio', 'RewardBeta1', 'RewardBeta2']
    return df.rename(columns={
        column: f'{column}_{suffix}'
        for column in df.columns if column not in ids
    })

def string(par):
    if float(par).is_integer():
        return str(int(par))
    return str(par) 

def load_models(slow = True):
    df = pd.read_parquet('../models/models_random.parquet.gzip')
    df = df[df['slow'] == slow]
    dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
    for i in range(4):
        #init_models_distance(df, slow, i, 1)        
        print('Trial Class:', dict_class[i], 'Slow:', slow, 'Monkey:', 1)
        read_distance(slow, i, 1)
        print('\n')
        #init_models_distance(df, slow, i, 2)        
        print('Trial Class:', dict_class[i], 'Slow:', slow, 'Monkey:', 2)
        read_distance(slow, i, 2)
        print('\n')


for i in [True, False]:
    load_models(i)
