import pandas as pd
import numpy as np
import plots as plt
import os
import re
from PIL import Image
from scipy.io import loadmat

def create_matrix_images(trial_class = 0, slow = True):
    
    dict_class = {0: 'All', 1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
    lpath = '../normals/Normal_Data_Random_' + dict_class[trial_class] + '_Slow_' + str(slow) + '.mat'
    data = loadmat(lpath)
    matrix_mu = data['matrix_mu'].astype(np.float64)
    matrix_sigma = data['matrix_sigma'].astype(np.float64)
    r_value = data['r_value'].flatten().astype(np.float64)
    r_ratio = data['r_ratio'].flatten().astype(np.float64)
    r_beta1 = data['r_beta1'].flatten().astype(np.float64)
    r_beta2 = data['r_beta2'].flatten().astype(np.float64)
    path = "../normals/plots/slow" + str(slow) + '/' + dict_class[trial_class]
    show = False
    #Fixed Reward Function Value and Ratio Parameter
    plot_path = path + '/surface/mu'
    if not os.path.exists(plot_path):
        os.makedirs(plot_path) 

    for i in range(matrix_mu.shape[0]):
        for j in range(matrix_mu.shape[1]):
            img_path = plot_path + '/Surface_Mu_r_value=' + str(r_value[i]) + '&r_ratio=' + str(r_ratio[j]) + '.webp'
            matrix = matrix_mu[i,j,:,:]
            plt.draw_surface_matrix(matrix, r_beta2, r_beta1, 'r_beta2', 'r_beta1', 'Matrix Approx r_value=' + str(r_value[i]) + ' & r_ratio=' + str(r_ratio[j]), 'Mu', show, img_path)

    plot_path = path + '/surface/sigma'
    if not os.path.exists(plot_path):
        os.makedirs(plot_path)

    for i in range(matrix_sigma.shape[0]):
        for j in range(matrix_sigma.shape[1]):
            img_path = plot_path + '/Surface_Sigma_r_value=' + str(r_value[i]) + '&r_ratio=' + str(r_ratio[j]) + '.webp'
            matrix = matrix_sigma[i,j,:,:]
            plt.draw_surface_matrix(matrix, r_beta2, r_beta1, 'r_beta2', 'r_beta1', 'Matrix Approx r_value=' + str(r_value[i]) + ' & r_ratio=' + str(r_ratio[j]), 'Sigma', show, img_path)

    plot_path = path + '/image/mu'
    if not os.path.exists(plot_path):
        os.makedirs(plot_path) 

    for i in range(matrix_mu.shape[0]):
        for j in range(matrix_mu.shape[1]):
            img_path = plot_path + '/Image_Mu_r_value=' + str(r_value[i]) + '&r_ratio=' + str(r_ratio[j]) + '.webp'
            matrix = matrix_mu[i,j,:,:]
            plt.draw_im_matrix(matrix, r_beta2, r_beta1, 'r_beta2', 'r_beta1', 'Matrix Approx r_value=' + str(r_value[i]) + ' & r_ratio=' + str(r_ratio[j]), 'Mu', show, img_path)

    plot_path = path + '/image/sigma'
    if not os.path.exists(plot_path):
        os.makedirs(plot_path)

    for i in range(matrix_sigma.shape[0]):
        for j in range(matrix_sigma.shape[1]):
            img_path = plot_path + '/Image_Sigma_r_value=' + str(r_value[i]) + '&r_ratio=' + str(r_ratio[j]) + '.webp'
            matrix = matrix_sigma[i,j,:,:]
            plt.draw_im_matrix(matrix, r_beta2, r_beta1, 'r_beta2', 'r_beta1', 'Matrix Approx r_value=' + str(r_value[i]) + ' & r_ratio=' + str(r_ratio[j]), 'Sigma', show, img_path)


    for i in range(matrix_sigma.shape[0]):
        for j in range(matrix_sigma.shape[1]):
            plot_path = path + '/distribution' + '/r_value=' + str(r_value[i]) + '&r_ratio=' + str(r_ratio[j])
            if not os.path.exists(plot_path):
                os.makedirs(plot_path) 
            for k in range(matrix_sigma.shape[2]):
                mu_array = matrix_mu[i,j,k,:]
                sigma_array = matrix_sigma[i,j,k,:]
                img_path = plot_path + '/Reward_beta1=' + str(r_beta1[k]) + '.webp'
                plt.draw_cdf_pdf_array(mu_array, sigma_array, r_beta1, 'r_beta2', show, img_path)
                mu_array = matrix_mu[i,j,:,k]
                sigma_array = matrix_sigma[i,j,:,k]
                img_path = plot_path + '/Reward_beta2=' + str(r_beta2[k]) + '.webp'
                plt.draw_cdf_pdf_array(mu_array, sigma_array, r_beta2, 'r_beta1', show, img_path)

def plot_best_params_1class(slow = True, monkey = 1, trial_class = 0):
    m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best_3classes.parquet.gzip'
    df = pd.read_parquet(m_path)
    if slow:
        post = 150
        p = '/slow/'
    else:
        post = 50
        p = '/fast/'
    dict_class = {0: 'easy', 1: 'ambiguous', 2: 'misleading'}
    df_monkey = pd.read_parquet('../db/dftest.parquet.gzip')
    df_monkey = df_monkey[(df_monkey['idSubject'] == monkey) & (df_monkey['nPostInterval'] == post)]
    df_class = df_monkey[df_monkey['Class'] == dict_class[trial_class]]
    dt_class = df_class['DT'].values.copy()
    dt = [dt_class]
    columns = {0: '_easy', 1: '_ambiguous', 2: '_misleading'}
    global_min = df['KSdistance' + columns[trial_class]].min()
    global_max = df['KSdistance' + columns[trial_class]].max()
    show = True
    path = '../normals/plots/monkey_' + dict_class[trial_class] + '/' + str(monkey) + p
    if not os.path.exists(path):
                    os.makedirs(path) 
    for (r_value, r_ratio), group in df.groupby(['RewardValue', 'RewardRatio']):
        matrix = group.pivot_table(
            index='RewardBeta1',
            columns='RewardBeta2',
            values='KSdistance' + columns[trial_class],
            aggfunc='first'
        )
        min_row = group.loc[group['KSdistance' + columns[trial_class]].idxmin()]
        point = [min_row['RewardBeta2'], min_row['RewardBeta1']]
        point2 = text_coordinates(point)
        mu = [min_row['Mu' + columns[trial_class]]]
        sigma = [min_row['Sigma' + columns[trial_class]]]
        plot_path = path + '/Image_KSdistance_r_value=' + str(r_value) + '&r_ratio=' + str(r_ratio) + '.png'
        title = 'Reward Value=' + str(r_value) + ' & Ratio=' + str(r_ratio) + ' Monkey Nº' + str(monkey) + ' Post-Decision=' + str(post) + ' ms'
        color = ['blue', 'green', 'red']
        label = ['easy', 'ambiguous', 'misleading']
        print(point)
        plt.draw_im_and_cdf(matrix.to_numpy(), matrix.columns, matrix.index, 'r_beta2', 'r_beta1', global_min, global_max, [point], [min_row['KSdistance' + columns[trial_class]]], [point2], title, 'KS Distance', dt, mu, sigma, [color[trial_class]], [label[trial_class]], show, plot_path)


def plot_best_params_2classes(slow = True, monkey = 1):
    m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best.parquet.gzip'
    df = pd.read_parquet(m_path)
    if slow:
        post = 150
        p = '/slow/'
    else:
        post = 50
        p = '/fast/'
    df_monkey = pd.read_parquet('../db/dftest.parquet.gzip')
    df_monkey = df_monkey[(df_monkey['idSubject'] == monkey) & (df_monkey['nPostInterval'] == post)]
    df_easy = df_monkey[df_monkey['Class'] == 'easy']
    df_ambi = df_monkey[df_monkey['Class'] == 'ambiguous']
    dt_easy = df_easy['DT'].values.copy()
    dt_ambi = df_ambi['DT'].values.copy()
    dt = [dt_easy, dt_ambi]
    global_min = df['KSdistance'].min()
    global_max = df['KSdistance'].max()
    show = False
    path = "../normals/plots/monkey/" + str(monkey) + p
    if not os.path.exists(path):
                    os.makedirs(path) 
    for (r_value, r_ratio), group in df.groupby(['RewardValue', 'RewardRatio']):
        matrix = group.pivot_table(
            index='RewardBeta1',
            columns='RewardBeta2',
            values='KSdistance',
            aggfunc='first'
        )
        min_row = group.loc[group['KSdistance'].idxmin()]
        point = [min_row['RewardBeta2'], min_row['RewardBeta1']]
        point2 = text_coordinates(point)
        mu = [min_row['Mu_easy'], min_row['Mu_ambiguous']]
        sigma = [min_row['Sigma_easy'], min_row['Sigma_ambiguous']]
        plot_path = path + '/Image_KSdistance_r_value=' + str(r_value) + '&r_ratio=' + str(r_ratio) + '.png'
        title = 'Reward Value=' + str(r_value) + ' & Ratio=' + str(r_ratio) + ' Monkey Nº' + str(monkey) + ' Post-Decision=' + str(post) + ' ms'
        color = ['blue', 'green']
        label = ['easy', 'ambiguous']
        plt.draw_im_and_cdf(matrix.to_numpy(), matrix.columns, matrix.index, 'r_beta2', 'r_beta1', global_min, global_max, [point], [min_row['KSdistance']], [point2], title, 'KS Distance', dt, mu, sigma, color, label, show, plot_path)

def plot_best_params_2classes_split(slow = True, monkey = 1):
    m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best.parquet.gzip'
    df = pd.read_parquet(m_path)
    if slow:
        post = 150
        p = '/slow/'
    else:
        post = 50
        p = '/fast/'
    df_monkey = pd.read_parquet('../db/dftest.parquet.gzip')
    df_monkey = df_monkey[(df_monkey['idSubject'] == monkey) & (df_monkey['nPostInterval'] == post)]
    df_easy = df_monkey[df_monkey['Class'] == 'easy']
    df_ambi = df_monkey[df_monkey['Class'] == 'ambiguous']
    dt_easy = df_easy['DT'].values.copy()
    dt_ambi = df_ambi['DT'].values.copy()
    dt = [dt_easy, dt_ambi]
    global_min = df['KSdistance'].min()
    global_max = df['KSdistance'].max()
    show = False
    path = "../normals/plots/monkey2in1/" + str(monkey) + p
    if not os.path.exists(path):
                    os.makedirs(path) 
    for (r_value, r_ratio), group in df.groupby(['RewardValue', 'RewardRatio']):
        matrix = group.pivot_table(
            index='RewardBeta1',
            columns='RewardBeta2',
            values='KSdistance',
            aggfunc='first'
        )
        point = []
        tpoint = []
        min_val = []
        mu = []
        sigma = []
        columns = {0: '_easy', 1: '_ambiguous'}
        for i in range(2):
            min_row = group.loc[group['KSdistance' + columns[i]].idxmin()]
            p = [min_row['RewardBeta2'], min_row['RewardBeta1']]
            point.append(p.copy())
            tpoint.append(text_coordinates(p))
            min_val.append(min_row['KSdistance' + columns[i]])
            mu.append(min_row['Mu' + columns[i]])
            sigma.append(min_row['Sigma' + columns[i]])
        plot_path = path + '/Image_KSdistance_r_value=' + str(r_value) + '&r_ratio=' + str(r_ratio) + '.png'
        title = 'Reward Value=' + str(r_value) + ' & Ratio=' + str(r_ratio) + ' Monkey Nº' + str(monkey) + ' Post-Decision=' + str(post) + ' ms'
        color = ['blue', 'green']
        label = ['easy', 'ambiguous']
        plt.draw_im_and_cdf(matrix.to_numpy(), matrix.columns, matrix.index, 'r_beta2', 'r_beta1', global_min, global_max, point, min_val, tpoint, title, 'KS Distance', dt, mu, sigma, color, label, show, plot_path)


def plot_best_params_3classes_split(slow = True, monkey = 1):
    m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best_3classes.parquet.gzip'
    df = pd.read_parquet(m_path)
    if slow:
        post = 150
        p = '/slow/'
    else:
        post = 50
        p = '/fast/'
    df_monkey = pd.read_parquet('../db/dftest.parquet.gzip')
    df_monkey = df_monkey[(df_monkey['idSubject'] == monkey) & (df_monkey['nPostInterval'] == post)]
    df_easy = df_monkey[df_monkey['Class'] == 'easy']
    df_ambi = df_monkey[df_monkey['Class'] == 'ambiguous']
    df_misl = df_monkey[df_monkey['Class'] == 'misleading']
    dt_easy = df_easy['DT'].values.copy()
    dt_ambi = df_ambi['DT'].values.copy()
    dt_misl = df_misl['DT'].values.copy()
    dt = [dt_easy, dt_ambi, dt_misl]
    global_min = df['KSdistance'].min()
    global_max = df['KSdistance'].max()
    show = False
    path = "../normals/plots/monkey3in1/" + str(monkey) + p
    if not os.path.exists(path):
                    os.makedirs(path) 
    for (r_value, r_ratio), group in df.groupby(['RewardValue', 'RewardRatio']):
        matrix = group.pivot_table(
            index='RewardBeta1',
            columns='RewardBeta2',
            values='KSdistance',
            aggfunc='first'
        )
        point = []
        tpoint = []
        min_val = []
        mu = []
        sigma = []
        columns = {0: '_easy', 1: '_ambiguous', 2: '_misleading'}
        for i in range(3):
            min_row = group.loc[group['KSdistance' + columns[i]].idxmin()]
            p = [min_row['RewardBeta2'], min_row['RewardBeta1']]
            point.append(p.copy())
            tpoint.append(text_coordinates(p))
            min_val.append(min_row['KSdistance' + columns[i]])
            mu.append(min_row['Mu' + columns[i]])
            sigma.append(min_row['Sigma' + columns[i]])
        plot_path = path + '/Image_KSdistance_r_value=' + str(r_value) + '&r_ratio=' + str(r_ratio) + '.png'
        title = 'Reward Value=' + str(r_value) + ' & Ratio=' + str(r_ratio) + ' Monkey Nº' + str(monkey) + ' Post-Decision=' + str(post) + ' ms'
        color = ['blue', 'green', 'red']
        label = ['easy', 'ambiguous', 'misleading']
        plt.draw_im_and_cdf(matrix.to_numpy(), matrix.columns, matrix.index, 'r_beta2', 'r_beta1', global_min, global_max, point, min_val, tpoint, title, 'KS Distance', dt, mu, sigma, color, label, show, plot_path)

def text_coordinates(point):
    r_point = [0,0]
    if point[0] >= 8:
        r_point[0] = point[0] - 1
    else:
        r_point[0] = point[0] + 1
    if point[1] >= 8:
        r_point[1] = point[1] - 1
    else:
        r_point[1] = point[1] + 1
    return r_point

def create_collage(slow = True, monkey = 1):
    if slow:
        p = '/slow/'
    else:
        p = '/fast/'
    path = '../normals/plots/monkey3in1/'
    folder = path + str(monkey) + p
    r_values = [5, 7, 9, 11, 14, 17, 20, 24]

    files = [f for f in os.listdir(folder) if f.lower().endswith('.png')]
    files = sorted(files, key=lambda f: r_values.index(int(re.search(r'r_value=(\d+)', f).group(1))))

    images = [Image.open(os.path.join(folder, f)).convert('RGB') for f in files]
    width, height = images[0].size
    collage = Image.new('RGB', (8 * width, 8 * height), 'white')

    for i, img in enumerate(images): collage.paste(img, ((i % 8) * width, (i // 8) * height))

    save_path = path + 'Monkey_' + str(monkey) + '_Slow_' + str(slow) + '.png'
    collage.save(save_path)

for i in range(2):
    for j in [True, False]:
        plot_best_params_1class(j, i+1, 0)
        create_collage(j,i+1)