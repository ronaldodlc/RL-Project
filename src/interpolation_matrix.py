import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import savemat
from scipy.interpolate import RegularGridInterpolator

def load_table(slow = True, trial_class = 0):
    dict_class = {0: 'all/', 1: 'easy/', 2: 'ambiguous/', 3: 'misleading/'}
    
    normal_path = '../normals/random/' + dict_class[trial_class]

    matrix_mu = np.ndarray((8,8,8,8))
    matrix_sigma = np.ndarray((8,8,8,8))

    r_value = [5, 7, 9, 11, 14, 17, 20, 24]
    r_ratio = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    r_beta1 = [0.5, 1.0, 1.5, 2.0, 4.0, 6.0, 8.0, 10.0]
    r_beta2 = [0.5, 1.0, 1.5, 2.0, 4.0, 6.0, 8.0, 10.0]

    for i in range(8):
        for j in range(8):
            for k in range(8):
                for l in range(8):
                    normal = np.load(normal_path + 'r_value' + str(r_value[i]) + 'r_ratio' + str(r_ratio[j]) + 'r_beta1' + str(r_beta1[k]) + 'r_beta2' +\
                                    str(r_beta2[l]) +'slow' + str(slow) + '.npy')
                    #values = normal[:4]
                    mu, sigma = normal[-2:]
                    matrix_mu[i,j,k,l] = mu
                    matrix_sigma[i,j,k,l] = sigma

    return matrix_mu, matrix_sigma

def save_table(matrix_mu, matrix_sigma, slow = True, trial_class = 0):
    dict_class = {0: 'All', 1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
    r_value = [5, 7, 9, 11, 14, 17, 20, 24]
    r_ratio = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
    r_beta1 = [0.5, 1, 1.5, 2, 4, 6, 8, 10]
    r_beta2 = [0.5, 1, 1.5, 2, 4, 6, 8, 10]
    path = '../normals/Normal_Data_Random_' + dict_class[trial_class] + '_Slow_' + str(slow) + '.mat'
    savemat(path, {'matrix_mu': matrix_mu, 'matrix_sigma': matrix_sigma, 'r_value': r_value, 'r_ratio': r_ratio, 'r_beta1': r_beta1, 'r_beta2': r_beta2}, do_compression=True)

def interpolate_func(matrix_mu, matrix_sigma, trial_class):

    r_value = [5, 7, 9, 11, 14, 17, 20, 24]
    r_ratio = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
    r_beta1 = [0.5, 1, 1.5, 2, 4, 6, 8, 10]
    r_beta2 = [0.5, 1, 1.5, 2, 4, 6, 8, 10]

    inter_mu = RegularGridInterpolator((r_value, r_ratio, r_beta1, r_beta2), matrix_mu, method='linear')
    inter_sigma = RegularGridInterpolator((r_value, r_ratio, r_beta1, r_beta2), matrix_sigma, method='linear')

    pts = np.array([[6.5, 1.2, 3, 5]])
    print('Mu:', inter_mu(pts))
    print('Sigma:', inter_sigma(pts))
    print('trial_class =', trial_class)
    print('mu, sigma =',[float(inter_mu(pts)[0]), float(inter_sigma(pts)[0])])
    

for i in range(4):
    print(i,True)
    matrix_mu, matrix_sigma = load_table(True, i)
    save_table(matrix_mu, matrix_sigma, True, i)
    print(i,False)
    matrix_mu, matrix_sigma = load_table(False, i)
    save_table(matrix_mu, matrix_sigma, False, i)