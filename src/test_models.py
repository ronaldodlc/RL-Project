import numpy as np
import pandas as pd
import plots as plt
from scipy.optimize import minimize
from scipy.stats import gaussian_kde
from scipy.stats import kstest
from scipy.stats import norm

def loss_func(params, x, cdf, dt, pdf):
    mu = params[0]
    sigma = params[1]
    pred_cdf = norm.cdf(x, loc=mu, scale=sigma)
    return np.max(abs(cdf - pred_cdf))
    result = kstest(dt, lambda x: norm.cdf(x, loc=mu, scale=sigma))
    
    return result.statistic
    return np.mean((pred_pdf - dt)**2) * 1e-6

def create_pdf(dt):
    x = np.linspace(min(dt), max(dt), max(dt)-min(dt))
    pdf = gaussian_kde(dt)(x)
    cdf = np.searchsorted(np.sort(dt), x, side="right") / len(dt)

    initial_params = np.array([np.mean(dt), np.std(dt)])
    result = minimize(loss_func, initial_params, args=(x, cdf, dt, pdf), method='Nelder-Mead')
    #result = minimize(loss_func, initial_params, args=(x, pdf), method='COBYLA')
    mu, sigma = result.x
    
    pred_pdf = norm.pdf(x, loc=mu, scale=sigma)
    pred_cdf = norm.cdf(x, loc=mu, scale=sigma)

    
    print("Sigma:", sigma)
    print("Mu:", mu)
    print("Mean DT:", np.mean(dt))
    print("Std DT:", np.std(dt))
    result = kstest(dt, lambda x: norm.cdf(x, loc=mu, scale=sigma))
    print("KS Distance:",result.statistic)
    print("P-value:", result.pvalue)
    print("Max Dif:", np.max(abs(cdf - pred_cdf)))
    print("KS distance:", result.statistic)
    print("p-value:", result.pvalue)
    plt.draw_pdf_cdf(pdf, pred_pdf, cdf, pred_cdf, x)
    return mu, sigma

def string(par):
    if float(par).is_integer():
        return str(int(par))
    return str(par) 

balanced = False
slow = True
models_path = '../models/random/'

r_params = [9,0.25,1.5,6.0]
r_value = r_params[0]
r_ratio = r_params[1]
r_beta1 = r_params[2]
r_beta2 = r_params[3]


dt_path = models_path + 'r_value' + str(r_value) + 'r_ratio' + string(r_ratio) + 'r_beta1' + string(r_beta1) + 'r_beta2' + string(r_beta2) + 'slow' + str(slow) + 'DT.npy'
dt = np.load(dt_path)
mu, sigma = create_pdf(dt)