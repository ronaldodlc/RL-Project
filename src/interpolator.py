import numpy as np
from scipy.io import loadmat
from scipy.interpolate import RegularGridInterpolator
from scipy import optimize
from scipy.stats import kstest
from scipy.stats import norm

class ModelInterpolator:

    def __init__(self, trial_class = 0,  slow = False,  method='linear'):
        self.method = method
        dict_class = {0: 'All', 1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
        path = '../normals/Normal_Data_Random_' + dict_class[trial_class] + '_Slow_' + str(slow) + '.mat'
        data = loadmat(path)
        matrix_mu = data['matrix_mu'].astype(np.float64)
        matrix_sigma = data['matrix_sigma'].astype(np.float64)
        self.r_value = data['r_value'].flatten().astype(np.float64)
        self.r_ratio = data['r_ratio'].flatten().astype(np.float64)
        self.r_beta1 = data['r_beta1'].flatten().astype(np.float64)
        self.r_beta2 = data['r_beta2'].flatten().astype(np.float64)

        self.inter_mu = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_mu, method=self.method)
        self.inter_sigma = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_sigma, method=self.method)

    def interpolate(self, r_value, r_ratio, r_beta1, r_beta2):
        point = np.array([[r_value, r_ratio, r_beta1, r_beta2]], dtype=np.float64)
        return float(self.inter_mu(point)[0]), float(self.inter_sigma(point)[0])

    def loss(self, params, x, cdf):
        r_value = params[0]
        r_ratio = params[1]
        r_beta1 = params[2]
        r_beta2 = params[3]
        mu, sigma = self.interpolate(r_value, r_ratio, r_beta1, r_beta2)
        pred_cdf = norm.cdf(x, loc=mu, scale=sigma)
        return np.max(abs(pred_cdf - cdf))

    def minimize(self, dt, max_seed = 5):
        x = np.linspace(min(dt), max(dt), 1000)
        cdf = np.searchsorted(np.sort(dt), x, side="right") / len(dt)
        bounds = [(min(self.r_value), max(self.r_value)), 
                  (min(self.r_ratio), max(self.r_ratio)), 
                  (min(self.r_beta1), max(self.r_beta1)), 
                  (min(self.r_beta2), max(self.r_beta2))]
        results = [] 
        for seed in range(max_seed):
            g_result = optimize.differential_evolution(self.loss, args=(x, cdf), bounds = bounds, seed=seed)
            l_result = optimize.minimize(self.loss, g_result.x, args=(x, cdf), method='L-BFGS-B', bounds=bounds)
            if g_result.fun > l_result.fun:
                results.append(l_result)
            else:
                results.append(g_result)
        best = min(results, key=lambda r: r.fun)
        r_value, r_ratio, r_beta1, r_beta2 = best.x
        return r_value, r_ratio, r_beta1, r_beta2

class MultiClassModelInterpolator:

    def __init__(self,  slow = False, method='linear'):
        self.method = method
        dict_class = {0: 'All', 1: 'Easy', 2: 'Ambiguous', 3: 'Misleading'}
        path_easy = '../normals/Normal_Data_Random_' + dict_class[1] + '_Slow_' + str(slow) + '.mat'
        data_easy = loadmat(path_easy)
        matrix_mu_easy = data_easy['matrix_mu'].astype(np.float64)
        matrix_sigma_easy = data_easy['matrix_sigma'].astype(np.float64)

        path_ambi = '../normals/Normal_Data_Random_' + dict_class[2] + '_Slow_' + str(slow) + '.mat'
        data_ambi = loadmat(path_ambi)
        matrix_mu_ambi = data_ambi['matrix_mu'].astype(np.float64)
        matrix_sigma_ambi = data_ambi['matrix_sigma'].astype(np.float64)

        path_misl = '../normals/Normal_Data_Random_' + dict_class[3] + '_Slow_' + str(slow) + '.mat'
        data_misl = loadmat(path_misl)
        matrix_mu_misl = data_misl['matrix_mu'].astype(np.float64)
        matrix_sigma_misl = data_misl['matrix_sigma'].astype(np.float64)

        self.r_value = data_easy['r_value'].flatten().astype(np.int16)
        self.r_ratio = data_easy['r_ratio'].flatten().astype(np.float64)
        self.r_beta1 = data_easy['r_beta1'].flatten().astype(np.float64)
        self.r_beta2 = data_easy['r_beta2'].flatten().astype(np.float64)

        self.inter_mu_easy = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_mu_easy, method=self.method)
        self.inter_sigma_easy = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_sigma_easy, method=self.method)

        self.inter_mu_ambi = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_mu_ambi, method=self.method)
        self.inter_sigma_ambi = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_sigma_ambi, method=self.method)

        self.inter_mu_misl = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_mu_misl, method=self.method)
        self.inter_sigma_misl = RegularGridInterpolator((self.r_value, self.r_ratio, self.r_beta1, self.r_beta2), matrix_sigma_misl, method=self.method)

    def interpolate(self, r_value, r_ratio, r_beta1, r_beta2):
        point = np.array([[r_value, r_ratio, r_beta1, r_beta2]], dtype=np.float64)
        return float(self.inter_mu_easy(point)[0]), float(self.inter_sigma_easy(point)[0]), \
               float(self.inter_mu_ambi(point)[0]), float(self.inter_sigma_ambi(point)[0]), \
               float(self.inter_mu_misl(point)[0]), float(self.inter_sigma_misl(point)[0]) 

    def loss(self, params, x, cdf):
        if not np.all(np.isfinite(params)):
            return np.inf
        r_value = params[0]
        r_ratio = params[1]
        r_beta1 = params[2]
        r_beta2 = params[3]
        mu_easy, sigma_easy, mu_ambi, sigma_ambi, mu_misl, sigma_misl = self.interpolate(r_value, r_ratio, r_beta1, r_beta2)
        pred_cdf_easy = norm.cdf(x[0], loc=mu_easy, scale=sigma_easy)
        pred_cdf_ambi = norm.cdf(x[1], loc=mu_ambi, scale=sigma_ambi)
        pred_cdf_misl = norm.cdf(x[2], loc=mu_misl, scale=sigma_misl)
        return np.max(abs(pred_cdf_easy - cdf[0])) + np.max(abs(pred_cdf_ambi - cdf[1])) + np.max(abs(pred_cdf_misl - cdf[2]))

    def minimize(self, dt, max_seed = 5):
        x_easy = np.linspace(min(dt[0]), max(dt[0]), 1000)
        cdf_easy = np.searchsorted(np.sort(dt[0]), x_easy, side="right") / len(dt[0])

        x_ambi = np.linspace(min(dt[1]), max(dt[1]), 1000)
        cdf_ambi = np.searchsorted(np.sort(dt[1]), x_ambi, side="right") / len(dt[1])

        x_misl = np.linspace(min(dt[2]), max(dt[2]), 1000)
        cdf_misl = np.searchsorted(np.sort(dt[2]), x_misl, side="right") / len(dt[2])

        x = [x_easy, x_ambi, x_misl]
        cdf = [cdf_easy, cdf_ambi, cdf_misl]
        bounds = [(min(self.r_value), max(self.r_value)), 
                  (min(self.r_ratio), max(self.r_ratio)), 
                  (min(self.r_beta1), max(self.r_beta1)), 
                  (min(self.r_beta2), max(self.r_beta2))]
        results = [] 
        for seed in range(max_seed):
            g_result = optimize.differential_evolution(self.loss, args=(x, cdf), bounds = bounds, seed=seed)
            l_result = optimize.minimize(self.loss, g_result.x, args=(x, cdf), method='L-BFGS-B', bounds=bounds)
            if g_result.fun > l_result.fun:
                results.append(l_result)
            else:
                results.append(g_result)
        best = min(results, key=lambda r: r.fun)
        r_value, r_ratio, r_beta1, r_beta2 = best.x
        return r_value, r_ratio, r_beta1, r_beta2
