import plots as plt
import numpy as np
import pandas as pd
import os

def string(par):
    if float(par).is_integer():
        return str(int(par))
    return str(par)

df_ = pd.read_parquet('../models/models_random.parquet.gzip')
for slow in [True, False]:
    df = df_[df_['slow'] == slow]
    models_path = '../models/random/'
    df_env = pd.read_parquet('../models/EnviromentInfo.parquet.gzip')
    df_class = df_env['Class'].values.copy()
    idx_easy = np.array([i for i, val in enumerate(df_class) if val == 'easy'])
    idx_ambi = np.array([i for i, val in enumerate(df_class) if val == 'ambiguous'])
    idx_misl = np.array([i for i, val in enumerate(df_class) if val == 'misleading'])

    show = False
    path = '../models/distribution/'
    if slow:
        path += 'slow/'
    else:
        path += 'fast/'
    for row in df.itertuples():
        print('Reward Value:', row.r_value, 'Reward Ratio:' , row.r_ratio, 'Reward Beta 1:', row.r_beta1, 'Reward Beta 2:', row.r_beta2)  
        v_path = path + 'RewardFunctionValue' +  str(row.r_value) + '/'       
        dt_path = models_path + 'r_value' + str(row.r_value) + 'r_ratio' + string(row.r_ratio) + 'r_beta1' + string(row.r_beta1) + 'r_beta2' + string(row.r_beta2) + 'slow' + str(slow) + 'DT.npy'
        dt = np.load(dt_path)
        dis_path = v_path +  'r_value' + str(row.r_value) + 'r_ratio' + string(row.r_ratio) + 'r_beta1' + string(row.r_beta1) + 'r_beta2' + string(row.r_beta2) + 'slow' + str(slow) + '.webp'
        dt_easy = np.array([dt[i] for i in idx_easy])
        dt_ambi = np.array([dt[i] for i in idx_ambi])
        dt_misl = np.array([dt[i] for i in idx_misl])
        if not os.path.exists(v_path):
                os.makedirs(v_path)
        plt.draw_pdf_cdf_from_dt([dt, dt_easy, dt_ambi, dt_misl], show, dis_path)