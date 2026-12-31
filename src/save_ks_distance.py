from scipy.stats import gaussian_kde
from scipy.stats import norm
import numpy as np
import pandas as pd
from scipy.stats import kstest

method = 'linear'
path = '../normals/distance/best/DistanceModelsMonkeyMulticlass' +  method + '.csv'
df_inter = pd.read_csv(path)
matrix = []
dict_post = {True: 'Slow', False: 'Fast'}

for slow in [True, False]:
    for monkey in range(1,3):
        m_path = '../normals/distance/monkey/Distance_modelsRandom_Slow' + str(slow) + '_Monkey_' + str(monkey) + '_best_3classes.parquet.gzip'
        df_approx = pd.read_parquet(m_path)

        #Local
        df_min = df_approx.groupby(['RewardValue','RewardRatio'])[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].min().reset_index()
        df_min['KSdistance'] = df_min[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].sum(axis=1)
        best = df_min.loc[df_min['KSdistance'].idxmin()]
        KSdistance = best['KSdistance'].item()
        KSdistanceEasy = best['KSdistance_easy'].item()
        KSdistanceAmbiguous = best['KSdistance_ambiguous'].item()
        KSdistanceMisleading = best['KSdistance_misleading'].item()

        matrix.append([monkey, dict_post[slow], 'Local',  KSdistance, KSdistanceEasy, KSdistanceAmbiguous, KSdistanceMisleading])

        #Global
        df_min = df_approx[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].min().to_frame().T
        df_min['KSdistance'] = df_min[['KSdistance_easy','KSdistance_ambiguous','KSdistance_misleading']].sum(axis=1)
        KSdistanceEasy = float(df_min['KSdistance_easy'].iloc[0])
        KSdistanceAmbiguous = float(df_min['KSdistance_ambiguous'].iloc[0])
        KSdistanceMisleading = float(df_min['KSdistance_misleading'].iloc[0])
        KSdistance = float(df_min['KSdistance'].iloc[0])

        matrix.append([monkey, dict_post[slow], 'Global',  KSdistance, KSdistanceEasy, KSdistanceAmbiguous, KSdistanceMisleading])

        #Point
        best_idx = df_approx['KSdistance'].idxmin()
        KSdistance = float(best['KSdistance'])
        KSdistanceEasy = float(best['KSdistance_easy'])
        KSdistanceAmbiguous = float(best['KSdistance_ambiguous'])
        KSdistanceMisleading = float(best['KSdistance_misleading'])

        matrix.append([monkey, dict_post[slow], 'Point',  KSdistance, KSdistanceEasy, KSdistanceAmbiguous, KSdistanceMisleading])

dict_post = {150: 'Slow', 50: 'Fast'}

for row in df_inter.itertuples():
    matrix.append([row.Monkey, dict_post[row.PostInterval], 'Interpolation',  row.KSdistance, row.KSdistanceEasy, row.KSdistanceAmbiguous, row.KSdistanceMisleading])

df = pd.DataFrame(matrix, columns=['Monkey', 'PostInterval', 'MinClass', 'KSdistance', 'KSdistanceEasy', 'KSdistanceAmbiguous', 'KSdistanceMisleading'])
df.to_csv('../models/KSdistance.csv', sep=';', decimal=',', index=False)