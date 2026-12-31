import pyodbc
import numpy as np
import pandas as pd
import plots as plt

def draw_histrograms(df, monkey = 2, slow = True):
    if slow:
        type = 'Slow'
        time = 150
    else:
        type = 'Fast'
        time = 50
    histogram = {'all': np.zeros(3600), 
                'e': np.zeros(3600),
                'a': np.zeros(3600),
                'm': np.zeros(3600), 
                'err_e': np.zeros(3600),
                'err_a': np.zeros(3600),
                'err_m': np.zeros(3600)}

    print(df['sTrialClass'].value_counts())

    for row in df.itertuples():
        if row.nPostInterval == time:
            if row.sTrialClass == 'e'  or row.sTrialClass == 'a' or row.sTrialClass == 'm':
                histogram[row.sTrialClass][row.DT] += 1
                if row.nCorrectChoice != row.nChoiceMade:
                    histogram['err_' + row.sTrialClass][row.DT] += 1

    show = False
    hist_file = '../results/histograms/HistogramMonkey' + str(monkey) + type + '.png'
    x = [i for i in range(3600)]
    plt.draw_histogram([histogram['e'], histogram['a'], histogram['m']], x, 10, show, hist_file)
    plt.draw_histograms_error(histogram['e'], histogram['a'], histogram['m'], histogram['err_e'], histogram['err_a'], histogram['err_m'], x, show, hist_file)
    plt.draw_histograms_error_smooth(histogram['e'], histogram['a'], histogram['m'], histogram['err_e'], histogram['err_a'], histogram['err_m'], x, show, hist_file)

server = 'localhost'
database = 'TokensMonke'

conn = pyodbc.connect(
    'DRIVER={ODBC Driver 18 for SQL Server};'
    f'SERVER={server};'
    f'DATABASE={database};'
    'Trusted_Connection=yes;'
    'TrustServerCertificate=yes;'
)

print("Successfully connected to SQL Server.")

query = "SELECT idTrial, idSubject, sTrialClass, sTokenDirs, nCorrectChoice, nChoiceMade, DT, nDecisionToken, nPostInterval, nRewards " \
        "FROM dbo._Trials " \
        "WHERE DT is not NULL"

#df = pd.read_sql(query, conn)

#print(df)

#df.to_parquet("../db/dffull.parquet.gzip", compression="gzip")

conn.close()