import numpy as np
import pandas as pd
import plots as plt
import math
from pprint import pprint

def trans_sTokenDirs(sTokenDirs):
    state = [0, 0, 15, 0]
    states_list = [state.copy()]
    for token in sTokenDirs:
        if token == '1':
            state[0] += 1
        else:
            state[1] += 1
        state[2] -= 1
        states_list.append(state.copy())
    return states_list[1:]

def process_dates():
    df = pd.read_parquet("../db/dfdate.parquet.gzip")
    keys1 = ['x', 'A', 'C', 'c', 'b', 'E', 'B', 'm', 'a', 'e']
    keys2 = ['x', 'E', 'm', 'a', 'e']
    monkey1 = {}
    monkey2 = {}
    date = pd.Timestamp(0)
    min_date = pd.Timestamp.max
    for k in keys1:
        monkey1[k]  = {'first': min_date, 'last': date}
    for k in keys2:
        monkey2[k]  = {'first': min_date, 'last': date}

    for row in df.itertuples():
        if  pd.notna(row.sTrialClass): 
            if row.idSubject == 1:
                if row.dDate < monkey1[row.sTrialClass]['first']:
                    monkey1[row.sTrialClass]['first'] = row.dDate
                if row.dDate > monkey1[row.sTrialClass]['last']:
                    monkey1[row.sTrialClass]['last'] = row.dDate
            elif row.idSubject == 2:
                if row.dDate < monkey2[row.sTrialClass]['first']:
                    monkey2[row.sTrialClass]['first'] = row.dDate
                if row.dDate > monkey2[row.sTrialClass]['last']:
                    monkey2[row.sTrialClass]['last'] = row.dDate
    print('Monkey 1:')
    pprint(monkey1)
    print('Monkey 2:')
    pprint(monkey2)

def get_success_probability(state):
    return  [np.sum(np.array([1/(math.factorial(x)*math.factorial(state[2] - x)) for x in range(min(state[2],7-state[1])+1)])) * math.factorial(state[2]) / math.pow(2, state[2]), \
            np.sum(np.array([1/(math.factorial(x)*math.factorial(state[2] - x)) for x in range(min(state[2],7-state[0])+1)])) * math.factorial(state[2]) / math.pow(2, state[2])]

def set_class(sTokenDirs):
    states_list = trans_sTokenDirs(sTokenDirs)
    state = states_list[-1].copy()
    if state[1] > state[0]:
        hit = 1
    else:
        hit = 0
    tag = ''
    for i in [1,2,4,6]:
        state = states_list[i]
        sp = get_success_probability(state)[hit]
        t = 15 - state[2]
        if t == 2:
            if sp > 0.6:
                tag = 'easy'
            elif sp == 0.5:
                tag = 'ambiguous'
        elif t == 3:
            if sp > 0.4 and sp < 0.65:
                tag = 'ambiguous'
            elif sp < 0.4:
                tag = 'misleading'
        if tag != 'misleading':
            if t == 5:
                if sp > 0.75:
                    tag = 'easy'
                elif sp > 0.55 and sp < 0.66:
                    tag = 'ambiguous'
            elif t == 7:
                if sp > 0.55 and sp < 0.66:
                    tag = 'ambiguous'
    return tag

def get_data(states_list, TD, choice, steps = 4):
    sum16 = [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120]
    states = []
    ids = []
    actions = []
    t = 0
    step = 200/steps
    for s in states_list:
        for i in range(steps):
            state = s.copy()
            state[3] = i
            states.append(state)
            ids.append(sum16[15 - state[2]] + state[0] + 1 + state[3] * 136)
            if t > TD:
                actions.append(choice)
                return states, ids, actions
            else:
                actions.append(3)
            t += step

    return states, ids, actions

def generate_matlab_dataQlearning(df):
    columns = ['monkey', 'choice', 'correct', 'state', 'state_nc', 'state_st', 'slow']
    trials = []
    limit = float('inf')
    count_slmk1 = 0
    count_slmk2 = 0
    count_famk1 = 0
    count_famk2 = 0
    for row in df.itertuples():
        if row.nPostInterval == 50 and row.idSubject == 1 and count_famk1 > limit:
            None
        elif row.nPostInterval == 150 and row.idSubject == 1 and count_slmk1 > limit:
            None
        elif row.nPostInterval == 50 and row.idSubject == 2 and count_famk2 > limit:
            None
        elif row.nPostInterval == 150 and row.idSubject == 2 and count_slmk2 > limit:
            None
        else:
            if row.nPostInterval == 50 and row.idSubject == 1:
                count_famk1 += 1
            elif row.nPostInterval == 150 and row.idSubject == 1:
                count_slmk1 += 1
            elif row.nPostInterval == 50 and row.idSubject == 2:
                count_famk2 += 1
            elif row.nPostInterval == 150 and row.idSubject == 2:
                count_slmk2 += 1
            states_list = trans_sTokenDirs(row.sTokenDirs)
            states, ids, actions = get_data(states_list, row.DT, row.nChoiceMade, steps=1)
            slow = int(150 == row.nPostInterval) 
            for state, id, action in zip(states, ids, actions):
                    trials.append({'monkey': row.idSubject,
                                'choice': action,
                                'correct': row.nCorrectChoice,
                                'state': id,
                                'state_nc': state[2],
                                'state_st': state[3],
                                'slow': slow})
    
    df_ml = pd.DataFrame.from_records(trials, columns=columns)
    print(df_ml)
    df_ml.to_csv('../db/matlab_data.csv', index=False)

def generate_matlab_data(df):
    matrix = []
    for row in df.itertuples():
        matrix.append([int(row.idSubject), int(row.DT), int(row.nPostInterval == 150), row.Class])
    df_ml = pd.DataFrame.from_records(matrix, columns=['Monkey','DT', 'Slow', 'Class'])
    print(df_ml)
    print(df_ml['Slow'].value_counts())    
    print(df_ml['Class'].value_counts())
    print(df_ml['Monkey'].value_counts())  
    df_ml.to_csv('../db/matlab_data.csv', index=False)


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 10)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

df = pd.read_parquet("../db/dftest.parquet.gzip")
#print(df['sTrialClass'].value_counts())
#dff = df[(df['sTrialClass'].isin(['e', 'a', 'm'])) & (df['nPostInterval'].isin([50, 150]))]
#process_dates()
#print(df[df['idSubject'] == 2]['sTrialClass'].value_counts())
#print(df.loc[0,'nPostInterval'])
#dff['StatesList'] = df['sTokenDirs'].apply(trans_sTokenDirs)
#df['Hit'] = df['nCorrectChoice'] == df['nChoiceMade']
#dff['Class'] = dff['sTokenDirs'].apply(set_class)
print(df)
#print(df['sTrialClass'].value_counts())
#print(df['idSubject'].value_counts())
#generate_matlab_data(dff)
#print(df)

#df.to_parquet("../db/dftest.parquet.gzip", compression="gzip")