from models import QLearningAgent
from tokentask import TokenTaskEnv
import plots as plt
import pandas as pd
import numpy as np
import random
from scipy.stats import gaussian_kde
from scipy.stats import norm
from scipy.stats import kstest

rv, rr, rb1, rb2 = [6.5, 1.2, 3, 5]

env = TokenTaskEnv(slow=True, steps=4, r_value=rv, r_ratio=rr, r_beta1=rb1, r_beta2=rb2)
agent = QLearningAgent(learning_rate=0.1, gamma=0.9, seed=42, env=env)

df = pd.read_parquet("../db/dftest.parquet.gzip")
states_list_column = df['StatesList'].values
agent.learn()
trial_class = 3
mu, sigma = [1378.7339595175742, 584.6968339382146]
dict_class = { 0: 'all', 1: 'easy', 2: 'ambiguous', 3: 'misleading'}
dt = []
for ep in range(50000):
    state, _ = env.reset(seed=agent.seed + agent.offset + ep)
    terminated = False
    while(not terminated):
        state_index = agent.env._get_index(state)
        action = agent.select_action(state_index)
        state, reward, terminated, _, info = agent.env.step(action)
    time = round(200 * (15 - state[2]) + 200/agent.env.steps * state[3] + random.gauss(0, 100))
    time = max(time,0)
    if trial_class > 0:
        if info['tag'] == dict_class[trial_class]:
            dt.append(time)
    else:
        dt.append(time)

dt = np.array(dt)
x = np.linspace(min(dt), max(dt), 1000)
pdf = gaussian_kde(dt)(x)
cdf = np.searchsorted(np.sort(dt), x, side="right") / len(dt)

pred_pdf = norm.pdf(x, loc=mu, scale=sigma)
pred_cdf = norm.cdf(x, loc=mu, scale=sigma)

result = kstest(dt, lambda x: norm.cdf(x, loc=mu, scale=sigma))

print("Sigma:", sigma)
print("Mu:", mu)
print("Mean DT:", np.mean(dt))
print("Std DT:", np.std(dt))
print("KS Distance:",result.statistic)
print("KS P-value:", result.pvalue)
print("Max Cdf Dif:", np.max(abs(cdf - pred_cdf)))

plt.draw_pdf_cdf(pdf, pred_pdf, cdf, pred_cdf, x)