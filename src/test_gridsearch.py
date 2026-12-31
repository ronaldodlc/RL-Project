from tokentask import TokenTaskEnv
import models
from finetune import GridSearch

env = TokenTaskEnv(slow=True)
agent_class = models.QLearningAgent
param_grid ={'learning_rates': [0.1],
             'gamma_rates': [min(round(0.8 + x * 0.025, 3), 0.99) for x in range(9)],
             'temperature_values': [1]}
gridsearch = GridSearch(agent_class=agent_class, env=env, param_grid=param_grid, n_episodes=100000, seed=42)
gridsearch.fit()
print(gridsearch.results)
print(gridsearch.best_score, gridsearch.best_params)