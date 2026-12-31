import gymnasium as gym
from tokentask import TokenTaskEnv
import matplotlib.pyplot as plt
import models
import numpy as np

env = TokenTaskEnv()
env.reset(seed=42)
print(env.state_index, env.state, env.states_list)
print(env.hit, env.tag)