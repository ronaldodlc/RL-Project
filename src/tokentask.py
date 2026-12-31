import gymnasium as gym
import math
from gymnasium import spaces
import numpy as np

class TokenTaskEnv(gym.Env):
    def __init__(self, slow = True, steps = 4, r_value = 9, r_ratio = 1.5, r_beta1 = 2, r_beta2 = 2):
        super().__init__()
        self.render_mode = None
        self.tag = None
        self.slow = slow
        self.action_space = spaces.Discrete(4)
        self.steps = steps
        self.r_value = r_value
        self.r_ratio = r_ratio
        self.r_beta1 = r_beta1
        self.r_beta2 = r_beta2
        self.observation_space = spaces.MultiDiscrete([16,16,16,self.steps])
        self.initial_state = np.array([0,0,15,0], dtype=np.int64)
        self.states_list = []
        self.state_index = 0
        self.noise = []
        self.correct = None
        self.state = self.initial_state.copy()

    def reset(self, *, seed = None, options = None, random = True):
        super().reset(seed=seed, options=options)
        self.state = self.initial_state.copy()
        self.states_list = []
        self.state_index = 0
        self.correct = None
        self.tag = None
        if random:
            self._generate_states()

        return self.state.copy(), {}

    def step(self, action):

        terminated = False
        truncated = False

        info = {}
        reward = self._calculate_reward(action, info)

        if action != 2:
            terminated = True
        else:
            if self.state[2] == 0:
               terminated = True
            else:
                if self.state[3] == self.steps - 1:
                    self.state = self.states_list[self.state_index]
                    self.state_index += 1
                else:
                    self.state[3] += 1
        info['tag'] = self.tag
        obsevation = self.state.copy()
        return obsevation, reward, terminated, truncated, info

    def _generate_states(self):
        state = self.state.copy()
        while(state[2] > 0):
            random = self.np_random.integers(0,2)
            if random:
                state[1] += 1
            else:
                state[0] += 1
            state[2] -= 1
            self.states_list.append(state.copy())

        if state[1] > state[0]:
            self.correct = 1
        else:
            self.correct = 0

        for i in range(8):
            self._set_tag(self.states_list[i])

    def _calculate_reward(self, action, info):
            if action == 2:
                info['success'] = None
                return - self.r_beta1  * 0.2 / self.steps
            else:
                if self.slow:
                    if action == self.correct:
                        info['success'] = True
                        return -0.75 * self.r_beta2 * ( 0.2 * self.state[2] - self.state[3] * ( 0.2 / self.steps))  + self.r_value
                    else: 
                        info['success'] = False
                        return -0.75 * self.r_beta2 * ( 0.2 * self.state[2] - self.state[3] * ( 0.2 / self.steps))  - self.r_ratio * self.r_value
                else:
                    if action == self.correct:
                        info['success'] = True
                        return -0.25 * self.r_beta2 * ( 0.2 * self.state[2] - self.state[3] * ( 0.2 / self.steps))  + self.r_value
                    else: 
                        info['success'] = False
                        return -0.25 * self.r_beta2 * ( 0.2 * self.state[2] - self.state[3] * ( 0.2 / self.steps))  - self.r_ratio * self.r_value
    
    def _get_index(self, state):
        sum16 = [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120]
        return sum16[15 - state[2]] + state[0] + state[3] * 136
    
    def _get_success_probability(self, state):
        return  [np.sum(np.array([1/(math.factorial(x)*math.factorial(state[2] - x)) for x in range(min(state[2],7-state[1])+1)])) * math.factorial(state[2]) / math.pow(2, state[2]), \
                np.sum(np.array([1/(math.factorial(x)*math.factorial(state[2] - x)) for x in range(min(state[2],7-state[0])+1)])) * math.factorial(state[2]) / math.pow(2, state[2])]
    
    def _set_tag(self, state):
        sp = self._get_success_probability(state)[self.correct]
        t = 15 - state[2]
        if t == 2:
            if sp > 0.6:
                self.tag = 'easy'
            elif sp == 0.5:
                self.tag = 'ambiguous'
        elif t == 3:
            if sp > 0.4 and sp < 0.65:
                self.tag = 'ambiguous'
            elif sp < 0.4:
                self.tag = 'misleading'
        if self.tag != 'misleading':
            if t == 5:
                if sp > 0.75:
                    self.tag = 'easy'
                elif sp > 0.55 and sp < 0.66:
                    self.tag = 'ambiguous'
            elif t == 7:
                if sp > 0.55 and sp < 0.66:
                    self.tag = 'ambiguous'

    def _set_steps(self, steps):
        self.steps = steps

    def _set_sd(self, sd):
        self.sd = sd

    def _set_slow(self, slow):
        self.slow = slow

    def _set_states_list(self, states_list):
        self.states_list = states_list.copy()
        state = states_list[-1]

        if state[1] > state[0]:
            self.correct = 1
        else:
            self.correct = 0

        for i in range(8):
            self._set_tag(self.states_list[i])

