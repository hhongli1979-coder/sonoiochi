import pytest
import numpy as np
import gym
from gym.spaces.box import Box
from mindspore import ops as P
from mindspore import Tensor
import mindspore as ms
import mindspore.nn as nn


def render(state, param, resolution=4):
    width = int(param['map_width'] * resolution)
    length = int(param['map_length'] * resolution)
    tagger_num = param['tagger_num']
    runner_num = param['runner_num']

    for env in range(param['environment_num']):
        print('environment id ', env)
        board = ['\033[1;31;47m  \033[0m',] * width * length
        for agent in range(tagger_num + runner_num):
            x = int(state[env, 0, agent * 2].item(0) * resolution)
            y = int(state[env, 0, agent * 2 + 1].item(0) * resolution)
            board[y * width + x] = '\033[1;31;41m  \033[0m' if agent < tagger_num else '\033[1;34;44m  \033[0m'

        for l in range(length):
            for w in range(width):
                print(board[l * length + w], end='')
            print('')


class BatchDiscret(gym.Space):
    def __init__(self, shape, n, dtype=np.int32):
        self.s = shape
        self.n = n
        gym.Space.__init__(self, self.s, dtype)

    def sample(self):
        return self.np_random.randint(low=0, high=self.n, size=self.shape).astype(self.dtype)

    def contains(self, x):
        return (x < self.n).all()

    def to_jsonable(self, sample_n):
        return np.array(sample_n).tolist()

    def from_jsonable(self, sample_n):
        return [np.asarray(sample) for sample in sample_n]


class EnvironmentRegistry():
    def __init__(self):
        self.env_dict = {}

    def register(self, name, env_class):
        if name in self.env_dict:
            raise TypeError("Environment {} is already registered.".format(name))
        self.env_dict[name] = env_class

    def create(self, name, **kwargs):
        if name not in self.env_dict:
            raise TypeError("Environment {} not registered.".format(name))
        return self.env_dict[name](**kwargs)

registry = EnvironmentRegistry()

def register(name, env_class):
    return registry.register(name, env_class)

def create(name, **kwargs):
    return registry.create(name, **kwargs)


class TagEnv(nn.Cell):
    def __init__(self, **kwargs):
        super(TagEnv, self).__init__()
        # default params
        self.params = {"seed": 42,
                       "environment_num": 2,
                       "tagger_num": 10,
                       "runner_num": 3,
                       "max_timestep": 100,
                       "map_length": 10,
                       "map_width": 10}

        # update default params
        for key in kwargs:
            if key not in self.params:
                raise 'key{} not supported.'.format(key)
            self.params[key] = kwargs[key]

        # create MindSpore built-in environment
        handle = P.EnvCreate('Tag', **self.params)()
        handle = handle.asnumpy().item(0)

        # create `reset_op` and `step_op` which used in Graph Mode and PyNATIVE Mode.
        environment_num = self.params['environment_num']
        agent_num = self.params['tagger_num'] + self.params['runner_num']

        action_shape, action_dtype = (environment_num, agent_num, 1), np.int32
        state_shape, state_dtype = (environment_num, agent_num, agent_num * 2), np.float32
        reward_shape = (environment_num,)
        self.reset_op = P.EnvReset(handle, state_shape, ms.float32)
        self.step_op = P.EnvStep(handle, state_shape, ms.float32, reward_shape, ms.float32)

        # `action_space` and `observation_space` compatible with gym.
        self.action_space = BatchDiscret(action_shape, 5, action_dtype)
        low = np.zeros(state_shape, state_dtype)
        high = np.array([self.params['map_length'], self.params['map_width']] * environment_num * \
                        agent_num * agent_num, state_dtype).reshape(state_shape)
        self.observation_space = Box(low, high, dtype=state_dtype)

register('Tag', TagEnv)

class MsEnvironment(nn.Cell):
    def __init__(self, name, **kwargs):
        super(MsEnvironment, self).__init__()
        self.env = create(name, **kwargs)

    def reset(self):
        return self.env.reset_op()

    def step(self, action):
        return self.env.step_op(action)

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def params(self):
        return self.env.params

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test():
    env = MsEnvironment(name='Tag')
    env.reset()
    random_action = Tensor(env.action_space.sample())
    s, r, d = env.step(random_action)
    print(s.asnumpy(), r.asnumpy(), d.asnumpy())

    # The `render()` function could to replace by MindSpore operator to compile into a graph
    render(s.asnumpy(), env.params)
