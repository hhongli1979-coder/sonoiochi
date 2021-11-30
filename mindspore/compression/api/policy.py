from enum import Enum

class PolicyType(Enum):
    kUnknown = 0
    kQuantization = 1
    kSparse = 2
    kClustering = 3
    kCustom = 4

class Policy:
    def __init__(self):
        self._type = PolicyType.kUnknown
        self._id = -1

    def prepare(self, config):
        self._config = config

    def model_transform(self, model):
        raise NotImplementedError('Policy should implement on_net_prepare().')

    def on_train_begin(self, model):
        raise NotImplementedError('Policy should implement on_train_begin().')

    def on_epoch_begin(self, model, epoch):
        raise NotImplementedError('Policy should implement on_epoch_begin().')

    def on_step_begin(self, model, epoch, iter):
        raise NotImplementedError('Policy should implement on_iter_begin().')

    def on_step_end(self, model, epoch, iter):
        raise NotImplementedError('Policy should implement on_iter_end().')

    def on_epoch_end(self, model, epoch):
        raise NotImplementedError('Policy should implement on_epoch_end().')

    def on_train_end(self, model):
        raise NotImplementedError('Policy should implement on_train_end().')
