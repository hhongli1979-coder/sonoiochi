from model_opt import ModelOpt

class ModelCompression():
    def __init__(self):
        self._policies = []
        self._model = None

    # conflict between policy
    def add_policy(self, policy, config):
        policy.prepare(config)
        self._policies.append(policy)

    def optimize(self, network, loss_fn=None, optimizer=None, metrics=None, eval_network=None,
                 eval_indexes=None, amp_level="O0", boost_level="O0", **kwargs):
        self._model = ModelOpt(network, loss_fn, optimizer, metrics, eval_network, eval_indexes, amp_level, boost_level, **kwargs)
        for policy in self._policies:
            # do transform on model
            policy.model_transform(self._model)
            # add callbacks
            self._model.add_train_begin_callback(policy.on_train_begin)
            self._model.add_train_end_callback(policy.on_train_end)
            self._model.add_epoch_begin_callback(policy.on_epoch_begin)
            self._model.add_epoch_end_callback(policy.on_epoch_end)
            self._model.add_step_begin_callback(policy.on_iter_begin)
            self._model.add_step_end_callback(policy.on_iter_end)
        return self._model
