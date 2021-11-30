from model import Model
from _callback import Callback

class OptimizeCallBack(Callback):
    def __init__(self):
        self._train_begin_callbacks = []
        self._train_end_callbacks = []
        self._epoch_begin_callbacks = []
        self._epoch_end_callbacks = []
        self._step_begin_callbacks = []
        self._step_end_callbacks = []

    def add_train_begin_callback(self, callback):
        self._train_begin_callbacks.append(callback)

    def add_train_end_callback(self, callback):
        self._train_end_callbacks.append(callback)

    def add_epoch_begin_callback(self, callback):
        self._epoch_begin_callbacks.append(callback)

    def add_epoch_end_callback(self, callback):
        self._epoch_end_callbacks.append(callback)

    def add_step_begin_callback(self, callback):
        self._step_begin_callbacks.append(callback)

    def add_step_end_callback(self, callback):
        self._step_end_callbacks.append(callback)

    def begin(self, run_context):
        model = run_context.get_model()
        for train_begin_callback in self._train_begin_callbacks:
            train_begin_callback(model)

    def epoch_begin(self, run_context):
        model = run_context.get_model()
        epoch_num = run_context.get_epoch_num()
        for epoch_begin_callback in self._epoch_begin_callbacks:
            epoch_begin_callback(model, epoch_num)

    def epoch_end(self, run_context):
        model = run_context.get_model()
        epoch_num = run_context.get_epoch_num()
        for epoch_end_callback in self._epoch_end_callbacks:
            epoch_end_callback(model, epoch_num)

    def step_begin(self, run_context):
        model = run_context.get_model()
        epoch_num = run_context.get_epoch_num()
        step_num = run_context.get_step_num()
        for step_begin_callback in self._step_begin_callbacks:
            step_begin_callback(model, epoch_num, step_num)

    def step_end(self, run_context):
        model = run_context.get_model()
        epoch_num = run_context.get_epoch_num()
        step_num = run_context.get_step_num()
        for step_end_callback in self._step_end_callbacks:
            step_end_callback(model, epoch_num, step_num)

    def end(self, run_context):
        model = run_context.get_model()
        for train_end_callback in self._train_end_callbacks:
            train_end_callback(model)

class ModelOpt(Model):
    def __init__(self, network, loss_fn=None, optimizer=None, metrics=None, eval_network=None,
                 eval_indexes=None, amp_level="O0", boost_level="O0", **kwargs):
        super(ModelOpt, self).__init__(network, loss_fn, optimizer, metrics, eval_network, eval_indexes, amp_level, boost_level, **kwargs)
        self.callback = OptimizeCallBack()

    def add_train_begin_callback(self, callback):
        self.callback.add_train_begin_callback(callback)

    def add_train_end_callback(self, callback):
        self.callback.add_train_end_callback(callback)

    def add_epoch_begin_callback(self, callback):
        self.callback.add_epoch_begin_callback(callback)

    def add_epoch_end_callback(self, callback):
        self.callback.add_epoch_end_callback(callback)

    def add_step_begin_callback(self, callback):
        self.callback.add_step_begin_callback(callback)

    def add_step_end_callback(self, callback):
        self.callback.add_step_end_callback(callback)
