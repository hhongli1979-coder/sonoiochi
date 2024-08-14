# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""gracefully exits the training process"""
from __future__ import absolute_import
import os
import json
import threading
from mindspore import context
from mindspore import log as logger
from mindspore.common.tensor import Tensor
from mindspore.common import dtype as mstype
from mindspore.train._utils import _make_directory
from mindspore.train.callback._callback import Callback
from mindspore.train.serialization import save_checkpoint


class GracefulExitCallback(Callback):
    """
    Graceful Exit train process callback function. When the training cluster detects suboptimal devices or predicts an
    impending device failure, save a checkpoint and then exits the model training process gracefully.

    Note:
        The graceful exit callback function needs to read a JSON configuration file from a specified directory,
        file name is `reset.json`, the keyword in the file is `GracefulExit`, its value is `1`.
        directory is '/user/restore/reset/config/reset.json'
        On the other hand, enabling the callback func need the environment variable `MS_ENABLE_GRACEFUL_EXIT=1`.

    Args:
        path (str): the path to save graceful exit checkpoint file. if None, using the default path: './'

    Raises:
        TypeError: `path` is not str.
        TypeError: `path` has no write permission.
        ValueError: `path` is an empty str.
        ValueError: `path` length is too long.
        NotADirectoryError: `path` is not a directory path.

    Examples:
        >>> from mindspore import nn
        >>> from mindspore.train import Model, GracefulExitCallback
        >>>
        >>> net = LeNet5()
        >>> loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        >>> optim = nn.Momentum(net.trainable_params(), 0.01, 0.9)
        >>> model = Model(net, loss_fn=loss, optimizer=optim)
        >>> # Create the dataset taking MNIST as an example. Refer to
        >>> # https://gitee.com/mindspore/docs/blob/master/docs/mindspore/code/mnist.py
        >>> dataset = create_dataset()
        >>> graceful_exit = GracefulExitCallback(path='./')
        >>> model.train(10, dataset, callbacks=[graceful_exit])
    """

    def __init__(self, path=None):
        super(GracefulExitCallback, self).__init__()
        self.elegant_flag = False
        self.lock = threading.Lock()
        self.save_path = path
        self.key = "GracefulExit"
        self.enable_env = os.environ.get("MS_ENABLE_GRACEFUL_EXIT") == "1"
        self.is_ascend = context.get_context("device_target") == "Ascend"
        self.remote_config_file = "/user/restore/reset/config/reset.json"

    def on_train_step_begin(self, run_context):
        """
        step begin: graceful exit at the step begin
        :param run_context: callback context
        :return: None
        """
        self._do_step_begin(run_context)

    def on_train_step_end(self, run_context):
        """
        step end: check graceful exit configuration
        :param run_context: callback context
        :return: None
        """
        self._do_step_end(run_context)

    def on_train_epoch_begin(self, run_context):
        """
        epoch begin: graceful exit at the step begin
        :param run_context: callback context
        :return: None
        """
        self._do_step_begin(run_context)

    def on_train_epoch_end(self, run_context):
        """
        epoch end: check graceful exit configuration
        :param run_context: callback context
        :return: None
        """
        self._do_step_end(run_context)

    def _do_step_begin(self, run_context):
        """
        Check if needed graceful exit at the step begin, and save the checkpoint.
        :param run_context: callback context
        :return: None
        """
        with self.lock:
            if (not self.elegant_flag) or (not self.is_ascend):
                return
            logger.info("Gracefully exiting training process on step begin.")
            call_params = run_context.original_args()
            net = call_params.train_network
            for _, param in net.parameters_and_names():
                if param.name == "graceful_exit" and param.asnumpy() == True:  # pylint: disable=C0121
                    call_params.elegant_exit = True
                    save_checkpoint(call_params.train_network, self._get_save_path())

    def _do_step_end(self, run_context):
        """
        Check for graceful exit configuration at the step end.
        :param run_context: callback context
        :return: None
        """
        with self.lock:
            # self.is_ascend: only support ascend backend
            # self.elegant_flag: once detected the graceful exit signal, no need to check again
            # self.enable_env: enable graceful exit environment
            if self.elegant_flag or (not self.enable_env) or (not self.is_ascend):
                return
            # check remote config file
            if not self._check_config_info():
                return
            logger.info("Update AllReduce input tensor after detected the graceful exit signal.")
            self.elegant_flag = True
            call_params = run_context.original_args()
            net = call_params.train_network
            for _, param in net.parameters_and_names():
                if param.name == "graceful_init":
                    param.set_data(Tensor([1], mstype.int32))
                    break

    def _check_config_info(self):
        """
        check config info
        :return: True or False
        """
        if os.path.exists(self.remote_config_file):
            with open(self.remote_config_file, "r") as f:
                config_info = json.load(f)
                if self.key in config_info and config_info[self.key] == 1:
                    return True
        return False

    def _get_save_path(self):
        """
        path to save graceful_exit checkpoint file
        :return: path
        """
        if self.save_path is None:
            return os.path.join(os.getcwd(), "graceful_exit.ckpt")
        self.save_path = _make_directory(self.save_path)
        return os.path.join(self.save_path, "graceful_exit.ckpt")
