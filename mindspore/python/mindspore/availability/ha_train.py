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
"""HA Train classes and functions."""

import os
import json
import time
from functools import wraps
from typing import Callable
from mindspore import log as logger
import mindspore.availability.tft.mindio_adapter as mindio_adapter
from mindspore.availability.core.utils import TrainPhase, _CtxParam, SingletonBase


class HATrainController(metaclass=SingletonBase):
    """Used for Mindspore High availability manager"""

    def __init__(self):
        """Used for HA Train init"""
        self.handlers = _CtxParam()
        self.batch_num = 1

    def init(self, **kwargs):
        """Used for HA Train init"""
        self.handlers.tft = mindio_adapter.MindIOAdapter(**kwargs)
        self.batch_num = kwargs.get("batch_num")

    def run_check(self):
        """Check if TFT is supported"""
        return True

    def excption_handler(self, func: Callable):
        """Handle ha exceptions."""
        @wraps(func)
        def wrapper(*args, **kwargs):
            key = "reboot"
            restart = False
            while True:
                try:
                    func(*args, **kwargs)
                    self.handle_exit(**kwargs)
                except RuntimeError as e:  # pylint: disable=W0703
                    error_info = str(e)
                    if "UCEError" in error_info:
                        logger.warning(f"-----UCEError-------")
                        self.handlers.tft.report_tft_status("UCEError")
                    elif "ForceStopError" in error_info:
                        logger.warning(f"--------ForceStopError---------")
                        # _rebuild_comm()
                        self.handlers.tft.report_tft_status("ForceStopError")
                    elif "ARF FINISH" in error_info:
                        logger.warning(f"--------ARF FINISH-------")
                        with open(restart_file, "w") as f:
                            f.write('{"reboot":1}')
                        self.handlers.tft.report_tft_status("ArfFinish")
                    else:
                        logger.warning(f"--------UNKNOWN--{error_info}---")
                        self.handlers.tft.report_tft_status("UNKNOWN")
                        raise e
                    # TODO()调试进程断点续训用，调试UCE时删除
                    while not restart:
                        logger.warning(f"continue check... sleep 1s")
                        time.sleep(1)
                        if os.path.exists(restart_file):
                            with open(restart_file, "r") as f:
                                try:
                                    config_info = json.load(f)
                                except json.JSONDecodeError as e:
                                    logger.warning(f"Parse json file failed: {e}, please check json file: {restart_file}")
                                    restart = False
                                if key in config_info and config_info[key] == 1:
                                    restart = True

                    # TODO()重建子通信域 所有进程全部走到该位置
                    repair_step = self.handlers.tft.tft_get_repair_step()
                    logger.info("uce wrapper caught repair finish REPAIR STEP: {} batch_num: {}".format(repair_step,
                                                                                                        self.batch_num))
                    initial_epoch = int(repair_step / self.batch_num)
                    initial_step = repair_step % self.batch_num
                    kwargs["initial_epoch"] = initial_epoch
                    train_dataset = kwargs.get("train_dataset")
                    train_dataset.set_init_step(initial_step)
                    cb_initial_step = initial_step
                    kwargs["initial_step"] = cb_initial_step
                    logger.info("uce wrapper repair complete init epoch: {}, init step: {} ".format(initial_epoch,
                                                                                                    cb_initial_step))
                    continue

                except BaseException as e:
                    logger.info("uce wrapper caught BaseException error")
                    self.handlers.tft.report_tft_status("UNKNOWN")
                    raise e
        return wrapper

    def update_status(self, run_phase: TrainPhase, **kwargs):
        """Handle update status."""
        if run_phase == TrainPhase.OPT_UPDATE_START:
            self.handlers.tft.set_start_updating_opt_state(**kwargs)

        if run_phase == TrainPhase.OPT_UPDATE_END:
            self.handlers.tft.train_step_end(**kwargs)

        if run_phase == TrainPhase.TRAIN_START:
            self.handlers.tft.register_processor(**kwargs)

    def handle_exit(self, **kwargs):
        """Handle exit."""
        self.handlers.tft.train_end(**kwargs)


# TODO() 当前仅方便调试 test case
ms_handler: HATrainController = HATrainController()
reboot_file = r"/home/liubuyu/workspace/mindspore/tests/st/rebuilt_hccl/flag.json"
restart_file = r"/home/liubuyu/workspace/mindspore/tests/st/rebuilt_hccl/restart_json.json"


# TODO()当前仅方便调试，移动到mindspeed
@ms_handler.excption_handler
def handle_core(*args, **kwargs):
    if os.path.exists(reboot_file):
        need_arf = False
        with open(reboot_file, "r") as f:
            try:
                config_info = json.load(f)
            except json.JSONDecodeError as e:
                logger.warning(f"Parse json file failed: {e}, please check json file: {reboot_file}")
            if "reboot" in config_info and config_info["reboot"] == 1:
                logger.warning(f"process reboot confirm")
                need_arf = True
        if need_arf:
            with open(reboot_file, "w") as ff:
                ff.write('{"reboot": 0}')
            raise RuntimeError("ARF FINISH")
    # train_net, loss_func, optimizer, grad_reducer = args[0], args[1], args[2], args[3]
    train_core = kwargs.get("train_core")
    if train_core is None:
        raise ValueError("train func is None, raise error")
    train_core(*args, **kwargs)
