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
            while True:
                try:
                    func(*args, **kwargs)
                    self.handle_exit(**kwargs)
                except RuntimeError as e:  # pylint: disable=W0703
                    error_info = str(e)
                    if "UCEError" in error_info:
                        logger.warning(f"-----UCEError-------")
                        self.handlers.tft.tft_report_error(self.handlers.tft.ReportState.RS_UCE_HIGHLEVEL.value)
                    elif "ForceStopError" in error_info:
                        logger.warning(f"--------ForceStopError---------")
                        self.handlers.tft.tft_report_error(self.handlers.tft.tft.ReportState.RS_NORMAL.value)
                    elif "ARF FINISH" in error_info:
                        logger.warning(f"--------ARF FINISH-------")
                        self.handlers.tft.tft_report_error(self.handlers.tft.ReportState.RS_PREREPAIR_FINISH.value)
                    else:
                        logger.warning(f"--------UNKNOWN--{error_info}---")
                        self.handlers.tft.tft_report_error(self.handlers.tft.ReportState.RS_UNKNOWN.value)
                        raise e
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
                    self.handlers.tft.tft_report_error(self.handlers.tft.ReportState.RS_UNKNOWN.value)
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


ms_handler: HATrainController = HATrainController()


@ms_handler.excption_handler      # TODO() move to mindspeed
def ms_train(*args, train_core):
    if os.getenv("reboot_node") == "1":  # todo(liu bu yu) 节点重启后，需要抛异常走集合通信销毁重建
        raise RuntimeError("ARF FINISH")
    # train_net, loss_func, optimizer, data_iterator, grad_reducer = args[0], args[1], args[2], args[3], args[4]
    train_core(*args)
