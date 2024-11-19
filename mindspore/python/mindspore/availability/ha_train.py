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

from functools import wraps
from typing import Callable
from mindspore import log as logger
import mindspore.availability.tft.mindio_adapter as mindio_adapter
from mindspore.availability.core.utils import TrainPhase, _CtxParam, SingletonBase

class HATrainController(metaclass=SingletonBase):
    """
        Used for Mindspore High availability manager
    """
    def __init__(self):
        """
            Used for HA Train init
        """
        self.handlers = _CtxParam()

    def init(self, **kwargs):
        """
            Used for HA Train init
        """
        self.handlers.tft = mindio_adapter.MindIOAdapter(**kwargs)

    def run_check(self):
        """
            Check if TFT is supported
        """
        return True

    def excption_handler(self, func: Callable):
        """
            Handle ha exceptions.
        """
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                func(*args, **kwargs)
            except SystemExit as e:    # pylint: disable=W0703
                logger.warning(f"catch system exit exception, {e}")
                raise e
            except TypeError as e:     # pylint: disable=W0703
                logger.warning(f"catch type error exception, {e}")
                raise e
            except BaseException as e: # pylint: disable=W0703
                logger.warning(f"Base exception caught: {e}")
                self.handlers.tft.report_tft_status()
        return wrapper

    def update_status(self, run_phase: TrainPhase, **kwargs):
        """
            Handle update status.
        """
        if run_phase == TrainPhase.OPT_UPDATE_START:
            self.handlers.tft.set_start_updating_opt_state(**kwargs)

        if run_phase == TrainPhase.OPT_UPDATE_END:
            self.handlers.tft.train_step_end(**kwargs)

        if run_phase == TrainPhase.TRAIN_START:
            self.handlers.tft.register_processor(**kwargs)

    def handle_exit(self, **kwargs):
        """
            Handle exit.
        """
        self.handlers.tft.train_end(**kwargs)
