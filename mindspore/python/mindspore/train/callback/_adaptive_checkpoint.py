# Copyright 2025 Huawei Technologies Co., Ltd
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
"""Adaptive checkpoint callback implementation."""

import os
import time
import math

from mindspore import log as logger
from mindspore import _checkparam as Validator
from mindspore.train._utils import _make_directory
from mindspore.train.serialization import save_checkpoint
from mindspore.train.callback._callback import Callback
from mindspore.train.callback._checkpoint import CheckpointManager, _chg_ckpt_file_name_if_same_exist


class AdaptiveCheckpointConfig:
    """
    Configuration for adaptive checkpoint saving.

    Args:
        target_overhead_percentage (float): Target percentage of checkpoint saving overhead
            relative to total training time. Default: 5.0 (5%).
        initial_steps (int): Number of initial steps to measure overhead. Default: 100.
        stable_phase_threshold (int): Step threshold to enter stable training phase. Default: 1000.
        failure_rate (float): Expected failure rate (failures per step). Default: 1e-6.
        min_save_interval (int): Minimum steps between checkpoint saves. Default: 10.
        max_save_interval (int): Maximum steps between checkpoint saves. Default: 10000.
    """

    def __init__(self,
                 target_overhead_percentage: float = 5.0,
                 initial_steps: int = 100,
                 stable_phase_threshold: int = 1000,
                 failure_rate: float = 1e-6,
                 min_save_interval: int = 10,
                 max_save_interval: int = 10000,
                 keep_checkpoint_max=5,
                 integrated_save=False,
                 async_save=False,
                 saved_network=None,
                 append_info=None,
                 exception_save=False,
                 crc_check=False,
                 remove_redundancy=False,
                 format="ckpt",
                 **kwargs
                 ):
        self.target_overhead_percentage = Validator.check_positive_float(target_overhead_percentage)
        self.initial_steps = Validator.check_positive_int(initial_steps)
        self.stable_phase_threshold = Validator.check_positive_int(stable_phase_threshold)
        self.failure_rate = Validator.check_positive_float(failure_rate)
        self.min_save_interval = Validator.check_positive_int(min_save_interval)
        self.max_save_interval = Validator.check_positive_int(max_save_interval)
        self.keep_checkpoint_max = Validator.check_positive_int(keep_checkpoint_max)
        self.integrated_save = Validator.check_bool(integrated_save)
        self.async_save = Validator.check_bool(async_save)
        self.exception_save = Validator.check_bool(exception_save)
        self.crc_check = Validator.check_bool(crc_check)
        self.remove_redundancy = Validator.check_bool(remove_redundancy),
        self.format = Validator.check_isinstance(format)
        self.saved_network = saved_network
        self.append_info = append_info
        self.kwargs = kwargs

        if self.min_save_interval >= self.max_save_interval:
            raise ValueError("min_save_interval must be less than max_save_interval")


class AdaptiveModelCheckpoint(Callback):
    """
    Adaptive checkpoint callback that dynamically adjusts save frequency.

    This callback implements two phases:
    1. Initial phase: Adjusts save frequency based on checkpoint overhead percentage
    2. Stable phase: Uses optimal frequency based on failure rate and step time

    Args:
        prefix (Union[str, callable]): Prefix name for checkpoint files. Default: 'CKP'.
        directory (Union[str, callable]): Directory to save checkpoints. Default: None.
        config (AdaptiveCheckpointConfig): Adaptive checkpoint configuration. Default: None.
    """

    def __init__(self,
                 prefix=None,
                 directory=None,
                 config=None):

        super(AdaptiveModelCheckpoint, self).__init__()

        if not isinstance(prefix, (str, type(lambda: None))):
            raise ValueError("prefix must be str or callable")
        if directory is not None and not isinstance(directory, (str, type(lambda: None))):
            raise ValueError("directory must be str, callable or None")

        self._prefix = prefix
        self._directory = directory or os.getcwd()
        self._config = config or AdaptiveCheckpointConfig()

        self._step_times = []
        self._checkpoint_times = []
        self._current_save_interval = self._config.min_save_interval
        self._last_save_step = 0
        self._phase = "initial"  # "initial" or "stable"

        self._step_start_time = None
        self._checkpoint_start_time = None
        self._total_training_time = 0
        self._total_checkpoint_time = 0

        self._manager = CheckpointManager(format=self._config.format)

        self._prefix_func = None
        self._directory_func = None
        if callable(self._prefix):
            self._prefix_func = self._prefix
            self._prefix = "CKP"
        if callable(self._directory):
            self._directory_func = self._directory
            self._directory = os.getcwd()

        _make_directory(self._directory)

        logger.info(f"AdaptiveModelCheckpoint initialized with target overhead: "
                    f"{self._config.target_overhead_percentage}%")

    def on_train_step_begin(self, run_context):
        """Record step start time."""
        self._step_start_time = time.time()

    def on_train_step_end(self, run_context):
        """
        Handle step end: measure performance and decide whether to save checkpoint.
        """
        cb_params = run_context.original_args()
        current_step = cb_params.cur_step_num

        if self._step_start_time is not None:
            step_time = time.time() - self._step_start_time
            self._step_times.append(step_time)
            self._total_training_time += step_time

        if self._prefix_func:
            self._prefix = self._prefix_func(cb_params)
        if self._directory_func:
            self._directory = self._directory_func(cb_params)
            _make_directory(self._directory)

        should_save = self._should_save_checkpoint(current_step)

        if should_save:
            self._save_checkpoint(cb_params)
            self._last_save_step = current_step

        self._update_save_interval(current_step)

    def _should_save_checkpoint(self, current_step: int) -> bool:
        """Determine if checkpoint should be saved at current step."""
        if current_step - self._last_save_step >= self._current_save_interval:
            return True
        return False

    def _save_checkpoint(self, cb_params):
        """Save checkpoint and measure time."""
        self._checkpoint_start_time = time.time()

        step_num_in_epoch = int((cb_params.cur_step_num - 1) % cb_params.batch_num + 1)
        if self._prefix_func:
            cur_ckpoint_file = f"{self._prefix}.{self._checkpoint_config.format}"
        else:
            cur_ckpoint_file = (f"{self._prefix}-{cb_params.cur_epoch_num}_"
                                f"{step_num_in_epoch}.{self._checkpoint_config.format}")

        cur_ckpoint_file = _chg_ckpt_file_name_if_same_exist(
            self._directory, cur_ckpoint_file.split('.')[0])
        cur_ckpoint_file += f".{self._checkpoint_config.format}"

        self._manager.update_ckpoint_filelist(self._directory, self._prefix)
        if (self._checkpoint_config.keep_checkpoint_max and
                0 < self._checkpoint_config.keep_checkpoint_max <= self._manager.ckpoint_num):
            self._manager.remove_oldest_ckpoint_file()

        cur_file = os.path.join(self._directory, cur_ckpoint_file)
        network = (self._checkpoint_config.saved_network
                   if self._checkpoint_config.saved_network is not None
                   else cb_params.train_network)

        save_checkpoint(network, cur_file,
                        self._checkpoint_config.integrated_save,
                        self._checkpoint_config.async_save,
                        self._checkpoint_config.append_dict,
                        self._checkpoint_config.enc_key,
                        self._checkpoint_config.enc_mode,
                        crc_check=self._checkpoint_config.crc_check,
                        format=self._checkpoint_config.format)

        checkpoint_time = time.time() - self._checkpoint_start_time
        self._checkpoint_times.append(checkpoint_time)
        self._total_checkpoint_time += checkpoint_time

        logger.info(f"Checkpoint saved: {cur_file}, time: {checkpoint_time:.2f}s")

    def _update_save_interval(self, current_step: int):
        """Update save interval based on current phase and measurements."""
        if current_step < self._config.stable_phase_threshold:
            self._phase = "initial"
            self._update_initial_phase_interval()
        else:
            if self._phase == "initial":
                logger.info("Entering stable training phase")
                self._phase = "stable"
            self._update_stable_phase_interval()

    def _update_initial_phase_interval(self):
        """Update save interval during initial phase based on overhead percentage."""
        avg_checkpoint_time = sum(self._checkpoint_times) / len(self._checkpoint_times)
        avg_step_time = sum(self._step_times) / len(self._step_times)

        current_overhead = avg_checkpoint_time / (avg_step_time * self._current_save_interval + avg_checkpoint_time)

        target_overhead = self._config.target_overhead_percentage / 100.0

        if current_overhead > target_overhead:
            new_interval = int(self._current_save_interval * 1.2)
        elif current_overhead < target_overhead:
            new_interval = int(self._current_save_interval * 0.8)
        else:
            return

        new_interval = max(self._config.min_save_interval, min(new_interval, self._config.max_save_interval))

        if new_interval != self._current_save_interval:
            logger.info(f"Adjusting save interval: {self._current_save_interval} -> {new_interval} "
                        f"(overhead: {current_overhead * 100:.1f}%, target: {target_overhead * 100:.1f}%)")
            self._current_save_interval = new_interval

    def _update_stable_phase_interval(self):
        """Update save interval during stable phase using optimal formula."""
        avg_checkpoint_time = sum(self._checkpoint_times) / len(self._checkpoint_times)
        avg_step_time = sum(self._step_times) / len(self._step_times)

        optimal_interval = math.sqrt(2 * avg_checkpoint_time / (self._config.failure_rate * avg_step_time))

        new_interval = int(round(optimal_interval))
        new_interval = max(self._config.min_save_interval, min(new_interval, self._config.max_save_interval))

        if new_interval != self._current_save_interval:
            logger.info(f"Optimal save interval: {self._current_save_interval} -> {new_interval} "
                        f"(checkpoint_time: {avg_checkpoint_time:.2f}s, "
                        f"step_time: {avg_step_time:.3f}s, failure_rate: {self._config.failure_rate})")
            self._current_save_interval = new_interval

    def on_train_end(self, run_context):
        """Save final checkpoint and print statistics."""
        cb_params = run_context.original_args()
        self._save_checkpoint(cb_params)

        if self._total_training_time > 0:
            overhead_percentage = (self._total_checkpoint_time / self._total_training_time) * 100
            logger.info(f"Training completed. Total checkpoint overhead: {overhead_percentage:.2f}%")
            logger.info(f"Final save interval: {self._current_save_interval} steps")

    @property
    def current_save_interval(self):
        """Get current save interval."""
        return self._current_save_interval

    @property
    def current_phase(self):
        """Get current training phase."""
        return self._phase
