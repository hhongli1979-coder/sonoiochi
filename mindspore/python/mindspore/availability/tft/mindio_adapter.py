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
"""Checkpoint related classes and functions."""

import os
from functools import wraps
from typing import Callable
from mindspore.train.serialization import save_checkpoint
from mindspore import _checkparam as Validator
from mindspore import context
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
from mindspore.communication import get_rank, get_group_size
from mindspore import log as logger
from mindspore.train.serialization import _get_cur_rank_dp
from mindspore._c_expression import _repair_device, _stop_device, _tft_sem_post
from mindspore._c_expression import clean_tdt_channel
from mindspore._c_expression import send_recv
from mindspore._c_expression import CollectiveManager
from mindspore._c_expression import _get_uce_process_strategy, _get_uce_mem_info
from mindspore._c_expression import Tensor as Tensor_
from mindspore.availability.core.utils import _CtxParam
import mindspore
import mindspore.common.dtype as mstype


def _get_ckpt_dir(step, ckpt_save_path, is_tmp_file):
    """ Common func to generate ckpt dir name."""
    tmp = "_tmp" if is_tmp_file else ""
    mid_dir = f"tft_saved_checkpoints-step_{str(step)}{tmp}"
    return os.path.join(ckpt_save_path, mid_dir)

def _save_checkpoint_on_failure(step, save_info, args, cb_ctx):
    """ Callback used for TFT save ckpt function when errors occur."""
    logger.info("Enter _save_checkpoint_on_failure function")
    if not _is_params_consistent(args, cb_ctx):    # pylint: disable=W0212
        raise RuntimeError("Can't save parameters, because they are left in inconsistent state!")

    ckpt_save_path = cb_ctx.ckpt_save_path
    cb_params = args
    cur_rank = get_rank()
    cur_step_num = cb_params.cur_step_num
    cur_epoch_num = cb_params.cur_epoch_num
    batch_num = cb_params.batch_num
    if cur_step_num > step:
        cur_epoch_num = (step - 1) // batch_num + 1
    step_num_in_epoch = int((step - 1) % batch_num + 1)

    append_dict = {}
    append_dict["epoch_num"] = cur_epoch_num
    append_dict["step_num"] = step
    append_dict["cur_rank"] = cur_rank
    append_dict["batch_num"] = batch_num
    append_dict["__exception_save__"] = True

    append_dict["global_step"] = Parameter([cb_params.global_step])
    outputs = cb_params.net_outputs if "net_outputs" in cb_params else None
    if isinstance(outputs, (tuple, list)) and len(outputs) >= 3:
        append_dict["loss_scale"] = outputs[2]

    ckpt_file = f"ttp_rank_{str(cur_rank)}-{str(cur_epoch_num)}_{str(step_num_in_epoch)}.ckpt"
    cur_ckpt_dir = _get_ckpt_dir(step, ckpt_save_path, True) + "/rank_" + str(cur_rank)
    os.makedirs(cur_ckpt_dir, exist_ok=True)
    cur_file = os.path.join(cur_ckpt_dir, ckpt_file)
    save_checkpoint(cb_params.train_network, cur_file,
                    integrated_save=False, append_dict=append_dict)
    logger.info("Finish _save_checkpoint_on_failure function")

def _rename_save_result(step, cb_ctx):
    """ Callback used for TFT rename function after ckpt save callback was finished and successful."""
    logger.info("Enter _rename_save_result function")
    tmp_dir = _get_ckpt_dir(step, cb_ctx.ckpt_save_path, True)
    fin_dir = _get_ckpt_dir(step, cb_ctx.ckpt_save_path, False)

    os.rename(tmp_dir, fin_dir)
    logger.info("Finish _rename_save_result function")

def _tft_exit_cb(ctx):
    logger.error("Enter mindio ttp exit process, which means other ranks occur exception, check other ranks' logs!")
    _tft_sem_post()
    os._exit(1)   # pylint: disable=W0212

def _tft_repair_callback(step, need_rebuild, error_ranks, repair_info, args, cb_ctx):
    """ Callback used for TFT repair function."""
    logger.info("Enter _tft_repair_callback repair type: {}".format(repair_info["repair_type"]))
    if(repair_info["repair_type"] == cb_ctx.tft.RepairType.RT_UCE_HIGHLEVEL.value\
or repair_info["repair_type"] == cb_ctx.tft.RepairType.RT_UCE_LOWLEVEL.value):
        logger.info("Enter _tft_repair_callback uce REPARI_DEVICE device_id : {}".format(cb_ctx.device_id))
        _repair_device(cb_ctx.device_id)

    if(repair_info["repair_type"] == cb_ctx.tft.RepairType.RT_UCE_HIGHLEVEL.value\
       or repair_info["repair_type"] == cb_ctx.tft.RepairType.RT_SEND.value):
        logger.info("Enter _tft_repair_callback SEND_RECV repair type: \
{}, src_rank:{}, dst_rank: {}".format(repair_info["repair_type"], repair_info["src"], repair_info["dst"]))
        cb_params = args
        src_rank = repair_info["src"][0]
        dst_rank = repair_info["dst"][0]
        send_recv(cb_params.train_network.trainable_params(), src_rank, dst_rank)
    logger.info("Finish _tft_repair_callback")


def _tft_clean_callback(is_uce_error, args, ctx):
    """ Callback used for TFT clean function."""
    logger.info("Enter _tft_clean_callback")
    ret = 0
    if is_uce_error:
        _get_uce_mem_info(ctx.device_id)
        err_strategy = _get_uce_process_strategy()
        logger.info("_tft_clean_callback err_strategy: {}".format(err_strategy))
        if err_strategy == "RS_UCE_HIGHLEVEL":
            ret = 0
        elif err_strategy == "RS_UCE_LOWLEVEL":
            ret = 2
        else:
            ret = 1
    clean_tdt_channel()
    logger.info("Enter _tft_clean_callback resume_hccl_comm")
    CollectiveManager.get_instance().resume_hccl_comm()
    logger.info("Finish _tft_clean_callback, ret: {}".format(ret))
    return ret

def _is_params_consistent(args, cb_ctx):
    """
        check if network parameters in consistent status
    """
    # used for graph mode only
    if cb_ctx.mode != context.GRAPH_MODE:
        return True
    for key, param in args.train_network.parameters_and_names():
        if "tft_g_one_flag" in key:
            with mindspore.hal.StreamCtx(cb_ctx.s1):
                tft_g_one_flag = Tensor(Tensor_.move_to(param, "CPU", False))
            cb_ctx.s1.synchronize()
            return int(tft_g_one_flag) == 1
    return False

def _tft_stop_callback(args, cb_ctx):
    """ Callback used for TFT stop function."""
    logger.info("Enter _tft_stop_callback device_id: {}".format(cb_ctx.device_id))
    _stop_device(cb_ctx.device_id)
    if not _is_params_consistent(args, cb_ctx):
        raise RuntimeError("Can't stop device, because training parameters are left in inconsistent state!")
    logger.info("Finish _tft_stop_callback")

class MindIOAdapter:
    """
        Used for Mindspore High availability manager
    """
    def __init__(self, controller_ip, controller_port, ckpt_save_path, **kwargs):
        """
        Do at tarin start.
        """
        logger.info("Begin to init MindIO TFT controller and processor.")
        tft_env = os.getenv("MS_ENABLE_TFT", "")
        if ("TTP:1" not in tft_env) and ("UCE:1" not in tft_env):
            raise ValueError("MindIO TFT feature initialization need custom switch on[MS_ENABLE_TFT='{TTP:1,UCE:1}']!")

        device_target = context.get_context("device_target")
        if device_target != "Ascend":
            raise ValueError("MindIO TFT feature only support on Ascend device!")
        mode = context.get_context("mode")
        self.mode = mode
        # used for hold mindio context common params, such as tft reference,  init ckpt path.
        self.ctx_params = _CtxParam()

        Validator.check_non_negative_int(controller_port)

        from mindio_ttp import framework_ttp as tft
        self.tft = tft
        self.ckpt_save_path = ckpt_save_path
        self.device_id = context.get_context("device_id")
        self.s1 = mindspore.hal.Stream()
        self.assign = mindspore.ops.Assign()
        self.allreduce = mindspore.ops.AllReduce()
        self.g_one = Parameter(Tensor([1], dtype=mstype.int32))
        self.has_init_replica = False

        if self.mode == context.PYNATIVE_MODE:
            from mindspore.common.api import _pynative_executor
            self.allreduce = mindspore.ops.AllReduce()
            self.py_exec = _pynative_executor

        world_size = get_group_size()
        cur_rank = get_rank()
        controller_rank = kwargs.get("controller_rank", 0)
        enable_tls = kwargs.get("enable_tls", False)
        tls_option_top_path = kwargs.get("tls_option_top_path", '')
        enable_local_copy = kwargs.get("enable_optimizer_state_local_copy", False)

        self.controller_rank = controller_rank

        if cur_rank == controller_rank:
            logger.info(f"Begin to start MindIO TFT controller on rank_id:{cur_rank}")
            self.tft.tft_init_controller(cur_rank, world_size, enable_local_copy)
            self.tft.tft_start_controller(controller_ip, controller_port, enable_tls, tls_option_top_path)
            logger.info("Finish start MindIO TFT controller.")

        self.tft.tft_init_processor(cur_rank, world_size, enable_local_copy, enable_tls, tls_option_top_path)
        # it seems mindio tft check reboot node after start processor
        self.tft.tft_start_processor(controller_ip, controller_port)

        logger.info("Finish init MindIO TFT controller and processor.")

    def ha_excption_handler(self, func: Callable):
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
                self.tft.tft_report_error(self.tft.ReportState.RS_UNKNOWN.value)
        return wrapper

    def get_states(self, error_type):
        states = {
            "UCEError": self.tft.ReportState.RS_UCE_HIGHLEVEL.value,
            "ForceStopError": self.tft.ReportState.RS_NORMAL.value,
            "ArfFinish": self.tft.ReportState.RS_PREREPAIR_FINISH.value,
            "UNKNOWN": self.tft.ReportState.RS_UNKNOWN.value
        }
        ret = states.get(error_type)
        if ret is None:
            raise ValueError(f"Unknown error type: {error_type}")
        return ret

    def report_tft_status(self, status_type):
        logger.warning(f"Try to report error: {status_type}")
        states = self.get_states(status_type)
        self.tft.tft_report_error(states)

    def _set_tft_optimizer_replica(self):
        """ set Mindio TFT optimizer replica info, used internal. """
        cur_rank = get_rank()
        train_network = self.ctx_params.train_network
        # in data_parallel mode, every ranks has same train parameters
        if context.get_auto_parallel_context("parallel_mode") == "data_parallel":
            group_size = get_group_size()
            dp = tuple(range(group_size))
        else:
            param_layout_dict = train_network.parameter_layout_dict
            dp = _get_cur_rank_dp(param_layout_dict) if param_layout_dict else _get_cur_rank_dp(train_network)
        logger.warning(f"Set TFT replica with dp: {dp}.")
        replica_info = [
            {
                "type": 1,
                "rank_list": list(dp),
                "replica_cnt": len(dp),
                "replica_shift": 0
            }
        ]
        self.tft.tft_set_optimizer_replica(cur_rank, replica_info)

    def register_processor(self, train_network, optimizer, batch_num=0):
        """
        Do at tarin start.
        """
        self.ctx_params.train_network = train_network
        self.ctx_params.optimizer = optimizer
        self.ctx_params.batch_num = batch_num

        self.tft.tft_register_save_ckpt_handler(_save_checkpoint_on_failure, self)
        self.tft.tft_register_rename_handler(_rename_save_result, self)
        self.tft.tft_register_exit_handler(_tft_exit_cb, self)
        self.tft.tft_register_stop_handler(_tft_stop_callback, self)
        self.tft.tft_register_clean_handler(_tft_clean_callback, self)
        self.tft.tft_register_repair_handler(_tft_repair_callback, self)

        self.tft.tft_set_step_args(self.ctx_params)

    def train_end(self):
        """
        Do at tarin end.
        """
        cur_rank = get_rank()
        if cur_rank == self.controller_rank:
            self.tft.tft_destroy_controller()
        self.tft.tft_destroy_processor()

    def set_start_updating_opt_state(self, step=-1):
        """
        Send updating state to mindio before optimizer updating.
        """
        if self.has_init_replica is True and  self.mode == context.PYNATIVE_MODE:
            self.allreduce(self.g_one)
            self.py_exec.sync()
            self.tft.tft_start_updating_os(step)


    def train_step_end(self, cur_epoch_num, cur_step_num, global_step):
        """
        And report status to MindIO TFT after every step finished.

        Args:
            run_context (RunContext): Context of the train running. Refer to
                                      :class:`mindspore.train.RunContext` for detail.
        """
        if self.has_init_replica is False:
            self.has_init_replica = True
            self._set_tft_optimizer_replica()
        self.ctx_params.cur_step_num = cur_step_num
        self.ctx_params.cur_epoch_num = cur_epoch_num
        self.ctx_params.global_step = global_step
        logger.debug("START Set optimizer finish step status to TFT. step: {}".format(cur_step_num))
        self.tft.tft_end_updating_os(global_step if global_step > cur_step_num else cur_step_num)
        mode = context.get_context("mode")
        if mode == context.GRAPH_MODE:
            if self.ctx_params.optimizer is not None:
                self.assign(self.ctx_params.optimizer.tft_g_one_flag, self.g_one)
            else:
                self.assign(self.ctx_params.train_network.optimizer.tft_g_one_flag, self.g_one)
        logger.debug("END Set optimizer finish step status to TFT.")
