# Copyright 2020 Huawei Technologies Co., Ltd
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

"""task distill script"""

import os
from mindspore import context
from mindspore.train.model import Model
from mindspore.train.callback import TimeMonitor
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell
from mindspore.nn.optim import AdamWeightDecayDynamicLR
from src.config import bert_teacher_net_cfg, bert_student_net_cfg
from src.dataset import create_tinybert_dataset
from src.utils import LossCallBack, ModelSaveCkpt, EvalCallBack
from src.td_config import phase1_cfg, phase2_cfg
from src.tinybert_for_gd_td import BertEvaluationCell, BertNetworkWithLoss_td

_cur_dir = os.getcwd()
save_ckpt_dir = os.path.join(_cur_dir, 'tinybert_save_ckpt')
if not os.path.exists(save_ckpt_dir):
    os.makedirs(save_ckpt_dir)

def run_predistill():
    """
    run predistill
    """
    cfg = phase1_cfg
    context.set_context(mode=context.GRAPH_MODE, device_target=cfg.device_target, device_id=cfg.device_id)
    load_teacher_checkpoint_path = cfg.load_teacher_checkpoint_path
    load_student_checkpoint_path = cfg.load_student_checkpoint_path
    netwithloss = BertNetworkWithLoss_td(teacher_config=bert_teacher_net_cfg, teacher_ckpt=load_teacher_checkpoint_path,
                                         student_config=bert_student_net_cfg, student_ckpt=load_student_checkpoint_path,
                                         is_training=True, task_type='classification',
                                         num_labels=cfg.num_labels, is_predistill=True)

    rank = 0
    dataset = create_tinybert_dataset('td', cfg.epoch_size, cfg.device_num, rank, cfg.do_shuffle,
                                      cfg.enable_data_sink, cfg.data_sink_steps,
                                      cfg.data_dir, cfg.schema_dir)

    dataset_size = dataset.get_dataset_size()
    repeat_count = dataset.get_repeat_count()
    optimizer_cfg = cfg.optimizer_cfg
    optimizer = AdamWeightDecayDynamicLR(netwithloss.trainable_params(), decay_steps=int(dataset_size * repeat_count),
                                         learning_rate=optimizer_cfg.AdamWeightDecayDynamicLR.learning_rate,
                                         end_learning_rate=optimizer_cfg.AdamWeightDecayDynamicLR.end_learning_rate,
                                         power=optimizer_cfg.AdamWeightDecayDynamicLR.power,
                                         warmup_steps=int(dataset_size / 10),
                                         weight_decay=optimizer_cfg.AdamWeightDecayDynamicLR.weight_decay,
                                         eps=optimizer_cfg.AdamWeightDecayDynamicLR.eps)

    callback = [TimeMonitor(dataset_size), LossCallBack(), ModelSaveCkpt(netwithloss.bert, 100, 3, save_ckpt_dir)]
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=optimizer_cfg.loss_scale_value,
                                             scale_factor=optimizer_cfg.scale_factor,
                                             scale_window=optimizer_cfg.scale_window)
    netwithgrads = BertEvaluationCell(netwithloss, optimizer=optimizer, scale_update_cell=update_cell)
    model = Model(netwithgrads)
    model.train(repeat_count, dataset, callbacks=callback, dataset_sink_mode=(cfg.enable_data_sink == 'true'))

def run_task_distill(ckpt_file):
    """
    run task distill
    """
    if ckpt_file == '':
        raise ValueError("Student ckpt file should not be None")
    cfg = phase2_cfg
    context.set_context(mode=context.GRAPH_MODE, device_target=cfg.device_target, device_id=cfg.device_id)
    load_teacher_checkpoint_path = cfg.load_teacher_checkpoint_path
    load_student_checkpoint_path = ckpt_file
    netwithloss = BertNetworkWithLoss_td(teacher_config=bert_teacher_net_cfg, teacher_ckpt=load_teacher_checkpoint_path,
                                         student_config=bert_student_net_cfg, student_ckpt=load_student_checkpoint_path,
                                         is_training=True,
                                         task_type='classification', num_labels=cfg.num_labels, is_predistill=False)

    rank = 0
    dataset = create_tinybert_dataset('td', cfg.epoch_size, cfg.device_num, rank, cfg.do_shuffle,
                                      cfg.enable_data_sink, cfg.data_sink_steps,
                                      cfg.data_dir, cfg.schema_dir)

    dataset_size = dataset.get_dataset_size()
    repeat_count = dataset.get_repeat_count()
    optimizer_cfg = cfg.optimizer_cfg
    optimizer = AdamWeightDecayDynamicLR(netwithloss.trainable_params(), decay_steps=int(dataset_size * repeat_count),
                                         learning_rate=optimizer_cfg.AdamWeightDecayDynamicLR.learning_rate,
                                         end_learning_rate=optimizer_cfg.AdamWeightDecayDynamicLR.end_learning_rate,
                                         power=optimizer_cfg.AdamWeightDecayDynamicLR.power,
                                         warmup_steps=int(dataset_size * repeat_count / 10),
                                         weight_decay=optimizer_cfg.AdamWeightDecayDynamicLR.weight_decay,
                                         eps=optimizer_cfg.AdamWeightDecayDynamicLR.eps)

    eval_dataset = create_tinybert_dataset('td', cfg.epoch_size, cfg.device_num, rank, cfg.do_shuffle,
                                           cfg.enable_data_sink, cfg.data_sink_steps,
                                           cfg.eval_data_dir, cfg.schema_dir)
    callback = [TimeMonitor(dataset_size), LossCallBack(), ModelSaveCkpt(netwithloss.bert, 100, 3, save_ckpt_dir),
                EvalCallBack(netwithloss.bert, eval_dataset)]
    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=optimizer_cfg.loss_scale_value,
                                             scale_factor=optimizer_cfg.scale_factor,
                                             scale_window=optimizer_cfg.scale_window)

    netwithgrads = BertEvaluationCell(netwithloss, optimizer=optimizer, scale_update_cell=update_cell)
    model = Model(netwithgrads)
    model.train(repeat_count, dataset, callbacks=callback, dataset_sink_mode=False)


if __name__ == '__main__':
    run_predistill()
    lists = os.listdir(save_ckpt_dir)
    if lists:
        lists.sort(key=lambda fn: os.path.getmtime(save_ckpt_dir+'/'+fn))
        name_ext = os.path.splitext(lists[-1])
        if name_ext[-1] != ".ckpt":
            raise ValueError("Invalid file, checkpoint file should be .ckpt file")
        newest_ckpt_file = os.path.join(save_ckpt_dir, lists[-1])
        run_task_distill(newest_ckpt_file)
    else:
        raise ValueError("Checkpoint file not exists, please make sure ckpt file has been saved")
