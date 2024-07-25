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
"""
Test module for testing the paralleled llama interface used for mindformers.
How to run this:
pytest tests/st/test_model/test_llama_model/test_parallel_train.py
pytest tests/st/test_model/test_llama_model/test_parallel_predict.py
"""
from training_checker import TrainingChecker
from mindformers.models.llama.llama_config import LlamaConfig
from mindformers.models.llama.llama import LlamaForCausalLM
from mindformers import Trainer, TrainingArguments
import os
import sys
import argparse
import numpy as np

import mindspore as ms
from mindspore import set_seed
from mindspore.communication import init
from mindspore.dataset import GeneratorDataset

workspace = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(workspace, "mindformers"))
print(workspace)

ms.set_context(mode=ms.GRAPH_MODE)
ms.set_auto_parallel_context(parallel_mode=ms.ParallelMode.SEMI_AUTO_PARALLEL,
                             gradients_mean=True,
                             full_batch=True,
                             enable_parallel_optimizer=True)
init()

EXPECT_RES_1 = 'hello world cost Jesus".illas assuredenez pollingumers educatorsUM punishment'\
               ' assuredenez assuredenez Annaenez Anna'
EXPECT_RES_2 = "I love Beijingpeople vest guests ClearlyucksScpeople saves assured accusing "\
               "assured accusingneed punishmentaste mil Vital"

EXPECT_LOSS_LIST_TRAIN_PP = {"loss_list_std": [10.453724, 10.469396, 10.475054, 10.478860, 10.470673,
                                               10.470819, 10.461852, 10.458104, 10.451439, 10.451496,],
                             "avg_step_time_std": 240}

EXPECT_LOSS_LIST_TRAIN_CP = {"loss_list_std": [10.449505, 10.468920, 10.475965, 10.475057, 10.476284,
                                               10.471227, 10.463202, 10.449236, 10.454335, 10.448462,],
                             "avg_step_time_std": 300}

EXPECT_LOSS_LIST_TRAIN_ACCU = {"loss_list_std": [10.449438, 10.468822, 10.475809, 10.474770, 10.476250,
                                                 10.471220, 10.463268, 10.449156, 10.454282, 10.448332,],
                               "avg_step_time_std": 140}

EXPECT_LOSS_LIST_TRAIN_DP = {"loss_list_std": [10.449440, 10.468822, 10.475815, 10.474775, 10.476258,
                                               10.471222, 10.463270, 10.449144, 10.454281, 10.448335],
                             "avg_step_time_std": 120}

EXPECT_LOSS_LIST_TRAIN_OPTIM_CUT = {"loss_list_std": [10.449440, 10.468822, 10.475809, 10.474773, 10.476253,
                                                      10.471221, 10.463266, 10.449151, 10.454279, 10.448337,],
                                    "avg_step_time_std": 120}


def generator_train():
    """train dataset generator"""
    seq_len = 1025
    step_num = 20
    batch_size = 8
    vocab_size = 32000
    input_ids = np.random.randint(low=0, high=vocab_size, size=(
        step_num * batch_size, seq_len,)).astype(np.int32)
    for idx in range(len(input_ids)):
        yield input_ids[idx]


def build_model(test_mode,
                is_dynamic=False,
                compute_dtype="float16",
                softmax_compute_type="float32",
                layernorm_compute_type="float32",
                rotary_dtype="float16",
                param_init_type="float16",
                callback=None,
                fine_grain_inteleave=1):
    """init task trainer."""
    set_seed(0)
    np.random.seed(0)

    args = TrainingArguments(
        batch_size=8, num_train_epochs=1, use_parallel=True)
    model_config = LlamaConfig(num_layers=4,
                               hidden_size=1536,
                               num_heads=12,
                               seq_length=1024,
                               batch_size=8,
                               use_flash_attention=True,
                               use_past=True,
                               is_dynamic=is_dynamic,
                               compute_dtype=compute_dtype,
                               layernorm_compute_type=layernorm_compute_type,
                               softmax_compute_type=softmax_compute_type,
                               rotary_dtype=rotary_dtype,
                               param_init_type=param_init_type,
                               do_sample=False,
                               fine_grain_inteleave=fine_grain_inteleave)

    if test_mode == "test_train":
        ms.set_context(jit_config={"jit_level": "O1", "infer_boost": "on"})
        LlamaConfig.use_past = False
    model = LlamaForCausalLM(model_config)

    if test_mode == "test_train":
        train_dataset = GeneratorDataset(
            generator_train, column_names=["input_ids"])
        train_dataset = train_dataset.batch(batch_size=8)
        task_trainer = Trainer(task='text_generation',
                               model=model,
                               args=args,
                               train_dataset=train_dataset,
                               callbacks=callback)
    else:
        task_trainer = Trainer(task='text_generation', model=model, args=args)
    return task_trainer


def run_llama_4p_train_pp_inteleave():
    """test msrun launch llama on 8p with pipeline_stage and multi-copy parallel for Trainer.train()."""
    callback = TrainingChecker(loss_list_std=EXPECT_LOSS_LIST_TRAIN_PP["loss_list_std"],
                               avg_step_time_std=EXPECT_LOSS_LIST_TRAIN_PP["avg_step_time_std"],
                               micro_batch_num=4,
                               micro_batch_interleave_num=2,
                               experiment_mode=False)

    task_trainer = build_model('test_train', callback=callback, fine_grain_inteleave=1)
    task_trainer.config.callbacks[1].save_checkpoint_steps = 100
    task_trainer.config.callbacks = task_trainer.config.callbacks[:1]
    task_trainer.config.runner_config.epochs = 1
    task_trainer.config.runner_config.sink_mode = True
    task_trainer.config.runner_wrapper.scale_sense.loss_scale_value = 1024
    task_trainer.set_parallel_config(data_parallel=1,
                                     model_parallel=2,
                                     pipeline_stage=2,
                                     micro_batch_num=4,
                                     micro_batch_interleave_num=2,
                                     vocab_emb_dp=False)
    task_trainer.train()
    sys.exit(0)


def run_llama_2p_train_cp():
    """test msrun launch llama on context parallel for Trainer.train()."""
    callback = TrainingChecker(loss_list_std=EXPECT_LOSS_LIST_TRAIN_CP["loss_list_std"],
                               avg_step_time_std=EXPECT_LOSS_LIST_TRAIN_CP["avg_step_time_std"],
                               micro_batch_num=2,
                               micro_batch_interleave_num=2,
                               experiment_mode=False)

    task_trainer = build_model('test_train', callback=callback)
    task_trainer.config.callbacks[1].save_checkpoint_steps = 100
    task_trainer.config.callbacks = task_trainer.config.callbacks[:1]
    task_trainer.config.runner_config.epochs = 1
    task_trainer.config.runner_config.sink_mode = True
    task_trainer.config.runner_wrapper.scale_sense.loss_scale_value = 1024
    task_trainer.set_parallel_config(data_parallel=1,
                                     model_parallel=1,
                                     context_parallel=2,
                                     pipeline_stage=1,
                                     micro_batch_num=2,
                                     micro_batch_interleave_num=2)
    task_trainer.train()
    sys.exit(0)


def run_llama_2p_train_grad_accu():
    """test msrun launch llama on gradient_accumulation for Trainer.train()."""
    callback = TrainingChecker(loss_list_std=EXPECT_LOSS_LIST_TRAIN_ACCU["loss_list_std"],
                               avg_step_time_std=EXPECT_LOSS_LIST_TRAIN_ACCU["avg_step_time_std"],
                               micro_batch_num=2,
                               gradient_accumulation_steps=2,
                               experiment_mode=False)

    task_trainer = build_model('test_train', callback=callback)
    task_trainer.config.callbacks[1].save_checkpoint_steps = 100
    task_trainer.config.callbacks = task_trainer.config.callbacks[:1]
    task_trainer.config.runner_config.epochs = 1
    task_trainer.config.runner_config.sink_mode = True
    task_trainer.config.runner_config.gradient_accumulation_steps = 2
    task_trainer.config.runner_wrapper.scale_sense.loss_scale_value = 1024
    task_trainer.set_parallel_config(data_parallel=2,
                                     model_parallel=1,
                                     pipeline_stage=1,
                                     micro_batch_num=2)
    task_trainer.train()
    sys.exit(0)


def run_llama_2p_train_dp():
    """test msrun launch llama on data parallel for Trainer.train()."""
    callback = TrainingChecker(loss_list_std=EXPECT_LOSS_LIST_TRAIN_DP["loss_list_std"],
                               avg_step_time_std=EXPECT_LOSS_LIST_TRAIN_DP["avg_step_time_std"],
                               micro_batch_num=2,
                               experiment_mode=False)

    task_trainer = build_model('test_train', callback=callback)
    task_trainer.config.callbacks[1].save_checkpoint_steps = 100
    task_trainer.config.callbacks = task_trainer.config.callbacks[:1]
    task_trainer.config.runner_config.epochs = 1
    task_trainer.config.runner_config.sink_mode = True
    task_trainer.config.runner_wrapper.scale_sense.loss_scale_value = 1024
    task_trainer.set_parallel_config(data_parallel=2,
                                     model_parallel=1,
                                     pipeline_stage=1,
                                     micro_batch_num=2)
    task_trainer.train()
    sys.exit(0)


def run_llama_2p_train_dp_optim_cut():
    """test msrun launch llama on data parallel with cuting optimizer weight for Trainer.train()."""
    callback = TrainingChecker(loss_list_std=EXPECT_LOSS_LIST_TRAIN_OPTIM_CUT["loss_list_std"],
                               avg_step_time_std=EXPECT_LOSS_LIST_TRAIN_OPTIM_CUT["avg_step_time_std"],
                               micro_batch_num=2,
                               experiment_mode=False)

    task_trainer = build_model('test_train', callback=callback)
    task_trainer.config.callbacks[1].save_checkpoint_steps = 100
    task_trainer.config.callbacks = task_trainer.config.callbacks[:1]
    task_trainer.config.runner_config.epochs = 1
    task_trainer.config.runner_config.sink_mode = True
    task_trainer.config.runner_wrapper.scale_sense.loss_scale_value = 1024
    task_trainer.config.parallel.parallel_optimizer_config.gradient_accumulation_shard = False
    task_trainer.config.parallel.parallel_optimizer_config.parallel_optimizer_threshold = 64
    task_trainer.config.parallel.parallel_optimizer_config.optimizer_weight_shard_size = 1
    task_trainer.set_parallel_config(data_parallel=2,
                                     model_parallel=1,
                                     pipeline_stage=1,
                                     micro_batch_num=2,
                                     use_seq_parallel=True)
    task_trainer.train()
    sys.exit(0)


def check_predict_result(outputs, expect_result):
    for text_output in outputs:
        results = text_output["text_generation_text"]
        for result in results:
            if result != expect_result:
                return False
    return True


def run_llama_2p_predict():
    """test msrun launch llama on 2p for Trainer.predict()."""
    task_trainer = build_model(
        'test_predict', True, "float16", "float16", "float16", "float16", "float16")
    task_trainer.set_parallel_config(
        data_parallel=1, model_parallel=2, pipeline_stage=1, micro_batch_num=1)
    predict_data = ["hello world!"] * 8
    outputs = task_trainer.predict(input_data=predict_data, max_length=20,
                                   repetition_penalty=1, top_k=3, top_p=1, batch_size=8)

    assert check_predict_result(outputs, EXPECT_RES_1)
    predict_data = ["I love Beijing"] * 8
    outputs = task_trainer.predict(input_data=predict_data, max_length=20,
                                   repetition_penalty=1, top_k=3, top_p=1, batch_size=8)
    assert check_predict_result(outputs, EXPECT_RES_2)

    predict_data = ["hello world!"] * 16
    outputs = task_trainer.predict(input_data=predict_data, max_length=20,
                                   repetition_penalty=1, top_k=3, top_p=1, batch_size=8)
    assert check_predict_result(outputs, EXPECT_RES_1)


def run_llama_2p_predict_bf16():
    """test msrun launch llama on 2p for Trainer.predict()."""
    task_trainer = build_model(
        'test_predict_bf16', True, "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16")
    predict_data = ["hello world!"] * 8
    task_trainer.set_parallel_config(
        data_parallel=1, model_parallel=2, pipeline_stage=1, micro_batch_num=1)
    task_trainer.predict(input_data=predict_data, max_length=20,
                         repetition_penalty=1, top_k=3, top_p=1, batch_size=8)
    predict_data = ["I love Beijing"] * 8
    task_trainer.predict(input_data=predict_data, max_length=20,
                         repetition_penalty=1, top_k=3, top_p=1, batch_size=8)

    predict_data = ["hello world!"] * 16
    task_trainer.predict(input_data=predict_data, max_length=20,
                         repetition_penalty=1, top_k=3, top_p=1, batch_size=8)


def run_llama():
    """
    Feature: Trainer.train() Trainer.predict()
    Description: Test trainer for train/predict on parallel mode.
    Expectation: TypeError, ValueError, RuntimeError
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--test_train_pp', default=False, type=bool,
        help='test msrun launch llama on train mode.')
    parser.add_argument(
        '--test_predict', default=False, type=bool,
        help='test msrun launch llama on predict mode.')
    parser.add_argument(
        '--test_predict_bf16', default=False, type=bool,
        help='test msrun launch llama on bfloat16 predict mode.')
    parser.add_argument(
        '--test_train_cp', default=False, type=bool,
        help='test msrun launch llama on train mode.')
    parser.add_argument(
        '--test_train_accu', default=False, type=bool,
        help='test msrun launch llama on train mode.')
    parser.add_argument(
        '--test_train_dp', default=False, type=bool,
        help='test msrun launch llama on train mode.')
    parser.add_argument(
        '--test_train_dp_optim_cut', default=False, type=bool,
        help='test msrun launch llama on train mode.')

    args = parser.parse_args()
    if args.test_train_pp:
        run_llama_4p_train_pp_inteleave()
    elif args.test_predict:
        run_llama_2p_predict()
    elif args.test_predict_bf16:
        run_llama_2p_predict_bf16()
    elif args.test_train_cp:
        run_llama_2p_train_cp()
    elif args.test_train_accu:
        run_llama_2p_train_grad_accu()
    elif args.test_train_dp:
        run_llama_2p_train_dp()
    elif args.test_train_dp_optim_cut:
        run_llama_2p_train_dp_optim_cut()


run_llama()
