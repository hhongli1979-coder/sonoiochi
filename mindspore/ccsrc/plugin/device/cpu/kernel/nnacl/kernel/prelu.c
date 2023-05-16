/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "nnacl/kernel/prelu.h"
#include "nnacl/prelu_parameter.h"
#include "nnacl/op_base.h"
#include "nnacl/fp32/prelu_fp32.h"
#ifdef ENABLE_FP16
#include "nnacl/fp16/prelu_fp16.h"
#endif

int prelu_prepare(struct KernelBase *self) {
  PReluStruct *prelu = (PReluStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(prelu);
  PReluParameter *param = (PReluParameter *)prelu->base_.param_;
  NNACL_CHECK_NULL_RETURN_ERR(param);
  NNACL_CHECK_FALSE(prelu->base_.in_size_ < TWO_TENSOR, NNACL_ERR);
  NNACL_CHECK_FALSE(prelu->base_.out_size_ < ONE_TENSOR, NNACL_ERR);
  NNACL_CHECK_NULL_RETURN_ERR(prelu->base_.in_[FIRST_INPUT]);
  NNACL_CHECK_NULL_RETURN_ERR(prelu->base_.in_[SECOND_INPUT]);
  NNACL_CHECK_NULL_RETURN_ERR(prelu->base_.out_[OUTPUT_INDEX]);

  int slope_shapes = GetElementNum(prelu->base_.in_[SECOND_INPUT]);
  int input_channel = GetChannel(prelu->base_.in_[FIRST_INPUT]);
  NNACL_CHECK_FALSE((slope_shapes != Num1) && (slope_shapes != input_channel), NNACL_ERR);
  if (slope_shapes == Num1) {
    param->channelShared = true;
  } else {
    param->channelShared = false;
  }
  return NNACL_OK;
}

int prelu_resize(struct KernelBase *self) {
  PReluStruct *prelu = (PReluStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(prelu);
  PReluParameter *param = (PReluParameter *)prelu->base_.param_;
  NNACL_CHECK_NULL_RETURN_ERR(param);

  param->input_num_ = GetElementNum(prelu->base_.in_[FIRST_INPUT]);
  NNACL_CHECK_TRUE_RET(param->input_num_ == GetElementNum(prelu->base_.out_[FIRST_INPUT]), NNACL_ERR);
  NNACL_CHECK_FALSE(GetChannel(prelu->base_.in_[FIRST_INPUT]) == NNACL_ERR, NNACL_ERR);
  param->channel_num_ = GetChannel(prelu->base_.in_[FIRST_INPUT]);
  return NNACL_OK;
}

int prelu_release(struct KernelBase *self) { return NNACL_OK; }

int prelu_do_compute(void *cdata, int task_id, float l, float r) {
  PReluStruct *prelu = (PReluStruct *)cdata;
  NNACL_CHECK_NULL_RETURN_ERR(prelu);
  PReluParameter *param = (PReluParameter *)prelu->base_.param_;
  NNACL_CHECK_NULL_RETURN_ERR(param);
  NNACL_CHECK_FALSE(prelu->base_.thread_nr_ == 0, NNACL_ERR);

  int num = param->channelShared ? param->input_num_ : param->input_num_ / param->channel_num_;
  int step = UP_DIV(num, prelu->base_.thread_nr_);
  int start = task_id * step;
  int end = MSMIN(start + step, num);
  if (param->channelShared) {
#ifdef ENABLE_FP16
    prelu->PReluShareChannelCompute((void *)prelu->input_data_, (void *)prelu->output_data_,
                                    ((float16_t *)prelu->slope_data_)[FIRST_INPUT], start, end);
#else
    prelu->PReluShareChannelCompute((void *)prelu->input_data_, (void *)prelu->output_data_,
                                    ((float *)prelu->slope_data_)[FIRST_INPUT], start, end);
#endif
  } else {
    prelu->PReluCompute((void *)prelu->input_data_, (void *)prelu->output_data_, (void *)prelu->slope_data_, start, end,
                        param->channel_num_);
  }
  return NNACL_OK;
}

int prelu_compute(struct KernelBase *self) {
  PReluStruct *prelu = (PReluStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(prelu);
  prelu->input_data_ = prelu->base_.in_[FIRST_INPUT]->data_;
  NNACL_CHECK_NULL_RETURN_ERR(prelu->input_data_);
  prelu->slope_data_ = prelu->base_.in_[SECOND_INPUT]->data_;
  NNACL_CHECK_NULL_RETURN_ERR(prelu->slope_data_);
  prelu->output_data_ = prelu->base_.out_[OUTPUT_INDEX]->data_;
  NNACL_CHECK_NULL_RETURN_ERR(prelu->output_data_);

  return self->env_->parallel_launch(self->env_->thread_pool_, prelu_do_compute, prelu, prelu->base_.thread_nr_);
}

KernelBase *CreatePRelu(OpParameter *param, int data_type) {
  PReluStruct *prelu = (PReluStruct *)malloc(sizeof(PReluStruct));
  NNACL_MALLOC_CHECK_NULL_RETURN_NULL(prelu);
  prelu->base_.prepare = prelu_prepare;
  prelu->base_.resize = prelu_resize;
  prelu->base_.release = prelu_release;
  prelu->base_.compute = prelu_compute;
  prelu->PReluCompute = PRelu;
  prelu->PReluShareChannelCompute = PReluShareChannel;
#ifdef ENABLE_FP16
  if (data_type == kNumberTypeFloat16) {
    prelu->PReluCompute = PReluFp16;
    prelu->PReluShareChannelCompute = PReluShareChannelFp16;
  }
#endif
  return (KernelBase *)prelu;
}

REG_KERNEL_CREATOR(PrimType_PReLUFusion, kNumberTypeFloat16, CreatePRelu);
REG_KERNEL_CREATOR(PrimType_PReLUFusion, kNumberTypeFloat32, CreatePRelu);
