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

#ifndef NNACL_KERNEL_PRELU_H
#define NNACL_KERNEL_PRELU_H

#include "nnacl/op_base.h"
#include "nnacl/tensor_c.h"
#include "nnacl/kernel.h"

typedef struct PReluStruct {
  KernelBase base_;
  void *input_data_;
  void *slope_data_;
  void *output_data_;
  void (*PReluCompute)(const void *input, void *output, const void *slope, int start, int end, int channel);
  void (*PReluShareChannelCompute)(const void *input, void *output, float slope, int start, int end);
} PReluStruct;

KernelBase *CreatePRelu(OpParameter *param, int data_type);

#endif  // NNACL_KERNEL_PRELU_H
