/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_NNACL_DECODER_LAYER_PARAMETER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_NNACL_DECODER_LAYER_PARAMETER_H_

#include "nnacl/op_base.h"

typedef struct DecoderLayerParameter {
  OpParameter op_parameter_;
  int head_num_;
  int head_size_;
  bool post_layernorm_;
  float eps_layernorm1_;
  float eps_layernorm2_;
  float eps_layernorm3_;
  int ffn_hidden_size_;
  bool position_bias1_;
  bool position_bias2_;
  float scale1_;
  float scale2_;
  ActType act_type_;
} DecoderLayerParameter;

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_NNACL_DECODER_LAYER_PARAMETER_H_
