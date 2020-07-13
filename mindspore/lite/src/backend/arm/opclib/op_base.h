/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_OP_BASE_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_OP_BASE_H

#include "src/backend/arm/opclib/quantization/quantize.h"

struct OpParameter {
  char name[100];
  int type;
};

enum ActivationTypeEnum {
  ACTIVATION_NONE = 0,
  ACTIVATION_RELU,
  ACTIVATION_SIGMOID,
  ACTIVATION_RELU6,
  ACTIVATION_ELU,
  ACTIVATION_LEAKY_RELU,
  ACTIVATION_ABS,
  ACTIVATION_RELU1,
  ACTIVATION_SOFTSIGN,
  ACTIVATION_SOFTPLUS,
  ACTIVATION_TANH,
  ACTIVATION_SELU,
  ACTIVATION_HSWISH,
  ACTIVATION_HSIGMOID,
  ACTIVATION_THRESHOLDRELU,
  ACTIVATION_LINEAR,
  ACTIVATION_UNKNOW
};

enum PadModeEnum { PADMODE_NOTSET = 0, PADMODE_SAME = 1, PADMODE_VALID = 2, PADMODE_CAFFE = 4, PADMODE_UNKNOWN = 99 };

enum RoundModeEnum { ROUNDMODE_FLOOR = 0, ROUNDMODE_CEIL, ROUNDMODE_UNKNOWN = 99 };

enum PoolModeEnum { POOLMODE_MAX = 0, POOLMODE_AVG, POOLMODE_UNKNOWN = 99 };

enum FmkTYpeEnum { FMK_TF = 0, FMK_CAFFE, FMK_TFLITE, FMK_ONNX, FMK_UNKNOWN = 99 };

enum QuantTypeEnum { QUANT_UINT8 = 0, QUANT_INT8, QUANT_UNKNOWN = 99 };

enum FormatTypeEnum { FORMAT_NHWC = 0, FORMA_NCHW, FORMA_NC4HW4, FORMA_NC8HW8, FORMA_NC16HW16, FORMA_UNKNOWN = 99 };

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_OP_BASE_H
