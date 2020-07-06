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
  ACTIVATION_RELU = 1,
  ACTIVATION_RELU1 = 2,
  ACTIVATION_RELU6 = 3,
  ACTIVATION_ELU = 4
};

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_OP_BASE_H
