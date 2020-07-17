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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_DEPTHWISE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_DEPTHWISE_H_

#include "src/backend/arm/opclib/conv_parameter.h"

void DwConv(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
            ConvParameter *conv_param);

void DwConvC4(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
               ConvParameter *conv_param);

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_DEPTHWISE_H_