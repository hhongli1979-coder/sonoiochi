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
#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_DECONV_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_DECONV_H_

#include "op_base.h"
#include "conv_parameter.h"
#include "fullconnection.h"
#include "strassen_matmul.h"

void PackDeConvWeightFp32(const float *weight, float *dst, int input_channel, int output_channel, int plane);

int DeConvFp32(const float *input, const float *weight, float *output, float *tmp_buffer,
               StrassenMatMulParameter matmul_param);

int DeConvPostFp32(const float *src, float *dst, const float *bias, int oc4, int input_plane, int kernel_plane,
                   int output_plane, ConvParameter *conv_param);

int DeConvInt8(const int8_t *input, const int8_t *weight, int32_t *output, FullconnectionParameter *fc_param,
               ConvParameter *conv_param);

int DeConvPostInt8(const int32_t *src, const int32_t *bias, int32_t *tmp, int8_t *out, int oc8,
                   ConvParameter *conv_param);

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_DECONV_H_