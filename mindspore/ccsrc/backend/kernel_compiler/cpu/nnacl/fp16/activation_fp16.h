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
#ifndef MINDSPORE_NNACL_FP16_ACTIVATION_FP16_H_
#define MINDSPORE_NNACL_FP16_ACTIVATION_FP16_H_

#include <math.h>
#include "nnacl/op_base.h"
#include "nnacl/intrinsics/ms_simd_instructions_fp16.h"
#include "nnacl/int8/fixed_point.h"
#include "nnacl/fp32/activation_fp32.h"

#ifdef __cplusplus
extern "C" {
#endif
int ReluFp16(const float16_t *src, float16_t *dst, int length);
int Relu6Fp16(const float16_t *src, float16_t *dst, int length);
int SigmoidFp16(const float16_t *src, float16_t *dst, int length);
int TanhFp16(const float16_t *src, float16_t *dst, int length);
int HSwishFp16(const float16_t *src, float16_t *dst, int length);
int HSigmoidFp16(const float16_t *src, float16_t *dst, int length);
int SwishFp16(const float16_t *src, float16_t *dst, int length);

int ReluFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int Relu6Fp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int LReluFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int SigmoidFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int TanhFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int HSwishFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int HSigmoidFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int SwishFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int HardTanhFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int GeluFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int SoftplusFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
int EluFp16WithParam(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_NNACL_FP16_ACTIVATION_FP16_H_
