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
#ifndef MINDSPORE_NNACL_FP32_ACTIVATION_H_
#define MINDSPORE_NNACL_FP32_ACTIVATION_H_

#include <math.h>
#include "nnacl/op_base.h"
#include "nnacl/int8/fixed_point.h"

typedef struct ActivationParameter {
  OpParameter op_parameter_;
  int type_;
  float alpha_;
  float min_val_;
  float max_val_;
  bool approximate_;
} ActivationParameter;

#ifdef __cplusplus
extern "C" {
#endif
int Fp32Relu(const float *src, int length, float *dst);
int Int32Relu(const int32_t *src, int length, int32_t *dst);
int Fp32Relu6(const float *src, int length, float *dst);
int Sigmoid(const float *src, int length, float *dst);
int Tanh(const float *src, int length, float *dst);
int HSigmoid(const float *src, int length, float *dst);
int Swish(const float *src, int length, float *dst);
int HSwish(const float *src, int length, float *dst);
int Softplus(const float *src, int length, float *dst);

int ReluWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int Int32ReluWithParam(const int32_t *src, int length, int32_t *dst, ActivationParameter *param);
int Relu6WithParam(const float *src, int length, float *dst, ActivationParameter *param);
int LReluWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int SigmoidWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int TanhWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int HSigmoidWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int SwishWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int HSwishWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int HardTanhWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int GeluWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int SoftplusWithParam(const float *src, int length, float *dst, ActivationParameter *param);
int EluWithParam(const float *src, int length, float *dst, ActivationParameter *param);

float TanhOpt(float src);
#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_NNACL_FP32_ACTIVATION_H_
