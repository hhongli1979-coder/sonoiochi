/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_NNACL_FP32_GRAD_BATCH_NORM_H_
#define MINDSPORE_LITE_NNACL_FP32_GRAD_BATCH_NORM_H_

#include "nnacl/op_base.h"

typedef struct BNGradParameter {
  OpParameter op_parameter_;
  float epsilon_;
  float momentum_;
} BNGradParameter;

#ifdef __cplusplus
extern "C" {
#endif
#define CLINE 4

void sumSpatialBatch(const float *in, int size, int ch, float *out);
void backwardX(const float *in, const float *dout, const float *scale, int size, int channels, float *mean,
               float *invar, float *xhat_sum, float *dxhat_sum, float *out);
void backwardScale(const float *x, const float *mean, const float *invar, const float *delta, int batch, int n,
                   int size, float *scale_updates);
void var2Invar(float *save_var, int size, float eps);
float backwardScaleCh(const float *x, const float *delta, float mean, float invar, int size, int channels, int ch);
float sumSpatialBatchCh(const float *in, int size, int channles, int ch);
void backwardXCh(const float *in, const float *dout, float scale, int size, int channels, int ch, float mean,
                 float invar, float *out);
void sumSpatialBatchChLine(const float *in, int size, int channels, int id, float *out);
void backwardScaleChLine(const float *x, const float *delta, float *mean, float *invar, int size, int channels, int id,
                         float *dscale);
void backwardXChLine(const float *in, const float *dout, const float *scale, int size, int channels, int id,
                     const float *mean, const float *invar, float *out);
void backwardAll(const float *in, const float *yt, const float *mean, const float *invar, const float *scale, int size,
                 int ch, float *dxhat_sum, float *dxhathat_sum, float *dbias, float *dscale, float *dx);
#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_LITE_NNACL_FP32_GRAD_BATCH_NORM_H_
