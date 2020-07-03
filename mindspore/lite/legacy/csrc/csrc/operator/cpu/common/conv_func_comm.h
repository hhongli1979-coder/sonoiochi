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

#ifndef PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_CONV_FUNC_H_
#define PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_CONV_FUNC_H_

#include <stdio.h>
#include <stdint.h>
#include <algorithm>

#include "csrc/op_common.h"
#include "csrc/operator/cpu/common/op_float4.h"

namespace mindspore {
namespace predict_c {
#ifdef __cplusplus
extern "C" {
#endif

#ifdef __aarch64__
#define CONVOLUTION_TILED_NUMBER 14
#else
#define CONVOLUTION_TILED_NUMBER 8
#endif

void MSConvSlideWindowBorder(float* dst, const float* src, const float* weight, size_t src_depth_quad,
                             size_t src_depth_step, size_t fw, size_t fh, size_t weight_y_step, size_t weight_z_step,
                             size_t dilateW_step, size_t dilateH_step, float* alpha);
void MSConvSlideWindowMiddle(float* dst, const float* src, const float* weight, size_t width, size_t src_w_setup,
                             size_t src_depth_quad, size_t src_depth_step, size_t fw, size_t fh, size_t dilate_x_step,
                             size_t dilate_y_step, float* alpha);

void MSConvRunForUnitDepthWise(float* dst, const float* src, const float* weight, size_t fw, size_t fh,
                               size_t weight_y_step, size_t dilateW_step, size_t dilateH_step);
void MSConvRunForLineDepthwise(float* dst, const float* src, const float* weight, size_t width, size_t src_w_setup,
                               size_t fw, size_t fh, size_t dilateW_step, size_t dilateH_step, size_t height,
                               size_t srcHStep, size_t dstHStep);

void MSDeconvRunForUnitDepthWise(const float* dst, float* src, const float* weight, size_t fw, size_t fh,
                                 size_t weight_y_step, size_t dilateW_step, size_t dilateH_step);
void MSDeconvRunForLineDepthwise(const float* dst, float* src, const float* weight, size_t width, size_t src_w_setup,
                                 size_t fw, size_t fh, size_t dilateW_step, size_t dilateH_step);

void MSGemmFloatUnit_4(float* dst, const float* src, const float* weight, size_t src_depth_quad, size_t dst_step,
                       size_t dst_depth_quad, size_t weight_depth_offset);
void MSGemmFloatOne_4(float* dst, const float* src, const float* weight, size_t src_depth_quad, size_t dst_step,
                      size_t dst_depth_quad, size_t weight_depth_offset);
void MSGemmFloatCommon_4(float* dst, const float* src, const float* weight, size_t src_depth_quad, size_t dst_step,
                         size_t dst_depth_quad, size_t width, size_t weight_depth_offset);
void MSMatrixAdd(float* C, const float* A, const float* B, size_t widthC4, size_t cStride, size_t aStride,
                 size_t bStride, size_t height);
void MSMatrixSub(float* C, const float* A, const float* B, size_t widthC4, size_t cStride, size_t aStride,
                 size_t bStride, size_t height);
void MSMatrixMax(float* C, const float* A, const float* B, size_t widthC4, size_t cStride, size_t aStride,
                 size_t bStride, size_t height);
void MSMatrixProd(float* C, const float* A, const float* B, size_t widthC4, size_t cStride, size_t aStride,
                  size_t bStride, size_t height);

void MSMatrixAddCommon(float* C, const float* A, const float* B, size_t width, size_t cStride, size_t aStride,
                       size_t bStride, size_t height);
void MSMatrixSubCommon(float* C, const float* A, const float* B, size_t width, size_t cStride, size_t aStride,
                       size_t bStride, size_t height);
void MSMatrixMaxCommon(float* C, const float* A, const float* B, size_t width, size_t cStride, size_t aStride,
                       size_t bStride, size_t height);
void MSMatrixProdCommon(float* C, const float* A, const float* B, size_t width, size_t cStride, size_t aStride,
                        size_t bStride, size_t height);

#ifdef __cplusplus
}
#endif
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_CONV_FUNC_H_
