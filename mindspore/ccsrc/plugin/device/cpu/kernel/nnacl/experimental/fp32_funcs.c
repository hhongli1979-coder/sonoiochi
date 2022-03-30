/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "nnacl/experimental/fp32_funcs.h"
#include <float.h>
#include "nnacl/op_base.h"

void GetPostParameters(ActType act, float *post_param) {
#define POST_PARAM_SLOPE 0
#define POST_PARAM_OFFSET 1
#define POST_PARAM_MIN 2
#define POST_PARAM_MAX 3
#define RELU6_VALUE 6.0f
#define RELU_VALUE 0.0f

  post_param[POST_PARAM_SLOPE] = 1.0f;
  post_param[POST_PARAM_OFFSET] = 1.0f;
  post_param[POST_PARAM_MIN] = -FLT_MAX;
  post_param[POST_PARAM_MAX] = FLT_MAX;

  if (act == ActType_Relu) {
    post_param[POST_PARAM_MIN] = RELU_VALUE;
  }
  if (act == ActType_Relu6) {
    post_param[POST_PARAM_MIN] = RELU_VALUE;
    post_param[POST_PARAM_MAX] = RELU6_VALUE;
  }
  return;
}

void InitBaseMMFp32TileCount(int *row_tile, int *deep_tile, int *col_tile) {
  *row_tile = C16NUM;
  *deep_tile = 1;
  *col_tile = C4NUM;
}

void InitFp32Funcs(CoreFuncs *funcs_) {
  funcs_->pack = C4NUM;
  funcs_->byte = sizeof(float);
  funcs_->InitMatmulTileCount = InitBaseMMFp32TileCount;
}
