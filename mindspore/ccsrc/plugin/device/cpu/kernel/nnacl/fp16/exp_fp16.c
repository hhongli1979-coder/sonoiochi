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
#include "nnacl/fp16/exp_fp16.h"
#include <math.h>
#include <string.h>
#include "nnacl/errorcode.h"

void ExpFp16(const float16_t *src, float16_t *dst, int num) {
  int i = 0;
  for (; i < num; ++i) {
    single_exp_fp16(src[i], dst + i);
  }
}

int ExpFusionFp16(const void *src_data, void *dst_data, const ExpParameter *param, int task_id) {
  NNACL_CHECK_ZERO_RETURN_ERR(param->op_parameter_.thread_num_);
  const float16_t *src = (const float16_t *)src_data;
  float16_t *dst = (float16_t *)dst_data;
  int stride = UP_DIV(param->element_num_, param->op_parameter_.thread_num_);
  int start = stride * task_id;
  int end = MSMIN(param->element_num_, start + stride);
  int num = end - start;

  if (param->scale_ == 1) {
    ExpFp16(src + start, dst + start, num);
  } else {
    int i = 0;
    for (; i < num; ++i) {
      single_exp_fp16(src[i] * param->in_scale_, dst + i);
    }
  }
  if (param->out_scale_ != 1) {
    int i = 0;
    for (; i < num; ++i) {
      single_exp_fp16(src[i], dst + i);
      dst[i] *= param->out_scale_;
    }
  }
  return NNACL_OK;
}
