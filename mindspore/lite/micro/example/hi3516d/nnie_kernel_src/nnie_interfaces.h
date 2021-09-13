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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_MICRO_H_
#define MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_MICRO_H_

#define MAX_TENSOR_NUM 16

#include "nnie_common.h"

typedef struct {
  int load_model_;
  int roi_used_;
  char *model_buf_;
  int buf_size_;
  NnieRunCfg cfg_;
} NnieHandle;

typedef struct {
  void *data_[MAX_TENSOR_NUM];
  char *name_[MAX_TENSOR_NUM];
  int *shape_[MAX_TENSOR_NUM];
  int shape_len_[MAX_TENSOR_NUM];
  NnieDataType dtype_[MAX_TENSOR_NUM];
  int size_;
} NnieTensors;

#ifdef __cplusplus
extern "C" {
#endif
int NnieInit(NnieHandle *h, NnieTensors *inputs);
int NnieFillData(NnieHandle *h, NnieTensors *inputs);
int NnieRun(NnieHandle *h, NnieTensors *outputs);
void NnieClose(NnieHandle *h);
#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_MICRO_H_