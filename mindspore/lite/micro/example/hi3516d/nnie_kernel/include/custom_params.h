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
#ifndef MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_CUSTOM_PARAMS_H_
#define MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_CUSTOM_PARAMS_H_

#define MAX_TENSOR_NAME_LEN 32
#define MAX_SHAPE_SIZE 8
#define MAX_STR_LEN 32
#define MAX_ATTR_NUM 8

typedef struct {
  void *data;
  int data_size;
  int shape[MAX_SHAPE_SIZE];
  int shape_size;
  char name[MAX_TENSOR_NAME_LEN];
  int data_type;
  int format;
} CustomTensor;

typedef struct {
  char type[MAX_STR_LEN];
  char attr_name[MAX_ATTR_NUM][MAX_STR_LEN];
  char attr_data[MAX_ATTR_NUM][MAX_STR_LEN];
  int attr_num;
} CustomParams;

#endif  // MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_CUSTOM_PARAMS_H_
