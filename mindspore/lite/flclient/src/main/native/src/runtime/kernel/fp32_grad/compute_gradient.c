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

#include <stdio.h>
#include "kernel/fp32_grad/compute_gradient.h"

int DataTypeSize(enum DataType type) {
  switch (type) {
    case DataType_DT_FLOAT:
      return sizeof(float);
    case DataType_DT_INT32:
      return sizeof(int32_t);
    case DataType_DT_INT8:
      return sizeof(int8_t);
    case DataType_DT_INT64:
      return sizeof(int64_t);
    case DataType_DT_UINT8:
      return sizeof(uint8_t);
    default:
      return 1;
  }
}

int SaveFeaturesToBuffer(FeatureParam *feature_params, int n, void *buffer) {
  if (feature_params == NULL) {
    MICRO_ERROR("feature params is NULL");
    return MICRO_NULL;
  }
  if (buffer == NULL) {
    MICRO_ERROR("buffer is NULL");
    return MICRO_NULL;
  }
  size_t offset = 0;
  for (int i = 0; i < n; ++i) {
    FeatureParam feature = feature_params[i];
    void *src = feature.data;
    size_t size = feature.elenums * DataTypeSize(feature.type);
    void *dst = buffer + offset;
    if (dst == NULL) {
      MICRO_ERROR("invalid buffer addr");
      return MICRO_NULL;
    }
    memcpy(dst, src, size);
    offset += size;
  }
  return MICRO_OK;
}

int ComputeTrainGradient(FeatureParam *feature_params, int n, void *buffer) {
  if (feature_params == NULL) {
    MICRO_ERROR("feature params is NULL");
    return MICRO_NULL;
  }
  if (buffer == NULL) {
    MICRO_ERROR("buffer is NULL");
    return MICRO_NULL;
  }
  // todo(y00514445), calculate mean gradient
  size_t offset = 0;
  for (int i = 0; i < n; ++i) {
    void *addr = buffer + offset;
    if (addr == NULL) {
      MICRO_ERROR("invalid buffer addr");
      return MICRO_NULL;
    }
    FeatureParam param = feature_params[i];
    switch (param.type) {
      case DataType_DT_FLOAT: {
        float *grad = addr;
        float *end = param.data;
        for (int j = 0; j < param.elenums; ++j) {
          grad[j] = end[j] - grad[j];
        }
        break;
      }
      case DataType_DT_INT32: {
        int32_t *grad = addr;
        int32_t *end = param.data;
        for (int j = 0; j < param.elenums; ++j) {
          grad[j] = end[j] - grad[j];
        }
        break;
      }
      default:
        MICRO_ERROR("unsupported data type");
        return MICRO_PARAM_INVALID;
    }
    offset += param.elenums * DataTypeSize(param.type);
  }
  return MICRO_OK;
}
