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

#include <float.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "csrc/op_common.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"
#include "operator/cpu/common/op_func_comm.h"
#ifdef ENABLE_FLOAT16
#include <arm_neon.h>
#include <omp.h>
#else
#include "common_c/utils.h"
#endif

namespace mindspore {
namespace predict_c {

int InverseQuantization(const Tensor *srcTensor, Tensor *dstTensor) {
  MS_ASSERT(srcTensor != nullptr);
  MS_ASSERT(dstTensor != nullptr);
  if (srcTensor->GetDims() != dstTensor->GetDims()) {
    MS_LOGE("srcTensor and dstTensor should have same shapeSize");
    return RET_ERROR;
  }
  size_t srcShapeSize = srcTensor->GetElementSize();
  auto srcDataType = srcTensor->GetDataType();
  auto dstDataType = dstTensor->GetDataType();
  auto srcData = srcTensor->GetData();
  auto dstData = dstTensor->GetData();
  MS_ASSERT(srcData != nullptr);
  MS_ASSERT(dstData != nullptr);
  auto quantArgs = srcTensor->GetQuantParams();

  if (srcDataType == DataType_DT_UINT8) {
    if (dstDataType == DataType_DT_FLOAT) {
      return InverseQuantizationInLine(static_cast<uint8_t *>(srcData), static_cast<float *>(dstData), srcShapeSize,
                                       quantArgs);
#ifdef ENABLE_FLOAT16
    } else if (dstDataType == DataType_DT_FLOAT16) {
      return InverseQuantizationInLine(static_cast<uint8_t *>(srcData), static_cast<float16_t *>(dstData), srcShapeSize,
                                       quantArgs);
#endif
    }
  } else if (srcDataType == DataType_DT_INT32) {
    if (dstDataType == DataType_DT_FLOAT) {
      return InverseQuantizationInLine(static_cast<int32_t *>(srcData), static_cast<float *>(dstData), srcShapeSize,
                                       quantArgs);
#ifdef ENABLE_FLOAT16
    } else if (dstDataType == DataType_DT_FLOAT16) {
      return InverseQuantization(static_cast<int32_t *>(srcData), static_cast<float16_t *>(dstData), srcShapeSize,
                                 quantArgs);
#endif
    }
  } else if (srcDataType == DataType_DT_INT8) {
    if (dstDataType == DataType_DT_FLOAT) {
      return InverseQuantizationInLine(static_cast<int8_t *>(srcData), static_cast<float *>(dstData), srcShapeSize,
                                       quantArgs);
#ifdef ENABLE_FLOAT16
    } else if (dstDataType == DataType_DT_FLOAT16) {
      return InverseQuantizationInLine(static_cast<int8_t *>(srcData), static_cast<float16_t *>(dstData), srcShapeSize,
                                       quantArgs);
#endif
    }
  } else {
    MS_LOGE("Unsupported type, srcDataType %d, dstDataType %d", srcDataType, dstDataType);
    return RET_ERROR;
  }
  return RET_OK;
}

Vector<size_t> ComputeStrides(const Vector<int64_t> &shape){
  Vector<size_t> strides(shape.size());
  strides[0] = shape[0];
  for(size_t i = 1; i < shape.size(); i++){
    strides[i] = strides[i-1]*shape[i];
  }
  return strides;
}

// only support float
int InverseQuantization(Tensor *tensor) {
  auto tmpTensor = new Tensor(*tensor);
  tmpTensor->SetDataType(DataType_DT_FLOAT);

  auto ret = tmpTensor->MallocData();
  if (ret != RET_OK) {
    return ret;
  }
  InverseQuantization(tensor, tmpTensor);

  memcpy(tensor->GetData(), tmpTensor->GetData(), tensor->GetDataSize());
  delete tmpTensor;
  return RET_OK;
}

int Quantization(const Tensor *srcTensor, Tensor *dstTensor) {
  MS_ASSERT(srcTensor != nullptr);
  MS_ASSERT(dstTensor != nullptr);
  if (srcTensor->GetDims() != dstTensor->GetDims()) {
    MS_LOGE("srcTensor and dstTensor should have same shapeSize");
    return RET_ERROR;
  }
  size_t srcShapeSize = srcTensor->GetElementSize();
  auto srcDataType = srcTensor->GetDataType();
  auto dstDataType = dstTensor->GetDataType();
  auto srcData = srcTensor->GetData();
  auto dstData = dstTensor->GetData();
  MS_ASSERT(srcData != nullptr);
  MS_ASSERT(dstData != nullptr);
  auto quantArgs = srcTensor->GetQuantParams();

  if (srcDataType == DataType_DT_FLOAT) {
    if (dstDataType == DataType_DT_UINT8) {
      return Quantization(static_cast<float *>(srcData), static_cast<uint8_t *>(dstData), srcShapeSize, quantArgs);
#ifdef ENABLE_FLOAT16
    } else if (dstDataType == DataType_DT_FLOAT16) {
      return Quantization(static_cast<float16_t *>(srcData), static_cast<uint8_t *>(dstData), srcShapeSize, quantArgs);
#endif
    }
  } else {
    MS_LOGE("Unsupported type, srcDataType %d, dstDataType %d", srcDataType, dstDataType);
    return RET_ERROR;
  }
  return RET_OK;
}

void Float32ToFloat16(void *srcdata, void *dstdata, size_t datanum) {
#ifdef ENABLE_FLOAT16
  Astype(static_cast<float *>(srcdata), static_cast<float16_t *>(dstdata), datanum);
#else
  Float32ToShort(static_cast<float *>(srcdata), static_cast<int16_t *>(dstdata), datanum);
#endif
}

void Float16ToFloat32(void *srcdata, void *dstdata, const size_t datanum) {
#ifdef ENABLE_FLOAT16
  Astype(static_cast<float16_t *>(srcdata), static_cast<float *>(dstdata), datanum);
#else
  ShortToFloat32(static_cast<int16_t *>(srcdata), static_cast<float *>(dstdata), datanum);
#endif
}

int Astype(const Tensor &src, Tensor *dst) {
  size_t srcDataNum = src.GetElementSize();
  size_t dstDataNum = dst->GetElementSize();
  if (srcDataNum != dstDataNum) {
    return RET_ERROR;
  }
  auto srcDataType = src.GetDataType();
  auto dstDataType = dst->GetDataType();
  auto srcdata = src.GetData();
  auto dstdata = dst->GetData();
  if (dstdata == nullptr) {
    auto ret = dst->MallocData();
    if (ret != RET_OK) {
      MS_LOGE("astype failed, srcDataType %d, dstDataType %d", srcDataType, dstDataType);
      return ret;
    }
    dstdata = dst->GetData();
  }
  if (srcDataType == DataType_DT_FLOAT && dstDataType == DataType_DT_FLOAT16) {
    Float32ToFloat16(srcdata, dstdata, srcDataNum);
  } else if (srcDataType == DataType_DT_FLOAT16 && dstDataType == DataType_DT_FLOAT) {
    Float16ToFloat32(srcdata, dstdata, srcDataNum);
  } else {
    MS_LOGE("astype failed, srcDataType %d, dstDataType %d", srcDataType, dstDataType);
    return RET_ERROR;
  }

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
