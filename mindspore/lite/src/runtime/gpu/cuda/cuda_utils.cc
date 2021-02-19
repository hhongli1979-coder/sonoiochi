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
#include <map>
#include <vector>
#include "NvInfer.h"
#include "dtype/type_id.h"
#include "src/runtime/gpu/cuda/cuda_utils.h"

namespace mindspore::lite::cuda {
nvinfer1::DataType GetCudaTypeByMsType(mindspore::TypeId ms_type) {
  static const std::map<mindspore::TypeId, nvinfer1::DataType> MS_DTYPE2CUDA_DTYPE = {
    {mindspore::TypeId::kNumberTypeFloat32, nvinfer1::DataType::kFLOAT},
    {mindspore::TypeId::kNumberTypeFloat16, nvinfer1::DataType::kHALF},
    {mindspore::TypeId::kNumberTypeInt8, nvinfer1::DataType::kINT8},
    {mindspore::TypeId::kNumberTypeInt32, nvinfer1::DataType::kINT32}};
  auto iter = MS_DTYPE2CUDA_DTYPE.find(ms_type);
  if (iter == MS_DTYPE2CUDA_DTYPE.end()) {
    return static_cast<nvinfer1::DataType>(-1);
  }
  return iter->second;
}

nvinfer1::Dims GetCudaDimsByMsShape(const std::vector<int> &shape) {
  if (shape.size() == 2) {
    return nvinfer1::Dims2(shape[0], shape[1]);
  }
  if (shape.size() == 3) {
    return nvinfer1::Dims3(shape[0], shape[1], shape[2]);
  }
  if (shape.size() == 4) {
    return nvinfer1::Dims4(shape[0], shape[1], shape[2], shape[3]);
  }
  return nvinfer1::Dims();
}
}  // namespace mindspore::lite::cuda
