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

#ifndef MINDSPORE_CCSRC_CXX_API_GRAPH_MS_GPU_TRT_UTILS_H

#include <map>
#include <memory>
#include <algorithm>
#include "utils/log_adapter.h"
#include <NvInfer.h>

namespace mindspore::api::trt {
class TrtUtils {
 public:
  static TypeId GetMsDtype(const nvinfer1::DataType &trt_dtype) {
    static std::map<nvinfer1::DataType, TypeId> type_list = {{nvinfer1::DataType::kFLOAT, TypeId::kNumberTypeFloat32},
                                                             {nvinfer1::DataType::kHALF, TypeId::kNumberTypeFloat16},
                                                             {nvinfer1::DataType::kINT8, TypeId::kNumberTypeInt8},
                                                             {nvinfer1::DataType::kINT32, TypeId::kNumberTypeInt}};

    auto iter = type_list.find(trt_dtype);
    if (iter == type_list.end()) {
      MS_LOG(EXCEPTION) << "Invalid Tensor-RT dtype: " << trt_dtype;
    }

    return iter->second;
  }

  static ShapeVector GetMsShape(const nvinfer1::Dims &trt_dims) {
    ShapeVector shape;
    std::transform(trt_dims.d, trt_dims.d + trt_dims.nbDims, std::back_inserter(shape),
                   [](const uint32_t &value) { return static_cast<int64_t>(value); });
    return shape;
  }
};

template <typename T>
inline std::shared_ptr<T> Object(T *obj) {
  return std::shared_ptr<T>(obj, [](T *obj) {
    if (obj) obj->destroy();
  });
}
}  // namespace mindspore::api::trt

#endif  // MINDSPORE_CCSRC_CXX_API_GRAPH_MS_GPU_TRT_UTILS_H
