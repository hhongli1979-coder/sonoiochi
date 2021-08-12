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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORSB_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORSB_H_

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "minddata/dataset/util/status.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/include/dataset/iterator.h"

#ifdef ENABLE_PYTHON
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#endif

namespace mindspore {
namespace dataset {
  typedef std::unordered_map<std::string, TensorPtr> StrMapTensorPtr;

class VectorsOp{
  private:
    TensorPtr unknown_init;
    int rows = 0, dim = 0;
  public:
    StrMapTensorPtr stovec;
    explicit VectorsOp(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr,
                       int max_vectors = INT_MAX);
    ~VectorsOp() = default;
    TensorPtr Lookup(const std::vector<std::string> tokens);
    static Status BuildFromFile(const std::string &file_path, int max_vectors, StrMapTensorPtr &stovec, const char &delimiter_str, int *dim_for_zero);
};
} // namespace dataset
} // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORS_H_