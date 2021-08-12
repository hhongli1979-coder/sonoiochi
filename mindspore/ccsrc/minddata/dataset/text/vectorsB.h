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

#include <string>
#include <memory>
#include <unordered_map>
#include <vector>

#include "minddata/dataset/util/status.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"

// #ifdef ENABLE_PYTHON
// #include "pybind11/pybind11.h"
// #include "pybind11/stl.h"
// #endif

namespace mindspore {
namespace dataset {
typedef std::vector<std::string> StringList;
typedef std::unordered_map<std::string, Tensor> VectorsMap;
typedef std::unordered_map<std::string, int64_t> IndexMap;

class VectorsOp {
 private:
  int64_t max_vectors;
  IndexMap stoi;
  VectorsMap stovec;
  Tensor vectors;
  Tensor unknown_init;

 public:
  explicit VectorsOp(const std::string &file_path, std::function<MSTensorVec(MSTensorVec)> unknown_init = nullptr,
                   int64_t max_init);
  size_t Len();
  IndexMap GetStoi();
  ~VectorsOp() = default;

 protected:
  Status BuildVectorsFromFile(const std::vector<std::string> &file_path, int64_t &max_init, const std::string delimiter_str,
                            const int64_t num_cpus, IndexMap &stoi, Tensor &vectors);
 static std::vector<Tensor> GetVectors(const StringList &tokens);
 Tensor GetTensorFrom(const std::string token);
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORS_H_