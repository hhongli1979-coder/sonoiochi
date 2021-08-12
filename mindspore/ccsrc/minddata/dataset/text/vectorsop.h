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
#include "pybind11/numpy.h"
#endif

namespace mindspore {
namespace dataset {
#ifdef ENABLE_PYTHON
namespace py = pybind11;
#endif
typedef std::unordered_map<std::string, std::vector<double>> StrMapVector;

class VectorsOp{
   private: 
    TensorPtr unknown_init_;
    int rows_ = 0, dim_ = 0;
    StrMapVector stovec_;
   public: 
    explicit VectorsOp(StrMapVector stovec, int dim, TensorPtr unknown_init = nullptr);
    VectorsOp() = default;
    ~VectorsOp() = default;
    TensorPtr Lookup(const std::vector<std::string> tokens);
    static Status BuildFromFile(std::shared_ptr<VectorsOp> *vectors, const std::string &file_path,
                                TensorPtr unknown_init = nullptr,int max_vectors = INT_MAX,
                                std::string delimiter_str = " ");
    std::shared_ptr<mindspore::MSTensor> GetUnknownInit();
    int getDim() { return dim_; }
#ifdef ENABLE_PYTHON
static StrMapVector BuildFromFilePy(const std::string &file_path, int max_vectors = INT_MAX,
                                    const std::string &delimiter_str = " ");
static std::vector<double> LookupPy(StrMapVector tensor_dict, const std::vector<std::string> &tokens,
                                    std::vector<double> unknown_init);
#endif
};

}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORS_H_
