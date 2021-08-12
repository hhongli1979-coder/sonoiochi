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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORS_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORS_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "debug/common.h"
#include "minddata/dataset/core/tensor.h"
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
/// \brief Build Vectors from reading a Pre-train word vectors.
class Vectors {
 public:
  /// \brief Build Vectors from reading a Pre-train word vectors, max_vectors shuold be more than 0.
  /// \param[out] vectors Already declared vectors which will be defined in this function.
  /// \param[in] file_path Word vector file path.
  /// \param[in] unknown_init Initialize out-of-vocabulary word vectors to zero vectors (Default = nullptr).
  /// \param[in] max_vectors This can be used to limit the number of pre-trained vectors loaded (Default = INT_MAX).
  static Status BuildFromFile(std::shared_ptr<Vectors> *vectors, const std::string &file_path,
                              std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr, int max_vectors = INT_MAX);

  /// \brief Lookup the vectors of a list of tokens, if word doesn't exist in vectors, return default_vector.
  /// \param[in] tokens A list of tokens to look up.
  /// \param[in] lower_case_backup Whether to look up the token in the lower case (Default = false).
  /// \return The tensor corresponding to the found tokens list.
  mindspore::MSTensor Lookup(const std::vector<std::string> &tokens, bool lower_case_backup = false);

#ifdef ENABLE_PYTHON
  /// \brief Build Vectors from a Pre-train word vectors, max_vectors shuold be more than 0.
  /// \param[in] file_path Word vector file path.
  /// \param[out] result Return a map, tokens are the key and Vectors are the value.
  /// \param[in] max_vectors This can be used to limit the number of pre-trained vectors loaded (Default = INT_MAX).
  /// \param[in] delimiter_str Delimiters for handling pre-trained files (Default = " ").
  static Status BuildFromFilePy(const std::string &file_path,
                                std::unordered_map<std::string, std::vector<double>> *result, int max_vectors = INT_MAX,
                                const std::string &delimiter_str = " ");

  /// \brief Lookup the vectors of a word according to the given dict.
  /// \param[in] tensor_dict Look up the token according to the dict.
  /// \param[in] tokens A list of tokens to look up.
  /// \param[in] unknown_init Initialize out-of-vocabulary word vectors to zero vectors.
  static std::vector<double> LookupPy(std::unordered_map<std::string, std::vector<double>> tensor_dict,
                                      const std::vector<std::string> &tokens, std::vector<double> unknown_init);
#endif

  /// \brief Return a read-only vectors.
  /// \param[in] dim Columns count of tensor.
  /// \param[in] unknown_init Initialize out-of-vocabulary word vectors to zero vectors.
  /// \param[in] stovec A map between string and tensor.
  Vectors(int dim, TensorPtr unknown_init, std::unordered_map<std::string, std::vector<double>> stovec);

  // Constructor.
  Vectors() = default;

  // Destructor.
  ~Vectors() = default;

 protected:
  /// \brief The dimension of tokens's vectors.
  int dim_;
  /// \brief The map from tokens to vectors.
  std::unordered_map<std::string, std::vector<double>> stovec_;
  /// \brief Initialize out-of-vocabulary word vectors to zero vectors.
  TensorPtr unknown_init_;

  /// \brief Check and construct unknown_init.
  /// \param[in] unknown_init Initialize out-of-vocabulary word vectors to zero vectors.
  /// \param[in] dim The dimensionality of the word vector.
  /// \param[out] res_tensor Construct a default or custom unknown_init.
  static Status CheckDefaultTensor(std::shared_ptr<mindspore::MSTensor> unknown_init, int dim, TensorPtr *res_tensor);

  /// \brief Infer the shape of the pre-trained word vector file.
  /// \param[in] file_path Path to pre-trained word vector file.
  /// \param[in] max_vectors Maximum number of pre-trained word vectors to read.
  /// \param[in] delimiter The separator between the vector elements.
  /// \param[out] real_lines_counts The real number of lines in the pre-training file.
  /// \param[out] real_header_lines_counts The file header of the pre-training file.
  /// \param[out] real_vec_dim The true dimensionality of the vectors in the pre-training file.
  static Status InferShape(const std::string &file_path, int max_vectors, const char &delimiter, int *real_lines_counts,
                           int *real_header_lines_counts, int *real_vec_dim);

 private:
  /// \brief Lookup the vectors of a list of tokens.
  /// \param[in] tokens A list of tokens to look up.
  /// \param[out] tensor_ptr Tensor corresponding to tokens.
  Status LookupOp(const std::vector<std::string> tokens, TensorPtr *tensor_ptr);
};

}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_TEXT_VECTORS_H_
