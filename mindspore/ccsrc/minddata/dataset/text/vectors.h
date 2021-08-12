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
#include "minddata/dataset/text/vectorsop.h"
#include "minddata/dataset/include/dataset/iterator.h"

#ifdef ENABLE_PYTHON
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#endif

namespace mindspore {
namespace dataset {
///
class Vectors {
 protected:
  std::shared_ptr<VectorsOp> vectorsop;
  Status vector_status;

 public:
  /// \brief Build vectors from reading a Pre-train word vectors, max_vectors shuold be more than 0
  /// \param[in] Word vector file path
  /// \param[in] by default, initialize out-of-vocabulary word vectors to zero vectors(Default: nullptr).
  /// \param[in] this can be used to limit the number of pre-trained vectors loaded.  (Default: None)
  Vectors(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr,
          int max_vectors = INT_MAX);

  /// \Lookup the vectors of a list of tokens, if word doesn't exist in vectors, return default_vector
  /// \param[in] a list of tokens to look up
  /// \param[in] Whether to look up the token in the lower case (Default: false).
  /// \return  embedding vectors of tokens
  mindspore::MSTensor Lookup(const std::vector<std::string> &tokens, bool lower_case_backup = false);

  /// \Lookup the vectors of a word, if word doesn't exist in vectors, return default_vector
  /// \param[in] a word to look up
  /// \param[in] Whether to look up the token in the lower case (Default: false).
  /// \return  embedding vectors of tokens
  mindspore::MSTensor Lookup(const std::string &token, bool lower_case_backup = false);

  // destructor
  ~Vectors() = default;

  /// \return  vectorsop
  std::shared_ptr<VectorsOp> GetOp() { return this->vectorsop; }

  /// \return  Status
  Status GetStatus() { return this->vector_status; }
};
<<<<<<< HEAD
class FastText: public Vectors{
 public:
  /// \brief Build fasttext vectors from reading a Pre-train word vectors, max_vectors shuold be more than 0
  /// \param[in] Word vector file path
  /// \param[in] by default, initialize out-of-vocabulary word vectors to zero vectors(Default: nullptr).
  /// \param[in] this can be used to limit the number of pre-trained vectors loaded.  (Default: None)
  FastText(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr,
           int max_vectors = INT_MAX);
  ~FastText() = default;
};
=======
>>>>>>> 2e2b3b55dd ([fix] [assistant] [I3ZSQM] add new data operator Vectors)

}  // namespace dataset
}  // namespace mindspore
