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

#include "minddata/dataset/text/vectorsop.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/include/dataset/iterator.h"
#include "debug/common.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <condition_variable>
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <utility>

#ifdef ENABLE_PYTHON
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#endif


namespace mindspore {
namespace dataset {

class Vectors{
  protected:
    std::shared_ptr<VectorsOp> vectorsop;
  public:
    Vectors(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr,
          int max_vectors = INT_MAX);
    mindspore::MSTensor Lookup(std::vector<std::string>&tokens, bool lower_case_backup = false);
    mindspore::MSTensor Lookup(std::string &token, bool lower_case_backup = false);
    ~Vectors() = default;
    std::shared_ptr<VectorsOp> GetOp() { return this->vectorsop; }
};

class Glove: public Vectors{
  public:
    Glove(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr,
        int max_vectors = INT_MAX);
   	~Glove() = default;
};	

class CharNGram: public Vectors{
  public:
    CharNGram(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr,
            int max_vectors = INT_MAX);
    mindspore::MSTensor Lookup(std::vector<std::string>&tokens, bool lower_case_backup = false);
    mindspore::MSTensor Lookup(std::string &token, bool lower_case_backup = false);
    ~CharNGram() = default;

    std::vector<double> add(std::vector<double> &a, std::shared_ptr<mindspore::MSTensor> b);
    std::vector<double> mean(std::vector<double> &sum, int &num_vectors);
    std::vector<double> transfrom(std::shared_ptr<mindspore::MSTensor> x);
    bool compare(std::shared_ptr<mindspore::MSTensor> a, std::shared_ptr<mindspore::MSTensor> b);
};

class FastText: public Vectors{
  public:
    FastText(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init = nullptr,
           int max_vectors = INT_MAX);
    ~FastText() = default;
};

} // namespace dataset
} // namespace mindspore
