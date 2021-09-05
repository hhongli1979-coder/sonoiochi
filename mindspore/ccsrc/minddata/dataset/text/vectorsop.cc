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
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>
<<<<<<< HEAD
=======
<<<<<<< HEAD
#include <tuple>
#include <limits>

#include "minddata/dataset/text/vectorsop.h"
#include "debug/common.h"
=======
>>>>>>> 2e2b3b55dd ([fix] [assistant] [I3ZSQM] add new data operator Vectors)
>>>>>>> c35281a491dbc18c8cc57e1dbdbc4859ab9b444a

#include "debug/common.h"
#include "minddata/dataset/text/vectorsop.h"

namespace mindspore {
namespace dataset {

VectorsOp::VectorsOp(StrMapVector stovec, int dim, TensorPtr unknown_init) {
  stovec_ = stovec;
  dim_ = dim;
  unknown_init_ = unknown_init;
}

std::tuple<int, int, int> InferShape(const std::string &file_path, int max_vectors, const char &delimiter) {
  int header_lines_counts = 0, lines_counts = 0, vec_dim = -1;
  int real_lines_counts;
  std::vector<std::string> str_vec;
  std::string line, word;
  std::ifstream file_in;
  file_in.open(file_path, std::ios::in);
  if (!file_in) {
    throw "Error: Fail to read the file:";
  }
  while (std::getline(file_in, line)) {
    str_vec.clear();
    if (vec_dim == -1) {
      int word_counts = 0;
      std::istringstream ss(line);
      while (std::getline(ss, word, delimiter)) {
        str_vec.push_back(word);
        word_counts++;
      }
      // The number of rows and dimensions can be obtained directly from the information header
      if (str_vec.size() <= 2) {
        header_lines_counts++;
        lines_counts = std::stoi(str_vec[0].c_str());
        vec_dim = (int64_t)std::stoi(str_vec[1].c_str());
        real_lines_counts = std::min(max_vectors, lines_counts);
        return std::make_tuple(real_lines_counts, header_lines_counts, vec_dim);
      } else {
        vec_dim = word_counts - 1;
        lines_counts++;
      }
    } else {
      lines_counts++;
    }
  }
  if (lines_counts == 0) {
    std::string error_file_empty = "File `" + file_path + "` is empty.";
    throw error_file_empty;
  }
  real_lines_counts = std::min(max_vectors, lines_counts);  // determine the true rows
  return std::make_tuple(real_lines_counts, header_lines_counts, vec_dim);
}

TensorPtr CheckDefualtTensor(TensorPtr unknown_init, int dim) {
  TensorPtr res_tensor;
  if (unknown_init != nullptr) {
    dsize_t unknown_init_dim = unknown_init->shape()[0];
    if (unknown_init_dim != (dsize_t)dim) {
      throw "Error: The count of `unknown_init`'s element is different with word vector. ";
    }
    res_tensor = unknown_init;
  } else {
    std::vector<double> vec_temp(dim, 0);
    Tensor::CreateFromVector(vec_temp, &(res_tensor));
  }
  return res_tensor;
}

Status VectorsOp::BuildFromFile(std::shared_ptr<VectorsOp> *vectors, const std::string &file_path,
                                TensorPtr unknown_init, int max_vectors, std::string delimiter_str) {
  // Validate parameters
  auto real = Common::GetRealPath(file_path);
  if (!real.has_value()) {
    std::cerr << "Error:Get real path failed, path:" << file_path << std::endl;
    RETURN_STATUS_UNEXPECTED("Get real path failed, path:" + file_path);
  }
  if (max_vectors <= 0) {
    std::cerr << "Error:The value of max_Vectors cannot be less than zero." << std::endl;
    RETURN_STATUS_UNEXPECTED("The value of max_Vectors cannot be less than zero");
  }
  if (delimiter_str.size() != 1) {
    std::cerr << "Error:Only string delimiters of size 1 are supported." << std::endl;
    RETURN_STATUS_UNEXPECTED("Only string delimiters of size 1 are supported.");
  }

  auto realpath = real.value().c_str();
  const char delimiter = delimiter_str.at(0);
  std::cerr << "[INFO] You are reading in `" << realpath << "`" << std::endl;
  int real_lines_counts = -1, header_lines_counts = -1, vec_dim = -1;
  try {
    std::tie(real_lines_counts, header_lines_counts, vec_dim) = InferShape(realpath, max_vectors, delimiter);
  } catch (const char *msg) {
    std::cerr << msg << realpath << std::endl;
    RETURN_STATUS_UNEXPECTED("Error: Fail to read the file.");
  }
  TensorPtr res_unknown_init;
  try {
    res_unknown_init = CheckDefualtTensor(unknown_init, vec_dim);
  } catch (const char *msg) {
    std::cerr << msg;
    std::cout << "Word vector has " << std::to_string(vec_dim) << " elements."
              << "unknown_init has " << std::to_string(unknown_init->shape()[0]) << " elements.";
    RETURN_STATUS_UNEXPECTED("Error: The count of `unknown_init`'s element is different with word vector.");
  }
  if (real_lines_counts < max_vectors) {
    std::cerr << "[INFO] `max_vectors` will be modified to " << real_lines_counts << std::endl;
  }
  // fetch number
  std::fstream file_in;
  file_in.open(realpath, std::ios::in);
  int header = header_lines_counts;
  while (header_lines_counts > 0) {  // ignore the info header
    file_in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    header_lines_counts--;
  }
  std::string line_str, token, vec_temp;
  std::vector<double> vector_temp;
  StrMapVector stovec;
  for (int line = header; line < (header + real_lines_counts); line++) {
    std::getline(file_in, line_str);
    std::istringstream ss(line_str);
    getline(ss, token, ' ');
    vector_temp.clear();
    for (int dim = 0; dim < vec_dim; dim++) {
      ss >> vec_temp;
      vector_temp.push_back(atof(vec_temp.c_str()));
    }
    auto token_index = stovec.find(token);
    if (token_index == stovec.end()) {
      stovec[token] = vector_temp;
    }
  }
  *vectors = std::make_shared<VectorsOp>(std::move(stovec), std::move(vec_dim), res_unknown_init);
  return Status::OK();
}

void RebuildTensor(const TensorPtr tensor_ptr, std::vector<double> *init, int dim) {
  std::vector<dsize_t> temp = {0};
  double o = 0;
  for (int i = 0; i < dim; i++, temp[0]++) {
    tensor_ptr->GetItemAt(&o, temp);
    init->push_back(o);
  }
}

TensorPtr VectorsOp::Lookup(const std::vector<std::string> tokens) {
  std::vector<double> unknown_init_vec;
  RebuildTensor(this->unknown_init_, &unknown_init_vec, this->dim_);
  TensorPtr tensor_ptr;
  std::vector<double> vector_temp;
  for (auto str_temp = tokens.begin(); str_temp != tokens.end(); str_temp++) {
    auto str_index = this->stovec_.find(*str_temp);
    if (str_index == this->stovec_.end()) {
      vector_temp.insert(vector_temp.end(), unknown_init_vec.begin(), unknown_init_vec.end());
    } else {
      vector_temp.insert(vector_temp.end(), this->stovec_[*str_temp].begin(), this->stovec_[*str_temp].end());
<<<<<<< HEAD
    }
=======
<<<<<<< HEAD
=======
    }
>>>>>>> 2e2b3b55dd ([fix] [assistant] [I3ZSQM] add new data operator Vectors)
>>>>>>> c35281a491dbc18c8cc57e1dbdbc4859ab9b444a
  }
  Tensor::CreateFromVector(vector_temp, TensorShape{(dsize_t)tokens.size(), (dsize_t)this->dim_}, &tensor_ptr);
  return tensor_ptr;
}

std::shared_ptr<mindspore::MSTensor> VectorsOp::GetUnknownInit() {
  auto t = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(this->unknown_init_));
  std::shared_ptr<mindspore::MSTensor> res = std::make_shared<mindspore::MSTensor>(t);
  return res;
}

#ifdef ENABLE_PYTHON
StrMapVector VectorsOp::BuildFromFilePy(const std::string &file_path, int max_vectors,
                                        const std::string &delimiter_str) {
  // Validate parameters
  auto real = Common::GetRealPath(file_path);
  if (!real.has_value()) {
    std::cerr << "Error:Get real path failed, path:" << file_path << std::endl;
    throw("Get real path failed, path:" + file_path);
  }
  auto realpath = real.value().c_str();
  const char delimiter = delimiter_str.at(0);
  std::cerr << "[INFO] You are reading in `" << realpath << "`" << std::endl;
  int real_lines_counts = -1, header_lines_counts = -1, vec_dim = -1;
  std::tie(real_lines_counts, header_lines_counts, vec_dim) = InferShape(realpath, max_vectors, delimiter);
  if (real_lines_counts < max_vectors) {
    std::cerr << "[INFO] `max_vectors` will be modified to " << real_lines_counts << std::endl;
  }
  // fetch number
  std::fstream file_in;
  file_in.open(realpath, std::ios::in);
  int header = header_lines_counts;
  while (header_lines_counts > 0) {  // ignore the info header
    file_in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    header_lines_counts--;
  }
  std::string line_str, token, vec_temp;
  std::vector<double> vector_temp;
  StrMapVector result;
  for (int line = header; line < (header + real_lines_counts); line++) {
    std::getline(file_in, line_str);
    std::istringstream ss(line_str);
    getline(ss, token, ' ');
    vector_temp.clear();
    for (int dim = 0; dim < vec_dim; dim++) {
      ss >> vec_temp;
      vector_temp.push_back(atof(vec_temp.c_str()));
    }
    auto token_index = result.find(token);
    if (token_index == result.end()) {
      result[token] = vector_temp;
    }
    }
  return result;
}

std::vector<double> VectorsOp::LookupPy(StrMapVector tensor_dict, const std::vector<std::string> &tokens,
                                        std::vector<double> unknown_init) {
  std::vector<double> res;
  for (std::string token : tokens) {
    auto temp_index = tensor_dict.find(token);
    if (temp_index != tensor_dict.end()) {
      std::vector<double> temp_vec = tensor_dict[token];
      res.insert(res.end(), temp_vec.begin(), temp_vec.end());
    } else {
      res.insert(res.end(), unknown_init.begin(), unknown_init.end());
    }
  }
  return res;
}
#endif

}  // namespace dataset
}  // namespace mindspore