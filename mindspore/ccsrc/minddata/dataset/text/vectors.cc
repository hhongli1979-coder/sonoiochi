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

#include "minddata/dataset/text/vectors.h"

#include <limits>

#include "utils/file_utils.h"

namespace mindspore {
namespace dataset {
Vectors::Vectors(int dim, TensorPtr unknown_init, std::unordered_map<std::string, std::vector<double>> stovec) {
  dim_ = dim;
  unknown_init_ = unknown_init;
  stovec_ = std::move(stovec);
}

Status Vectors::CheckDefaultTensor(std::shared_ptr<mindspore::MSTensor> unknown_init, int dim, TensorPtr *res_tensor) {
  if (unknown_init != nullptr) {
    TensorPtr tensor_temp;
    RETURN_IF_NOT_OK(Tensor::CreateFromMSTensor(*unknown_init, &tensor_temp));
    dsize_t unknown_init_dim = tensor_temp->shape()[0];
    if (unknown_init_dim != (dsize_t)dim) {
      RETURN_STATUS_UNEXPECTED("The count of `unknown_init`'s element is different with word vector. ");
    }
    *res_tensor = tensor_temp;
  } else {
    std::vector<double> vec_temp(dim, 0);
    RETURN_IF_NOT_OK(Tensor::CreateFromVector(vec_temp, res_tensor));
  }
  return Status::OK();
}

Status Vectors::InferShape(const std::string &file_path, int max_vectors, const char &delimiter, int *real_lines_counts,
                           int *real_header_lines_counts, int *real_vec_dim) {
  int header_lines_counts = 0, lines_counts = 0, vec_dim = -1;
  std::vector<std::string> str_vec;
  std::string line, word;
  std::ifstream file_in;
  file_in.open(file_path, std::ios::in);
  if (!file_in) {
    RETURN_STATUS_UNEXPECTED("Fail to read the file.");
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
      // The number of rows and dimensions can be obtained directly from the information header.
      if (str_vec.size() == 2) {
        header_lines_counts++;
        continue;
      } else {
        vec_dim = word_counts - 1;
        lines_counts++;
      }
    } else {
      lines_counts++;
    }
  }
  if (lines_counts == 0) {
    RETURN_STATUS_UNEXPECTED("File is empty.");
  }

  *real_lines_counts = std::min(max_vectors, lines_counts);  // Determine the true rows.
  *real_header_lines_counts = header_lines_counts;
  *real_vec_dim = vec_dim;
  return Status::OK();
}

Status Vectors::BuildFromFile(std::shared_ptr<Vectors> *vectors, const std::string &file_path,
                              std::shared_ptr<mindspore::MSTensor> unknown_init, int max_vectors) {
  std::string delimiter_str = " ";
  // Validate parameters.
  auto real = FileUtils::GetRealPath(common::SafeCStr(file_path));
  if (!real.has_value()) {
    RETURN_STATUS_UNEXPECTED("Get real path failed, path:" + file_path);
  }
  if (max_vectors <= 0) {
    RETURN_STATUS_UNEXPECTED("The value of max_Vectors cannot be less than zero.");
  }

  TensorPtr unk_tensor;
  auto realpath = real.value().c_str();
  const char delimiter = delimiter_str.at(0);
  int real_lines_counts = -1, header_lines_counts = -1, vec_dim = -1;
  CHECK_FAIL_RETURN_UNEXPECTED(
    InferShape(realpath, max_vectors, delimiter, &real_lines_counts, &header_lines_counts, &vec_dim) == Status::OK(),
    "The count of `unknown_init`'s element is different with word vector.");
  CHECK_FAIL_RETURN_UNEXPECTED(CheckDefaultTensor(unknown_init, vec_dim, &unk_tensor) == Status::OK(),
                               "Fail to read the file, the file does not exist or the file is empty.");

  // Fetch number.
  std::fstream file_in;
  file_in.open(realpath, std::ios::in);
  int header = header_lines_counts;
  while (header_lines_counts > 0) {
    file_in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    header_lines_counts--;
  }
  std::string line_str, token, vec_temp;
  std::vector<double> vector_temp;
  std::unordered_map<std::string, std::vector<double>> stovec;
  for (int line = header; line < (header + real_lines_counts); line++) {
    std::getline(file_in, line_str);
    std::istringstream ss(line_str);
    getline(ss, token, ' ');
    vector_temp.clear();
    int dim = 0;
    while (ss >> vec_temp) {
      dim++;
      vector_temp.push_back(atof(vec_temp.c_str()));
    }
    if (dim == 1) {
      RETURN_STATUS_UNEXPECTED("The token is 1-dimensional.");
    } else if (dim != vec_dim) {
      RETURN_STATUS_UNEXPECTED("Not all vectors have the same number of dimensions.");
    }

    auto token_index = stovec.find(token);
    if (token_index == stovec.end()) {
      stovec[token] = vector_temp;
    }
  }
  *vectors = std::make_shared<Vectors>(vec_dim, unk_tensor, std::move(stovec));
  return Status::OK();
}

Status RebuildTensor(const TensorPtr tensor_ptr, std::vector<double> *init, int dim) {
  std::vector<dsize_t> temp = {0};
  double o = 0;
  for (int i = 0; i < dim; i++, temp[0]++) {
    RETURN_IF_NOT_OK(tensor_ptr->GetItemAt(&o, temp));
    init->push_back(o);
  }
  return Status::OK();
}

Status Vectors::LookupOp(const std::vector<std::string> tokens, TensorPtr *tensor_ptr) {
  std::vector<double> unknown_init_vec;
  CHECK_FAIL_RETURN_UNEXPECTED(RebuildTensor(this->unknown_init_, &unknown_init_vec, this->dim_) == Status::OK(),
                               "Fail to rebuild Tensor.");
  std::vector<double> vector_temp;
  for (auto str_temp = tokens.begin(); str_temp != tokens.end(); str_temp++) {
    auto str_index = this->stovec_.find(*str_temp);
    if (str_index == this->stovec_.end()) {
      vector_temp.insert(vector_temp.end(), unknown_init_vec.begin(), unknown_init_vec.end());
    } else {
      vector_temp.insert(vector_temp.end(), this->stovec_[*str_temp].begin(), this->stovec_[*str_temp].end());
    }
  }
  if (vector_temp.size() == (unsigned)this->dim_) {
    RETURN_IF_NOT_OK(Tensor::CreateFromVector(vector_temp, tensor_ptr));
    return Status::OK();
  }
  RETURN_IF_NOT_OK(
    Tensor::CreateFromVector(vector_temp, TensorShape{(dsize_t)tokens.size(), (dsize_t)this->dim_}, tensor_ptr));
  return Status::OK();
}

mindspore::MSTensor Vectors::Lookup(const std::vector<std::string> &tokens, bool lower_case_backup) {
  std::vector<std::string> temp_tokens = tokens;
  if (lower_case_backup) {
    for (auto iter = temp_tokens.begin(); iter != temp_tokens.end(); iter++) {
      transform(iter->begin(), iter->end(), iter->begin(), ::tolower);
    }
  }
  TensorPtr tensor;
  this->LookupOp(temp_tokens, &tensor);
  mindspore::MSTensor t = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(tensor));
  return t;
}

#ifdef ENABLE_PYTHON
Status Vectors::BuildFromFilePy(const std::string &file_path,
                                std::unordered_map<std::string, std::vector<double>> *real_result, int max_vectors,
                                const std::string &delimiter_str) {
  // Validate parameters.
  auto real = FileUtils::GetRealPath(common::SafeCStr(file_path));
  if (!real.has_value()) {
    RETURN_STATUS_UNEXPECTED("Get real path failed, path:" + file_path);
  }
  auto realpath = real.value().c_str();
  const char delimiter = delimiter_str.at(0);
  int real_lines_counts = -1, header_lines_counts = -1, vec_dim = -1;
  CHECK_FAIL_RETURN_UNEXPECTED(
    InferShape(realpath, max_vectors, delimiter, &real_lines_counts, &header_lines_counts, &vec_dim) == Status::OK(),
    "The count of `unknown_init`'s element is different with word vector.");
  // Fetch number.
  std::fstream file_in;
  file_in.open(realpath, std::ios::in);
  int header = header_lines_counts;
  while (header_lines_counts > 0) {  // ignore the info header.
    file_in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    header_lines_counts--;
  }
  std::string line_str, token, vec_temp;
  std::vector<double> vector_temp;
  std::unordered_map<std::string, std::vector<double>> result;
  for (int line = header; line < (header + real_lines_counts); line++) {
    std::getline(file_in, line_str);
    std::istringstream ss(line_str);
    getline(ss, token, ' ');
    vector_temp.clear();
    int dim = 0;
    while (ss >> vec_temp) {
      dim++;
      vector_temp.push_back(atof(vec_temp.c_str()));
    }
    if (dim == 1) {
      RETURN_STATUS_UNEXPECTED("The token is 1-dimensional.");
    } else if (dim != vec_dim) {
      RETURN_STATUS_UNEXPECTED("Not all vectors have the same number of dimensions.");
    }
    auto token_index = result.find(token);
    if (token_index == result.end()) {
      result[token] = vector_temp;
    }
    *real_result = result;
  }
  return Status::OK();
}

std::vector<double> Vectors::LookupPy(std::unordered_map<std::string, std::vector<double>> tensor_dict,
                                      const std::vector<std::string> &tokens, std::vector<double> unknown_init) {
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
