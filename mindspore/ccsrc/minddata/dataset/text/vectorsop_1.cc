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
#include "debug/common.h"

#include <algorithm>
#include <atomic>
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

namespace mindspore {
namespace dataset {
VectorsOp::VectorsOp(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init, int max_vectors) {
  std::cerr << "[INFO] Start initialization " << std::endl;
  VectorsOp::BuildFromFile(file_path, max_vectors, this->stovec, '\n', &(this->dim));
  std::cerr << "[INFO] BuildFromFile Finished " << std::endl;
  if (unknown_init != nullptr){
    TensorPtr init_temp;
    Tensor::CreateFromMSTensor(*unknown_init, &init_temp);
    this->unknown_init = init_temp;
  }
  else {
    std::vector<double> vec_temp(0, this->dim);
    Tensor::CreateFromVector(vec_temp, &(this->unknown_init));
  }
  std::cerr << "[INFO] initialization Finished " << std::endl;
}

std::tuple<int, int, int> InferShape(const std::string &file_path, int max_vectors, const char &delimiter) {
  int header_lines_counts = 0, lines_counts = 0, vec_dim = -1;
  int word_counts = 0, real_lines_counts = 0;
  std::vector<std::string> str_vec;
  std::string line, word;

  std::ifstream file_in;
  file_in.open(file_path, std::ios::in);
////////////////////////////////////////////////////////////////////////////////
  std::cerr << "[INFO] `InferShape: file_path`: " << file_path << std::endl;

  while (std::getline(file_in, line)) {
    str_vec.clear();
    word_counts = 0;
////////////////////////////////////////////////////////////////////////////////
    std::cerr << "[INFO] `InferShape: line`: " << line << std::endl;
    std::cerr << "[INFO] `InferShape: vec_dim`: " << vec_dim << std::endl;

    if (vec_dim == -1) { 
      std::istringstream ss(line);
      std::getline(ss, word, ' '); // delimiter
////////////////////////////////////////////////////////////////////////////////
      std::cerr << "[INFO] `InferShape: word`: " << word << std::endl;
      std::cerr << "[INFO] `InferShape: delimiter`: " << delimiter << std::endl;

      while (std::getline(ss, word, ' ')) {  // Assuming that the delimiters are all spaces
////////////////////////////////////////////////////////////////////////////////
        std::cerr << "[INFO] `InferShape: word`: " << word << std::endl;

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

      } else if (str_vec.size() > 2) {  
        vec_dim = word_counts;
        lines_counts++;
      }
    } else { 
      lines_counts++;
    }
  }
////////////////////////////////////////////////////////////////////////////////
  std::cerr << "[INFO] `InferShape: lines_counts`: " << lines_counts << std::endl;

  real_lines_counts = std::min(max_vectors, lines_counts);  // determine the true rows
  return std::make_tuple(real_lines_counts, header_lines_counts, vec_dim);
}

Status VectorsOp::BuildFromFile(const std::string &file_path, int max_vectors, StrMapTensorPtr &stovec,
                                const char &delimiter_str, int *dim_for_zero) {
  // CHECK_FAIL_RETURN_UNEXPECTED(delimiter_str.size() == 1, "Only string delimeters of size 1 are supported.");
  std::cerr << "[INFO] Reading file " << file_path << std::endl;
  // const char delimiter = delimiter_str.at(0);

  int real_lines_counts, header_lines_counts, vec_dim;
  std::tie(real_lines_counts, header_lines_counts, vec_dim) = InferShape(file_path, max_vectors, delimiter_str);

  // std::cerr << "[INFO] `real_line_counts`: " << real_lines_counts << std::endl;
  // std::cerr << "[INFO] `header_lines_counts`: " << header_lines_counts << std::endl;
  // std::cerr << "[INFO] `vec_dim`: " << vec_dim << std::endl;

  *dim_for_zero = vec_dim;
  if (real_lines_counts < max_vectors) {
    std::cerr << "[INFO] `max_vectors` will be modified to " << real_lines_counts << std::endl;
  }
////////////////////////////////////////////////////////////////////////////////
  std::cerr << "[INFO] `max_vectors`: " << max_vectors << std::endl;

  // fetch number
  std::fstream file_in;
  file_in.open(file_path, std::ios::in);
  int header = header_lines_counts;

  while (header_lines_counts > 0) {  // ignore the info header
    file_in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    header_lines_counts--;
  }
////////////////////////////////////////////////////////////////////////////////
  std::cerr << "[INFO] `header_lines_counts`: " << header_lines_counts << std::endl;

  std::string line_str, token, vec_temp;
  std::vector<double> vector_temp;
  TensorPtr tensor_temp;
  for (int line = header; line < (header + real_lines_counts); line++) {
    // getline(file_in, token, '\n');
    std::getline(file_in, line_str);
    std::cerr << "[INFO] `line`: " << line_str << std::endl;
    std::istringstream ss(line_str);
    getline(ss, token, ' ');
    std::cerr << "[INFO] `token`: " << token << std::endl;
    vector_temp.clear();
    for (int dim = 0; dim < vec_dim; dim++) {
      ss >> vec_temp;
      vector_temp.push_back(atof(vec_temp.c_str()));
////////////////////////////////////////////////////////////////////////////////
      std::cerr << "[INFO] `vec_temp`: " << atof(vec_temp.c_str()) << std::endl;

    }
    Tensor::CreateFromVector(vector_temp, &tensor_temp);
    ////////////////////////////////////////////////////////////////////////////////
    std::cerr << "[INFO] `tensor_temp`: " << *tensor_temp << std::endl;

    auto token_index = stovec.find(token);
    if (token_index == stovec.end()) {
      stovec[token] = tensor_temp;
////////////////////////////////////////////////////////////////////////////////
      std::cerr << "[INFO] `token`: " << token << std::endl;
      std::cerr << "[INFO] `tensor_temp`: " << *tensor_temp << std::endl;
      std::cerr << "[INFO] `stovec[token]` is " << *(stovec[token]) << std::endl;
    }
  }
  return Status::OK();
}

TensorPtr VectorsOp::Lookup(const std::vector<std::string> tokens) {
  Tensor tensor_ptr;
  std::vector<TensorPtr> vector_temp;
////////////////////////////////////////////////////////////////////////////////
  std::cerr << "[INFO] It has run here! " << std::endl;

  for (auto str_temp = tokens.begin();
       str_temp != tokens.end();
       str_temp++) {
    
    auto str_index = this->stovec.find(*str_temp);
    ////////////////////////////////////////////////////////////////////////////////
    std::cerr << "[INFO] `word` is " << *str_temp << std::endl;
    std::cerr << "[INFO] `stovec_size` is " << this->stovec.size() << std::endl;
    std::cerr << "[INFO] `stovec[0]` is " << *(this->stovec["the"]) << std::endl;
    std::cerr << "[INFO] `stovec[1]` is " << *(this->stovec[","]) << std::endl;
    std::cerr << "[INFO] `stovec[2]` is " << *(this->stovec["."]) << std::endl;
    std::cerr << "[INFO] `stovec[3]` is " << *(this->stovec["of"]) << std::endl;
    
    std::cerr << "[INFO] `str_index` is " << str_index->first << std::endl;
    std::cerr << "[INFO] `str_index` is " << str_index->second << std::endl;
    std::cerr << "[INFO] `stovec.end()` is " << (this->stovec.end() == this->stovec.end()) << std::endl;
    std::cerr << "[INFO] `==` " << (str_index == this->stovec.end()) << std::endl;
    
    if (str_index == this->stovec.end()) {
      std::cerr << "[INFO] `token`: " << *str_temp << " is not in set." << std::endl;
      vector_temp.push_back(this->unknown_init);
    } else {
      std::cerr << "[INFO] `token`: " << *str_temp << " is in set." << std::endl;
      std::cerr << "[INFO] `stove[*str_temp]`: " << this->stovec[*str_temp] << std::endl;
      std::cerr << "[INFO] `stove[str_temp]`: " << *(this->stovec[*str_temp]) << std::endl;
      // std::cerr << "[INFO] `loc`: " << loc << std::endl;
      // std::cerr << "[INFO] `loc.type`: " << std::typeid(loc) << std::endl;
      vector_temp.push_back(*(this->stovec[*str_temp]));
    } 
    std::cerr << "[INFO] end if-else" << std::endl;
  }
  Tensor::CreateFromVector(vector_temp, &tensor_ptr);
  return tensor_ptr;
}

}  // namespace dataset
}  // namespace mindspore