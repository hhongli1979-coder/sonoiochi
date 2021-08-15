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

#include <vector>

#include "minddata/dataset/text/vectors.h"
#include "minddata/dataset/text/fasttext.h"

namespace mindspore {
namespace dataset {
Vectors::Vectors(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_ms, int max_vectors) {
  TensorPtr unknown_init = nullptr;
  if (unknown_ms != nullptr) {
    Tensor::CreateFromMSTensor(*unknown_ms, &unknown_init);
  }
  try {
    if (max_vectors <= 0) throw "Division by zero condition!";
    VectorsOp::BuildFromFile(&(this->vectorsop), file_path, unknown_init, max_vectors);
  } catch (const char *msg) {
    std::cerr << msg << std::endl;
    exit(1);
  }
}
mindspore::MSTensor Vectors::Lookup(const std::vector<std::string> &tokens, bool lower_case_backup) {
  std::vector<std::string> temp_tokens = tokens;
  if (lower_case_backup) {
    for (auto iter = temp_tokens.begin(); iter != temp_tokens.end(); iter++) {
      transform(iter->begin(), iter->end(), iter->begin(), ::tolower);
    }
  }
  TensorPtr tensor = this->vectorsop->Lookup(temp_tokens);
  auto t = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(tensor));
  return t;
}
mindspore::MSTensor Vectors::Lookup(const std::string &token, bool lower_case_backup) {
  std::vector<std::string> tokens = {token};
  return Vectors::Lookup(tokens, lower_case_backup);
}
FastText::FastText(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init, int max_vectors)
    : Vectors(file_path, unknown_init, max_vectors) {}

}  // namespace dataset
}  // namespace mindspore
