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

#include <fstream>
#include "session/inference_common.h"

namespace mindspore::inference {
char *ReadFile(const char *file, size_t *size) {
  if (file == nullptr) {
    MS_LOG(ERROR) << "file is nullptr";
    return nullptr;
  }
  MS_ASSERT(size != nullptr);
  std::string realPath = file;//RealPath(file);
  std::ifstream ifs(realPath);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << realPath << " is not exist";
    return nullptr;
  }

  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << realPath << " open failed";
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    MS_LOG(ERROR) << "malloc buf failed, file: " << realPath;
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

std::vector<std::shared_ptr<tensor::MSTensor>> TransformBaseRefToMSTensor(const BaseRef &base_ref) {
  std::vector<std::shared_ptr<tensor::MSTensor>> msTensors;
  if (utils::isa<VectorRef>(base_ref)) {
    auto ref_list = utils::cast<VectorRef>(base_ref);
    for (size_t i = 0; i < ref_list.size(); ++i) {
      if (utils::isa<tensor::TensorPtr>(ref_list[i])) {
        auto tensor_ptr = utils::cast<tensor::TensorPtr>(ref_list[i]);
        MS_EXCEPTION_IF_NULL(tensor_ptr);
        msTensors.emplace_back(std::make_shared<tensor::MSTensor>(tensor_ptr));
      } else {
        MS_LOG(EXCEPTION) << "The output is not a tensor!";
      }
    }

  } else if (utils::isa<tensor::TensorPtr>(base_ref)) {
    auto tensor_ptr = utils::cast<tensor::TensorPtr>(base_ref);
    MS_EXCEPTION_IF_NULL(tensor_ptr);
    msTensors.emplace_back(std::make_shared<tensor::MSTensor>(tensor_ptr));
  } else {
    MS_LOG(EXCEPTION) << "The output is not a base ref list or a tensor!";
  }
  return msTensors;
}

MultiTensor TransformVectorRefToMultiTensor(const VectorRef &vector_ref) {
  MultiTensor multiTensor;
  for (size_t i = 0; i < vector_ref.size(); ++i) {
    auto tensors = TransformBaseRefToMSTensor(vector_ref[i]);
    multiTensor.emplace_back(tensors);
  }
  return multiTensor;
}
}
