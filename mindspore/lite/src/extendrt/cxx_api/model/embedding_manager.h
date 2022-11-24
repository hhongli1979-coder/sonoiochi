/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_CXX_API_MODEL_EMBEDDING_MANAGER_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_CXX_API_MODEL_EMBEDDING_MANAGER_H_
#include <memory>
#include <map>
#include <vector>
#include <string>

namespace mindspore {
using EmbeddingTable = std::map<int, const float *>;
using EmbeddingTablePtr = std::shared_ptr<EmbeddingTable>;
class EmbeddingManager {
 public:
  EmbeddingManager() = default;
  ~EmbeddingManager() = default;
  int UpdateTable(const std::string &embedding_name, void *key_data, void *value_data, void *status_data, int key_num,
                  int value_element_num);
  EmbeddingTablePtr GetTable(const std::string &embedding_name);

 private:
  std::map<std::string, EmbeddingTablePtr> embedding_table_;
  std::map<std::string, EmbeddingTablePtr> *embedding_table_ptr_ = &embedding_table_;
  std::vector<void *> tensors_data_;
};
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_CXX_API_MODEL_EMBEDDING_MANAGER_H_
