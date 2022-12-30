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
#include <string>
#include <memory>
#include "extendrt/cxx_api/model/embedding_manager.h"
#include "include/errorcode.h"
#include "mindspore/core/utils/log_adapter.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

constexpr int kModified = 1;
constexpr int kErased = 2;

namespace mindspore {
EmbeddingTablePtr EmbeddingManager::GetTable(const std::string &embedding_name) {
  auto iter_ebd = embedding_table_ptr_->find(embedding_name);
  if (embedding_table_ptr_->empty() || iter_ebd == embedding_table_ptr_->end()) {
    MS_LOG(INFO) << "table is empty or not found, add new: " << embedding_name;
    EmbeddingTable new_table;
    auto new_table_ptr = std::make_shared<EmbeddingTable>(new_table);
    if (new_table_ptr == nullptr) {
      MS_LOG(ERROR) << "create new EmbeddingTable failed";
      return nullptr;
    }
    embedding_table_ptr_->insert({embedding_name, new_table_ptr});
  } else {
    MS_LOG(INFO) << "Table exists: " << embedding_name;
  }
  return embedding_table_ptr_->at(embedding_name);
}

int EmbeddingManager::UpdateTable(const std::string &embedding_name, void *key_data, void *value_data,
                                  void *status_data, int key_num, int value_element_num) {
  if (key_data == nullptr) {
    MS_LOG(ERROR) << "key_data ptr is null";
    return RET_ERROR;
  }
  if (value_data == nullptr) {
    MS_LOG(ERROR) << "value_data ptr is null";
    return RET_ERROR;
  }
  if (status_data == nullptr) {
    MS_LOG(ERROR) << "status_data ptr is null";
    return RET_ERROR;
  }
  auto value_size = value_element_num * sizeof(float);
  auto value_ebd = malloc(value_size);
  if (value_ebd == nullptr) {
    MS_LOG(ERROR) << "malloc embedding value memory failed";
    return RET_ERROR;
  }
  memcpy(value_ebd, value_data, value_size);
  tensors_data_.push_back(value_ebd);  // value memory should NOT managed by infer session, todo release mem for Erase
  auto key = static_cast<const int *>(key_data);
  auto value = static_cast<float *>(value_ebd);
  auto status = static_cast<const int *>(status_data);
  auto table = GetTable(embedding_name);
  if (table == nullptr) {
    MS_LOG(ERROR) << "GetTable ptr is null, name: " << embedding_name;
    return RET_ERROR;
  }
  auto each_value_num = value_element_num / key_num;

  for (int i = 0; i < key_num; i++) {
    auto iter = table->find(key[i]);
    if (status[i] == kModified) {
      if (iter == table->end()) {
        table->insert({key[i], value});
      } else {
        iter->second = value;
      }
    } else if (status[i] == kErased) {
      if (iter == table->end()) {
        MS_LOG(INFO) << "key not found, value not erased: " << key[i];
      } else {
        table->erase(key[i]);
      }
    } else {
      MS_LOG(INFO) << "unrecognised operation: " << status[i] << ", table not update";
    }
    value += each_value_num;  // value of next key
  }
  return RET_OK;
}
}  // namespace mindspore
