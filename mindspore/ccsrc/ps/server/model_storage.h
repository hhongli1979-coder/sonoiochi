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

#ifndef MINDSPORE_CCSRC_PS_SERVER_MODEL_STORAGE_H_
#define MINDSPORE_CCSRC_PS_SERVER_MODEL_STORAGE_H_

#include <map>
#include <memory>
#include <string>
#include "ps/common/common.h"
#include "ps/server/addr_storage.h"
#include "ps/server/train_engine.h"

namespace mindspore {
namespace ps {
constexpr size_t kInitIteration = 0;
class ModelStorage {
 public:
  static ModelStorage &GetInstance() {
    static ModelStorage instance;
    return instance;
  }
  void Init();
  bool StoreModelByIterNum(size_t iter);
  std::map<std::string, AddressPtr> GetModelByIterNum(size_t iter);
  std::map<size_t, std::shared_ptr<AddrStorage>> iter_to_model() const { return iter_to_model_; }
  size_t model_size() const { return model_size_; }

 private:
  ModelStorage() : model_max_cnt_(0), model_size_(0) {}
  ~ModelStorage() = default;
  ModelStorage(const ModelStorage &) = delete;
  ModelStorage &operator=(const ModelStorage &) = delete;

  std::shared_ptr<AddrStorage> GenNewModelMem();
  void CalculateModelSize();

  size_t model_max_cnt_;
  size_t model_size_;
  std::map<size_t, std::shared_ptr<AddrStorage>> iter_to_model_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_MODEL_STORAGE_H_
