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

#include "ps/common/common.h"
#include "ps/server/addr_storage.h"
#include "ps/server/train_engine.h"

namespace mindspore {
namespace ps {
class ModelStorage {
 public:
  static ModelStorage &GetInstance() {
    static ModelStorage instance;
    return instance;
  }
  void Init();
  bool StoreModelByIterNum(size_t iter) {
    if (iter_to_model_.count(iter) != 0) {
      MS_LOG(WARNING) << "Model for iteration " << iter << " is already stored";
      return false;
    }

    std::shared_ptr<AddrStorage> addr_storage;
    if (iter_to_model_.size() < model_max_cnt_) {
      addr_storage = GenNewModelMem();
      iter_to_model_[iter] = addr_storage;
      return true;
    }
    addr_storage = iter_to_model_.begin()->second;
    iter_to_model_.erase(iter_to_model_.begin());

    auto model = TrainEngine::GetInstance().GetModel();
    if (model.empty()) {
      MS_LOG(ERROR) << "Model feature map is empty.";
      return false;
    }
    for (auto weight : model) {
      std::string weight_name = weight.first;
      void *dst_addr = addr_storage->GetAllAddrs()[weight_name]->addr;
      size_t dst_size = addr_storage->GetAllAddrs()[weight_name]->size;
      void *src_addr = weight.second->addr;
      size_t src_size = weight.second->size;
      int ret = memcpy_s(dst_addr, dst_size, src_addr, src_size);
      if (ret != 0) {
        MS_LOG(ERROR) << "memcpy_s error, errorno(" << ret << ")";
        return false;
      }
    }

    iter_to_model_[iter] = addr_storage;
    return true;
  }
  std::map<size_t, std::shared_ptr<AddrStorage>> iter_to_model() { return iter_to_model_; }
  std::map<std::string, AddressPtr> GetModelByIterNum(size_t iter) {
    std::map<std::string, AddressPtr> model;
    if (iter_to_model_.count(iter) == 0) {
      MS_LOG(ERROR) << "Model for iteration " << iter << " is not stored.";
      return model;
    }
    std::map<std::string, AddressPtr> addrs = iter_to_model_[iter]->GetAllAddrs();
    for (auto weight : addrs) {
      model[weight.first] = weight.second;
    }
    return model;
  }

 private:
  ModelStorage() = default;
  ~ModelStorage() = default;
  ModelStorage(const ModelStorage &) = delete;
  ModelStorage &operator=(const ModelStorage &) = delete;
  std::shared_ptr<AddrStorage> GenNewModelMem() {
    auto model = TrainEngine::GetInstance().GetModel();
    if (model.empty()) {
      MS_LOG(EXCEPTION) << "Model feature map is empty";
      return nullptr;
    }

    auto addr_storage = std::make_shared<AddrStorage>();
    for (auto weight : model) {
      size_t size = weight.second->size;
      AddressPtr addr = addr_storage->GenNotWeightAddrPtr<char>(size);
      addr_storage->AddAddr(weight.first, addr);
      int ret = memcpy_s(addr->addr, size, weight.second->addr, size);
      if (ret != 0) {
        MS_LOG(ERROR) << "memcpy_s error, errorno(" << ret << ")";
        return nullptr;
      }
    }
    return addr_storage;
  }

  size_t model_max_cnt_;
  std::map<size_t, std::shared_ptr<AddrStorage>> iter_to_model_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_MODEL_STORAGE_H_