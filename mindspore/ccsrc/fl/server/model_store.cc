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

#include "fl/server/model_store.h"
#include <map>
#include <string>
#include <memory>
#include "fl/server/executor.h"

namespace mindspore {
namespace fl {
namespace server {
void ModelStore::Initialize(uint32_t rank_id, uint32_t max_count) {
  if (!Executor::GetInstance().initialized()) {
    MS_LOG(EXCEPTION) << "Server's executor must be initialized before model storage.";
    return;
  }
  rank_id_ = rank_id;
  total_weight_size_ = Executor::GetInstance().total_weight_size();
  weight_file_path_ = "/home/twc/fl_projects/twc-1.6/mindspore/tests/st/fl/cross_device_vae_dev/weight_persist.file";
  if (!ps::core::CommUtil::IsFileExists(weight_file_path_)) {
    MS_LOG(WARNING) << "The weight file path:" << weight_file_path_ << " is not exist.";

    if (ps::core::CommUtil::CreateDirectory(weight_file_path_)) {
      MS_LOG(INFO) << "Create Directory :" << weight_file_path_ << " success.";
    }
    initial_model_ = AssignNewModelMemory();
  } else {
    initial_model_ = ReadWeight();
  }

  max_model_count_ = max_count;
  iteration_to_model_[kInitIterationNum] = initial_model_;
  model_size_ = ComputeModelSize();
}

void ModelStore::StoreModelByIterNum(size_t iteration, const std::map<std::string, AddressPtr> &new_model) {
  std::unique_lock<std::mutex> lock(model_mtx_);
  if (iteration_to_model_.count(iteration) != 0) {
    MS_LOG(WARNING) << "Model for iteration " << iteration << " is already stored";
    return;
  }
  if (new_model.empty()) {
    MS_LOG(ERROR) << "Model feature map is empty.";
    return;
  }

  std::shared_ptr<MemoryRegister> memory_register = nullptr;
  if (iteration_to_model_.size() < max_model_count_) {
    // If iteration_to_model_.size() is not max_model_count_, need to assign new memory for the model.
    memory_register = AssignNewModelMemory();
    MS_ERROR_IF_NULL_WO_RET_VAL(memory_register);
    iteration_to_model_[iteration] = memory_register;
  } else {
    // If iteration_to_model_ size is already max_model_count_, we need to replace earliest model with the newest model.
    memory_register = iteration_to_model_.begin()->second;
    MS_ERROR_IF_NULL_WO_RET_VAL(memory_register);
    (void)iteration_to_model_.erase(iteration_to_model_.begin());
  }

  // Copy new model data to the the stored model.
  auto &stored_model = memory_register->addresses();
  for (const auto &weight : new_model) {
    const std::string &weight_name = weight.first;
    if (stored_model.count(weight_name) == 0) {
      MS_LOG(ERROR) << "The stored model has no weight " << weight_name;
      continue;
    }

    MS_ERROR_IF_NULL_WO_RET_VAL(stored_model[weight_name]);
    MS_ERROR_IF_NULL_WO_RET_VAL(stored_model[weight_name]->addr);
    MS_ERROR_IF_NULL_WO_RET_VAL(weight.second);
    MS_ERROR_IF_NULL_WO_RET_VAL(weight.second->addr);
    void *dst_addr = stored_model[weight_name]->addr;
    size_t dst_size = stored_model[weight_name]->size;
    void *src_addr = weight.second->addr;
    size_t src_size = weight.second->size;
    int ret = memcpy_s(dst_addr, dst_size, src_addr, src_size);
    if (ret != 0) {
      MS_LOG(ERROR) << "memcpy_s error, errorno(" << ret << ")";
      return;
    }
  }
  iteration_to_model_[iteration] = memory_register;
  SaveWeight(new_model);
  return;
}

std::map<std::string, AddressPtr> ModelStore::GetModelByIterNum(size_t iteration) {
  std::unique_lock<std::mutex> lock(model_mtx_);
  std::map<std::string, AddressPtr> model = {};
  if (iteration_to_model_.count(iteration) == 0) {
    MS_LOG(WARNING) << "Model for iteration " << iteration << " is not stored. Return latest model";
    return model;
  }
  model = iteration_to_model_[iteration]->addresses();
  return model;
}

void ModelStore::Reset() {
  std::unique_lock<std::mutex> lock(model_mtx_);
  initial_model_ = iteration_to_model_.rbegin()->second;
  iteration_to_model_.clear();
  iteration_to_model_[kInitIterationNum] = initial_model_;
}

const std::map<size_t, std::shared_ptr<MemoryRegister>> &ModelStore::iteration_to_model() {
  std::unique_lock<std::mutex> lock(model_mtx_);
  return iteration_to_model_;
}

size_t ModelStore::model_size() const { return model_size_; }

std::shared_ptr<MemoryRegister> ModelStore::AssignNewModelMemory() {
  std::map<std::string, AddressPtr> model = Executor::GetInstance().GetModel();
  if (model.empty()) {
    MS_LOG(WARNING) << "Model feature map is empty.";
    return std::make_shared<MemoryRegister>();
  }

  // Assign new memory for the model.
  std::shared_ptr<MemoryRegister> memory_register = std::make_shared<MemoryRegister>();
  MS_ERROR_IF_NULL_W_RET_VAL(memory_register, nullptr);
  for (const auto &weight : model) {
    const std::string weight_name = weight.first;
    size_t weight_size = weight.second->size;
    auto weight_data = std::make_unique<char[]>(weight_size);
    MS_ERROR_IF_NULL_W_RET_VAL(weight_data, nullptr);
    MS_ERROR_IF_NULL_W_RET_VAL(weight.second, nullptr);
    MS_ERROR_IF_NULL_W_RET_VAL(weight.second->addr, nullptr);

    auto src_data_size = weight_size;
    auto dst_data_size = weight_size;
    int ret = memcpy_s(weight_data.get(), dst_data_size, weight.second->addr, src_data_size);
    if (ret != 0) {
      MS_LOG(ERROR) << "memcpy_s error, errorno(" << ret << ")";
      return nullptr;
    }
    memory_register->RegisterArray(weight_name, &weight_data, weight_size);
  }
  return memory_register;
}

size_t ModelStore::ComputeModelSize() {
  std::unique_lock<std::mutex> lock(model_mtx_);
  if (iteration_to_model_.empty()) {
    MS_LOG(EXCEPTION) << "Calculating model size failed: model for iteration 0 is not stored yet. ";
    return 0;
  }

  const auto &model = iteration_to_model_[kInitIterationNum];
  MS_EXCEPTION_IF_NULL(model);
  size_t model_size = std::accumulate(model->addresses().begin(), model->addresses().end(), static_cast<size_t>(0),
                                      [](size_t s, const auto &weight) { return s + weight.second->size; });
  MS_LOG(INFO) << "Model size in byte is " << model_size;
  return model_size;
}

void ModelStore::SaveWeight(const std::map<std::string, AddressPtr> &model) {
  if (rank_id_ != kLeaderServerRank) {
    MS_LOG(INFO) << "Only leader server will save the weight";
    return;
  }
  ofs_.open(weight_file_path_, std::ios::out | std::ios::ate);
  MS_LOG(INFO) << "111111";
  for (const auto &weight : model) {
    std::string weight_fullname = weight.first;
    size_t weight_data_size = weight.second->size / sizeof(float);
    float *weight_data = reinterpret_cast<float *>(weight.second->addr);

    if (!ofs_.good() || !ofs_.is_open()) {
      MS_LOG(WARNING) << "Can't save weight to weight file " << weight_file_path_
                      << ". This file path is invalid or does not exit.";
      return;
    }
    MS_LOG(INFO) << "2222222";
    ofs_ << weight_fullname << ' ';
    ofs_ << weight_data_size << ' ';

    for (size_t i = 0; i < weight_data_size; i++) {
      ofs_ << *(weight_data + i) << ' ';
    }
    MS_LOG(INFO) << "333333";
    ofs_ << std::endl;
  }
  MS_LOG(INFO) << "Save weight to file path " << weight_file_path_ << " successs";
  ofs_.close();
}

std::shared_ptr<MemoryRegister> ModelStore::ReadWeight() {
  ifs_.open(weight_file_path_, std::ios::in);
  if (!ifs_.good() || !ifs_.is_open()) {
    MS_LOG(WARNING) << "Can't open weight file " << weight_file_path_;
    return std::make_shared<MemoryRegister>();
  }

  std::shared_ptr<MemoryRegister> memory_register = std::make_shared<MemoryRegister>();

  // std::map<std::string, std::vector<float>> weight_data_map;
  for (size_t i = 0; i < total_weight_size_; i++) {
    std::string weight_name;
    size_t weight_data_size;

    ifs_ >> weight_name;
    ifs_ >> weight_data_size;
    std::cout << "weight_name----" << weight_name << std::endl;
    std::cout << "weight_data_size---" << weight_data_size << std::endl;

    float weight_data[weight_data_size];
    for (size_t i = 0; i < weight_data_size; i++) {
      float val;
      ifs_ >> val;
      weight_data[i] = val;
      std::cout << "val----" << val << std::endl;
    }
    size_t byte_size = weight_data_size * sizeof(float);
    char weight_data_chars[byte_size];
    floatArr2Chars(weight_data, weight_data_size, weight_data_chars);
    auto weight_data_bytes = std::make_unique<char[]>(byte_size);

    int ret = memcpy_s(weight_data_bytes.get(), byte_size, weight_data_chars, byte_size);
    if (ret != 0) {
      MS_LOG(ERROR) << "memcpy_s error, errorno(" << ret << ")";
      return nullptr;
    }
    memory_register->RegisterArray(weight_name, &weight_data_bytes, byte_size);
  }

  MS_LOG(INFO) << "Read weight from file path " << weight_file_path_ << " successs";
  ifs_.close();

  return memory_register;
}
}  // namespace server
}  // namespace fl
}  // namespace mindspore
