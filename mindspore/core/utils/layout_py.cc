/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "utils/layout_py.h"
#include <algorithm>
#include <numeric>
#include "utils/log_adapter.h"

namespace mindspore {
namespace parallel {
LayoutPy::LayoutPy(const std::vector<DeviceDim> &device_matrix, const std::vector<std::string> &alias_name,
                   const std::vector<RankDim> rank_list) {
  if (device_matrix.empty()) {
    MS_LOG(EXCEPTION) << "The device matrix is empty in constructing LayoutPy.";
  }

  if (alias_name.empty()) {
    MS_LOG(EXCEPTION) << "The alias_name is empty in constructing LayoutPy.";
  }
  bool has_negative = std::any_of(device_matrix.begin(), device_matrix.end(), [](const auto &dim) { return dim <= 0; });
  if (has_negative) {
    MS_LOG(EXCEPTION) << "The element of device_matrix should not be a negative number.";
  }

  if (alias_name.size() != device_matrix.size()) {
    MS_LOG(EXCEPTION) << "The alias_name size is not equal to device_matrix size  in constructing LayoutPy.";
  }
  std::unordered_set<std::string> unqiue_alias(alias_name.begin(), alias_name.end());
  if (unqiue_alias.size() != alias_name.size()) {
    MS_LOG(EXCEPTION) << "Each element of alias_name should be different.";
  }
  bool has_empty_alias =
    std::any_of(alias_name.begin(), alias_name.end(), [](const auto &name) { return name.empty(); });
  if (has_empty_alias) {
    MS_LOG(EXCEPTION) << "The element of alias_name can not be empty stringi, because None means no sharding.";
  }
  std::string inner_key = "interleaved_parallel";
  bool has_inner_key =
    std::any_of(alias_name.begin(), alias_name.end(), [&inner_key](const auto &name) { return name == inner_key; });
  if (has_inner_key && alias_name.back() != inner_key) {
    MS_LOG(EXCEPTION)
      << "When alias_name contains `interleaved_parallel`, it should be at the last element of alias_name, which means "
      << "the virtual sharding.";
  }
  device_matrix_ = device_matrix;
  alias_name_ = alias_name;
  DeviceDim device_num = std::accumulate(device_matrix_.begin(), device_matrix_.end(), static_cast<DeviceDim>(1),
                                         std::multiplies<DeviceDim>());
  rank_list_.clear();
  rank_list_.reserve(device_num);
  DeviceDim cnt = 0;
  std::generate(rank_list_.begin(), rank_list_.end(), [&cnt]() { return cnt++; });
  tensor_map_.clear();
  if (!rank_list.empty()) {
    if (rank_list.size() != static_cast<size_t>(device_num)) {
      MS_LOG(EXCEPTION) << "The length of rank_list should be equal to the product of device_matrix, bug got "
                        << rank_list.size() << " and " << device_num;
    }
    rank_list_ = rank_list;
  }
}

LayoutPy::LayoutPy(const LayoutPy &other) {
  device_matrix_ = other.device_matrix_;
  alias_name_ = other.alias_name_;
  rank_list_ = other.rank_list_;
  tensor_map_ = other.tensor_map_;
}

LayoutPy &LayoutPy::operator=(const LayoutPy &other) {
  device_matrix_ = other.device_matrix_;
  alias_name_ = other.alias_name_;
  rank_list_ = other.rank_list_;
  tensor_map_ = other.tensor_map_;
  return *this;
}

std::shared_ptr<LayoutPy> LayoutPy::operator()(const std::vector<std::vector<std::string>> &alias) {
  tensor_map_.clear();
  std::vector<std::string> writed_map;
  constexpr TensorDim neg_one = -1;
  for (const auto &ele : alias) {
    std::vector<TensorDim> temp;
    for (const auto &item : ele) {
      if (item == "None") {
        temp.push_back(neg_one);
        continue;
      }
      auto iter = std::find(alias_name_.begin(), alias_name_.end(), item);
      if (iter == alias_name_.end()) {
        MS_LOG(EXCEPTION) << "The axis " << item << " is not found in " << alias_name_;
      }
      auto iter_writed_map = std::find(alias_name_.begin(), alias_name_.end(), item);
      if (iter_writed_map == alias_name_.end()) {
        MS_LOG(EXCEPTION) << "The axis " << item << " has been set more than one in " << alias_name_;
      }
      TensorDim index = std::distance(alias_name_.begin(), iter);
      TensorDim reverse_index = alias_name_.size() - 1 - index;
      temp.push_back(reverse_index);
      writed_map.push_back(item);
    }
    tensor_map_.push_back(temp);
  }
  return std::make_shared<LayoutPy>(*this);
}
}  // namespace parallel
}  // namespace mindspore
