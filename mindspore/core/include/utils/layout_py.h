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

#ifndef MINDSPORE_CORE_INCLUDE_UTILS_LAYOUT_PY_H_
#define MINDSPORE_CORE_INCLUDE_UTILS_LAYOUT_PY_H_

#include <vector>
#include <string>
#include "pybind11/pybind11.h"

namespace py = pybind11;

namespace mindspore {
namespace parallel {

using DeviceDim = int64_t;
using TensorDim = int64_t;
using RankDim = int64_t;

class LayoutPy {
 public:
  LayoutPy(){};
  /// \brief Create LayoutPy from device_matrix and alias_name.
  /// \param[in] device_matrix [std::vector<int64_t>] The device matrix.
  /// \param[in] alias_name [std::vector<std::string>] The alias name.
  /// \param[in] rank_list [std::vector<int64_t>] The rank list.
  LayoutPy(const std::vector<DeviceDim> &device_matrix, const std::vector<std::string> &alias_name,
           const std::vector<RankDim> rank_list = {});
  LayoutPy(const LayoutPy &other);
  LayoutPy &operator=(const LayoutPy &other);
  std::shared_ptr<LayoutPy> operator()(const std::vector<std::vector<std::string>> &alias);

  /// Destructor of LayoutPy.
  ~LayoutPy() = default;

  const std::vector<DeviceDim> &get_device_matrix() const { return device_matrix_; }

  const std::vector<std::string> &get_alias_name() const { return alias_name_; }

  const std::vector<RankDim> &get_rank_list() const { return rank_list_; }

  const std::vector<std::vector<TensorDim>> &get_tensor_map() const { return tensor_map_; }

  void set_device_matrix(const std::vector<DeviceDim> &device_matrix) { device_matrix_ = device_matrix; }

  void set_alias_name(const std::vector<std::string> &alias_name) { alias_name_ = alias_name; }

  void set_rank_list(const std::vector<RankDim> &rank_list) { rank_list_ = rank_list; }

  void set_tensor_map(const std::vector<std::vector<TensorDim>> &tensor_map) { tensor_map_ = tensor_map; }

 private:
  std::vector<DeviceDim> device_matrix_;
  std::vector<std::string> alias_name_;
  std::vector<RankDim> rank_list_;
  std::vector<std::vector<TensorDim>> tensor_map_;
};

using LayoutPyPtr = std::shared_ptr<LayoutPy>;
using LayoutPyPtrList = std::vector<std::shared_ptr<LayoutPy>>;
}  // namespace parallel
}  // namespace mindspore

#endif  // MINDSPORE_CORE_INCLUDE_UTILS_LAYOUT_PY_H_
