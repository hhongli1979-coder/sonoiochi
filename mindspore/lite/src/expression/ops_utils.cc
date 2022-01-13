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

#include "src/expression/ops_utils.h"
#include <set>

namespace mindspore {
namespace lite {

void BroadcastGradientArgs::AddElementToGradReduceIdx(std::vector<std::vector<int>> *grad_reduce_idx,
                                                      std::vector<bool> current_is_one, bool none_is_one,
                                                      const size_t largest_rank, size_t j) {
  for (size_t i = 0; i < kInNum; ++i) {
    if (current_is_one[i] && !none_is_one) {
      (void)(*grad_reduce_idx)[i].emplace_back(largest_rank - 1 - j);
    }
  }
}

void BroadcastGradientArgs::UpdatePreIsOne(std::vector<bool> *prev_is_one, std::vector<bool> current_is_one) {
  for (size_t i = 0; i < kInNum; ++i) {
    (*prev_is_one)[i] = current_is_one[i];
  }
}

std::vector<std::vector<int>> BroadcastGradientArgs::GetGradientIndices(
  const std::vector<std::vector<int>> &reverse_shape, const size_t largest_rank) {
  std::vector<std::vector<int>> grad_reduce_idx(kInNum);
  // indices of j-th component of each input.
  std::vector<bool> prev_is_one(kInNum);
  std::vector<bool> current_is_one(kInNum);
  for (size_t i = 0; i < kInNum; ++i) {
    prev_is_one[i] = false;
    current_is_one[i] = false;
  }

  bool set_one = false;
  for (size_t j = 0; j < largest_rank; ++j) {
    int output_dim = -1;
    bool output_dim_set = false;
    bool none_is_one = true;
    // Find which indices are 1.
    for (size_t i = 0; i < kInNum; ++i) {
      if (reverse_shape[i][j] == 1) {
        current_is_one[i] = true;
        none_is_one = false;
      } else {
        current_is_one[i] = false;
        if (!output_dim_set || reverse_shape[i][j] == static_cast<int>(output_dim)) {
          output_dim = reverse_shape[i][j];
          output_dim_set = true;
        } else {
          std::cout << "Input[0] and input[1] Cannot broadcast!";
        }
      }
    }
    // All dimensions are 1.
    if (!output_dim_set) {
      for (size_t i = 0; i < kInNum; ++i) {
        (void)grad_reduce_idx[i].emplace_back(largest_rank - 1 - j);
      }
      continue;
    } else if (std::equal(current_is_one.begin(), current_is_one.end(), prev_is_one.begin()) && set_one) {
      AddElementToGradReduceIdx(&grad_reduce_idx, current_is_one, none_is_one, largest_rank, j);
    } else {
      AddElementToGradReduceIdx(&grad_reduce_idx, current_is_one, none_is_one, largest_rank, j);
    }
    set_one = true;
    UpdatePreIsOne(&prev_is_one, current_is_one);
  }
  return grad_reduce_idx;
}

std::vector<std::vector<int>> BroadcastGradientArgs::CalculateOutput(const std::vector<std::vector<int>> &x) {
  std::vector<std::vector<int>> grad_reduce_idx(kInNum);
  bool all_equal = true;
  size_t largest_rank = 0;
  for (size_t i = 0; i < kInNum; ++i) {
    if (x[i] != x[0]) {
      all_equal = false;
    }
    if (x[i].size() > largest_rank) {
      largest_rank = x[i].size();
    }
  }
  if (all_equal) {
    return grad_reduce_idx;
  }

  // Reverse input the shapes
  std::vector<std::vector<int>> reverse_shape(kInNum);
  for (size_t i = 0; i < kInNum; ++i) {
    reverse_shape[i] = x[i];
    std::reverse(reverse_shape[i].begin(), reverse_shape[i].end());
  }

  // 1-extend and align all vectors.
  for (size_t i = 0; i < kInNum; ++i) {
    if (reverse_shape[i].size() < largest_rank) {
      reverse_shape[i].resize(largest_rank, 1);
    }
  }
  grad_reduce_idx = GetGradientIndices(reverse_shape, largest_rank);
  return grad_reduce_idx;
}

std::vector<std::vector<int>> BroadcastGradientArgs::SetOutputValue(
  const std::vector<std::vector<int>> &grad_reduce_idx, const std::vector<std::vector<int>> &input_dim) {
  std::vector<std::vector<int>> output(kInNum);
  for (size_t index = 0; index < kInNum; ++index) {
    auto idx_num = grad_reduce_idx[index].size();
    for (size_t k = 0; k < idx_num; ++k) {
      output[index].push_back(grad_reduce_idx[index][idx_num - 1 - k]);
    }
    if (idx_num == 0) {
      auto input_num = input_dim[index].size();
      for (size_t k = 0; k < input_num; ++k) {
        output[index].push_back(k);
      }
    }
  }
  return output;
}

std::vector<std::vector<int>> BroadcastGradientArgs::operator()() {
  std::vector<std::vector<int>> input_dim(kInNum);
  input_dim[0] = dim0_;
  input_dim[1] = dim1_;
  auto grad_reduce_idx = CalculateOutput(input_dim);
  auto output = SetOutputValue(grad_reduce_idx, input_dim);
  return output;
}


std::vector<int> VectorDiv::operator()(const std::vector<int> &x, const std::vector<int> &d) {
  if (d.size() != x.size()) {
    MS_LOG(ERROR) << "x and divider must have same size";
    return {};
  }
  std::vector<int> res;
  for (size_t i = 0; i < d.size(); i++) {
    auto x_value = x.at(i);
    auto d_value = d.at(i);
    if (d_value == 0) {
     MS_LOG(ERROR) << "Divisor is zero";
     return {};
    }
    if ((x_value % d_value) != 0) {
      MS_LOG(ERROR) << "x and d and not dividable";
    }
    auto r = x_value / d_value;
    res.push_back(r);
  }
  return res;
}

std::vector<int> ShapeReduce::operator()(const std::vector<int> &x_shape, const std::vector<int> &axis) {
  int x_rank = x_shape.size();
  std::set<int> axis_set;

  auto min = -x_rank;
  auto max = x_rank - 1;
  for (auto &elem : axis) {
    if (elem > max || elem < min) {
      MS_LOG(ERROR) << "illegal axis value";
      return {};
    }
    axis_set.insert(elem);
  }
  std::vector<int> res;
  for (int i = 0; i < x_rank; i++) {
    if (axis_set.count(i) || axis_set.count(i - x_rank)) {
      res.push_back(1);
    } else {
      res.push_back(x_shape.at(i));
    }
  }
  return res;
}

}  // namespace lite
}  // namespace mindspore
