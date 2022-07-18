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
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include "plugin/device/cpu/kernel/linear_sum_assignment_cpu_kernel.h"
#include "mindspore/core/ops/linear_sum_assignment.h"

namespace mindspore {
namespace kernel {
namespace {
using LSAP_FUNC_VECTOR = std::vector<std::pair<KernelAttr, LinearSumAssignmentCpuKernelMod::KernelRunFunc>>;
}
bool LinearSumAssignmentCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                           const std::vector<KernelTensorPtr> &inputs,
                                           const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (kernel_name_ != prim::kPrimLinearSumAssignment->name()) {
    MS_LOG(ERROR) << "For 'LinearSumAssignment', the kernel name must be 'LinearSumAssignment', but got "
                  << kernel_name_;
    return false;
  }
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }

  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  return true;
}

int LinearSumAssignmentCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                            const std::vector<KernelTensorPtr> &inputs,
                                            const std::vector<KernelTensorPtr> &outputs,
                                            const std::map<uint32_t, tensor::TensorPtr> &) {
  auto ret = KernelMod::Resize(base_operator, inputs, outputs);
  if (ret != KRET_OK) {
    MS_LOG(ERROR) << kernel_name_ << "resized failed";
    return ret;
  }

  cost_matrix_shape_ = inputs[kIndex0]->GetShapeVector();

  auto cost_matrix_rank = cost_matrix_shape_.size();
  constexpr int64_t kNumber2 = 2;
  if (cost_matrix_rank != kNumber2) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the rank of 'cost_matrix' must be 2, but got: " << cost_matrix_rank
                  << ".";
    return KRET_RESIZE_FAILED;
  }

  return KRET_OK;
}

const LSAP_FUNC_VECTOR &LinearSumAssignmentCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, LinearSumAssignmentCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeBool)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &LinearSumAssignmentCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeBool)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &LinearSumAssignmentCpuKernelMod::LaunchKernel<double>},
  };
  return func_list;
}

template <typename T>
bool LinearSumAssignmentCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                   const std::vector<AddressPtr> &workspaces,
                                                   const std::vector<kernel::AddressPtr> &outputs) {
  int64_t dimension_limit = *reinterpret_cast<int64_t *>(inputs[1]->addr);
  int64_t nr = cost_matrix_shape_[0];
  int64_t nc = cost_matrix_shape_[1];
  if (dimension_limit > cost_matrix_shape_[1]) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "' input dimension_limit must <= the 1st dimension's size of the cost_matrix, "
                      << "which is " << cost_matrix_shape_[1] << ", but got " << dimension_limit << ".";
    return false;
  } else if (dimension_limit <= 0) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' input dimension_limit must be positive.";
    return false;
  }

  auto cost_matrix = reinterpret_cast<T *>(inputs[0]->addr);
  auto maximize = reinterpret_cast<bool *>(inputs[2]->addr);
  auto row_ind = reinterpret_cast<int64_t *>(outputs[0]->addr);
  auto col_ind = reinterpret_cast<int64_t *>(outputs[1]->addr);
  if (!solve(nr, dimension_limit, nc, cost_matrix, *maximize, row_ind, col_ind)) {
    MS_LOG(ERROR) << "Solve linear sum assignment problem failed.";
    return false;
  }
  return true;
}

template <typename T>
std::vector<int64_t> LinearSumAssignmentCpuKernelMod::argsort_iter(const std::vector<T> &v) {
  std::vector<int64_t> index(v.size());
  std::iota(index.begin(), index.end(), 0);
  std::sort(index.begin(), index.end(), [&v](int64_t i, int64_t j) { return v[i] < v[j]; });
  return index;
}

template <typename T>
int64_t LinearSumAssignmentCpuKernelMod::augmenting_path(int64_t nc, T *cost, std::vector<T> *u, std::vector<T> *v,
                                                         std::vector<int64_t> *path, std::vector<int64_t> *row4col,
                                                         std::vector<T> *shortestPathCosts, int64_t i,
                                                         std::vector<bool> *SR, std::vector<bool> *SC,
                                                         std::vector<int64_t> *remaining, T *p_minVal) {
  T minVal = 0;

  // Crouse's pseudocode uses set complements to keep track of remaining
  // nodes.  Here we use a vector, as it is more efficient in C++.
  int64_t num_remaining = nc;
  for (int64_t it = 0; it < nc; it++) {
    // Filling this up in reverse order ensures that the solution of a
    // constant cost matrix is the identity matrix (c.f. #11602).
    remaining->at(it) = nc - it - 1;
  }

  std::fill(SR->begin(), SR->end(), false);
  std::fill(SC->begin(), SC->end(), false);
  std::fill(shortestPathCosts->begin(), shortestPathCosts->end(), INFINITY);

  // find shortest augmenting path
  int64_t sink = -1;
  while (sink == -1) {
    int64_t index = -1;
    T lowest = INFINITY;
    SR->at(i) = true;

    for (int64_t it = 0; it < num_remaining; it++) {
      int64_t j = remaining->at(it);

      T r = minVal + cost[i * nc + j] - u->at(i) - v->at(j);
      if (r < shortestPathCosts->at(j)) {
        path->at(j) = i;
        shortestPathCosts->at(j) = r;
      }

      // When multiple nodes have the minimum cost, we select one which
      // gives us a new sink node. This is particularly important for
      // integer cost matrices with small co-efficients.
      if (shortestPathCosts->at(j) < lowest || (shortestPathCosts->at(j) == lowest && row4col->at(j) == -1)) {
        lowest = shortestPathCosts->at(j);
        index = it;
      }
    }

    minVal = lowest;
    if (minVal == INFINITY) {  // infeasible cost matrix
      return -1;
    }

    int64_t j = remaining->at(index);
    if (row4col->at(j) == -1) {
      sink = j;
    } else {
      i = row4col->at(j);
    }

    SC->at(j) = true;
    remaining->at(index) = remaining->at(--num_remaining);
  }

  *p_minVal = minVal;
  return sink;
}

template <typename T>
bool LinearSumAssignmentCpuKernelMod::solve(int64_t nr, int64_t nc, int64_t raw_nc, T *cost, bool maximize, int64_t *a,
                                            int64_t *b) {
  // handle trivial inputs
  if (nr == 0 || nc == 0) {
    return true;
  }

  int64_t element_num = std::min(nr, raw_nc);
  std::memset(a, 0, sizeof(int64_t) * element_num);
  std::memset(b, 0, sizeof(int64_t) * element_num);

  // tall rectangular cost matrix must be transposed
  bool transpose = nc < nr;

  // make a copy of the cost matrix if we need to modify it
  std::vector<T> temp;
  if (transpose || maximize) {
    temp.resize(nr * nc);

    if (transpose) {
      for (int64_t i = 0; i < nr; i++) {
        for (int64_t j = 0; j < nc; j++) {
          temp[j * nr + i] = cost[i * raw_nc + j];
        }
      }
      std::swap(nr, nc);
    } else {
      for (int64_t i = 0; i < nr; i++) {
        for (int64_t j = 0; j < nc; j++) {
          temp[i * nr + j] = cost[i * raw_nc + j];
        }
      }
    }

    // negate cost matrix for maximization
    if (maximize) {
      for (int64_t i = 0; i < nr * nc; i++) {
        temp[i] = -temp[i];
      }
    }

    cost = temp.data();
  }

  // test for NaN and -inf entries
  for (int64_t i = 0; i < nr * nc; i++) {
    if (cost[i] != cost[i] || cost[i] == -INFINITY) {
      return false;
    }
  }

  // initialize variables
  std::vector<T> u(nr, 0);
  std::vector<T> v(nc, 0);
  std::vector<T> shortestPathCosts(nc);
  std::vector<int64_t> path(nc, -1);
  std::vector<int64_t> col4row(nr, -1);
  std::vector<int64_t> row4col(nc, -1);
  std::vector<bool> SR(nr);
  std::vector<bool> SC(nc);
  std::vector<int64_t> remaining(nc);

  // iteratively build the solution
  for (int64_t curRow = 0; curRow < nr; curRow++) {
    T minVal;
    int64_t sink =
      augmenting_path<T>(nc, cost, &u, &v, &path, &row4col, &shortestPathCosts, curRow, &SR, &SC, &remaining, &minVal);
    if (sink < 0) {
      return false;
    }

    // update dual variables
    u[curRow] += minVal;
    for (int64_t i = 0; i < nr; i++) {
      if (SR[i] && i != curRow) {
        u[i] += minVal - shortestPathCosts[col4row[i]];
      }
    }

    for (int64_t j = 0; j < nc; j++) {
      if (SC[j]) {
        v[j] -= minVal - shortestPathCosts[j];
      }
    }

    // augment previous solution
    int64_t j = sink;
    while (1) {
      int64_t i = path[j];
      row4col[j] = i;
      std::swap(col4row[i], j);
      if (i == curRow) {
        break;
      }
    }
  }


  postProcess(a, b, col4row, transpose, nr, nc, element_num);

  return true;
}

template <typename T>
bool LinearSumAssignmentCpuKernelMod::postProcess(int64_t *a, int64_t *b, const std::vector<int64_t> &col4row,
                                                  bool transpose, int nr, int nc, int element_num) {
  if (transpose) {
    int64_t i = 0;
    for (auto val : argsort_iter(col4row)) {
      a[i] = col4row[val];
      b[i] = val;
      i++;
    }
  } else {
    for (int64_t i = 0; i < nr; i++) {
      a[i] = i;
      b[i] = col4row[i];
    }
  }

  int64_t offset = std::min(nr, nc);
  for (int64_t i = offset; i < element_num; i++) {
    a[i] = -1;
    b[i] = -1;
  }
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, LinearSumAssignment, LinearSumAssignmentCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
