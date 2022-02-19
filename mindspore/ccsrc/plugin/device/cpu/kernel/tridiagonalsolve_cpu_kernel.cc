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

#include <utility>
#include "plugin/device/cpu/kernel/tridiagonalsolve_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "Eigen/Core"
#include "Eigen/LU"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t InputSize = 2;
constexpr size_t OutputSize = 1;
constexpr size_t AxisNumber = 3;
constexpr int ThirdColomnOfU = 2;
constexpr size_t LastSecondRowOfU = 2;
constexpr int64_t ParallelDataNumSameShape = 8 * 1024;
}  // namespace

void TridiagonalSolveCPUKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  diag_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  rhs_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  partial_pivoting_ = common::AnfAlgo::GetNodeAttr<bool>(node_, "partial_pivoting");
  auto input0_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 0);
  auto input1_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 1);
  n_ = input0_shape[input0_shape.size() - 1];
  batch_ = input1_shape[input1_shape.size() - 1];
  diags_size_ = AxisNumber * batch_;
  rhs_size_ = batch_ * n_;
  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "Concat does not support this kernel data type: " << kernel_attr;
  }

  kernel_func_ = func_list_[index].second;
}

template <typename T>
bool TridiagonalSolveCPUKernelMod::DoComputeWithPartPivoting_(const std::vector<AddressPtr> &inputs,
                                                           const std::vector<AddressPtr> &outputs, size_t nth_batch,
                                                           int i) {
  T *a = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(a);
  T *b = reinterpret_cast<T *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(b);
  T *value = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(value);

  if (i == -1) {
    a += nth_batch * diags_size_;
    b += nth_batch * rhs_size_;
    value += nth_batch * rhs_size_;
  } else {
    a += i * diags_size_;
    b += i * rhs_size_;
    value += i * rhs_size_;
  }

  const T zero = 0;

  Eigen::Array<T, Eigen::Dynamic, AxisNumber> u(n_, AxisNumber);
  Eigen::Array<T, Eigen::Dynamic, 1> superdiag(n_);
  Eigen::Array<T, Eigen::Dynamic, 1> diag(n_);
  Eigen::Array<T, Eigen::Dynamic, 1> subdiag(n_);
  Eigen::Array<T, Eigen::Dynamic, Eigen::Dynamic> rhs(n_, batch_);
  Eigen::Array<T, Eigen::Dynamic, Eigen::Dynamic> x(n_, batch_);

  for (int i = 0; i < n_; i++) {
    for (int j = 0; j < batch_; j++) {
      rhs(i, j) = *(b + i * batch_ + j);
    }
  }
  for (int i = 0; i < n_; i++) {
    superdiag(i) = *(a + i);
    diag(i) = *(a + n_ + i);
    subdiag(i) = *(a + n_ + n_ + i);
  }

  u(0, 0) = diag(0);
  u(0, 1) = superdiag(0);
  x.row(0) = rhs.row(0);
  for (int i = 0; i < n_ - 1; ++i) {
    if (abs(u(i, 0)) >= abs(subdiag(i + 1))) {
      if (u(i, 0) == zero) {
        MS_LOG(EXCEPTION) << "The first element of diag should not be zero";
        return false;
      }
      const T factor = subdiag(i + 1) / u(i, 0);
      u(i + 1, 0) = diag(i + 1) - factor * u(i, 1);
      x.row(i + 1) = rhs.row(i + 1) - factor * x.row(i);
      if (i != n_ - ThirdColomnOfU) {
        u(i + 1, 1) = superdiag(i + 1);
        u(i, ThirdColomnOfU) = 0;
      }
    } else {
      const T factor = u(i, 0) / subdiag(i + 1);
      u(i, 0) = subdiag(i + 1);
      u(i + 1, 0) = u(i, 1) - factor * diag(i + 1);
      u(i, 1) = diag(i + 1);
      x.row(i + 1) = x.row(i) - factor * rhs.row(i + 1);
      x.row(i) = rhs.row(i + 1);
      if (i != n_ - ThirdColomnOfU) {
        u(i, ThirdColomnOfU) = superdiag(i + 1);
        u(i + 1, 1) = -factor * superdiag(i + 1);
      }
    }
  }
  if (u(n_ - 1, 0) == zero) {
    MS_LOG(EXCEPTION) << "The last element of diag should not be zero";
    return false;
  }
  x.row(n_ - 1) /= u(n_ - 1, 0);
  for (int j = 0; j < batch_; j++) {
    *(value + (n_ - 1) * batch_ + j) = x(n_ - 1, j);
  }
  x.row(n_ - LastSecondRowOfU) =
    (x.row(n_ - LastSecondRowOfU) - u(n_ - LastSecondRowOfU, 1) * x.row(n_ - 1)) / u(n_ - LastSecondRowOfU, 0);
  for (int j = 0; j < batch_; j++) {
    *(value + (n_ - LastSecondRowOfU) * batch_ + j) = x(n_ - LastSecondRowOfU, j);
  }

  for (int i = n_ - 3; i >= 0; --i) {
    x.row(i) = (x.row(i) - u(i, 1) * x.row(i + 1) - u(i, LastSecondRowOfU) * x.row(i + 1 + 1)) / u(i, 0);
    for (int j = 0; j < batch_; j++) {
      *(value + i * batch_ + j) = x(i, j);
    }
  }

  return true;
}

template <typename T>
bool TridiagonalSolveCPUKernelMod::DoComputeWithoutPartPivoting_(const std::vector<AddressPtr> &inputs,
                                                              const std::vector<AddressPtr> &outputs, size_t nth_batch,
                                                              int i) {
  T *a = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(a);
  T *b = reinterpret_cast<T *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(b);
  T *value = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(value);
  if (i == -1) {
    a += nth_batch * diags_size_;
    b += nth_batch * rhs_size_;
    value += nth_batch * rhs_size_;
  } else {
    a += i * diags_size_;
    b += i * rhs_size_;
    value += i * rhs_size_;
  }

  Eigen::Array<T, Eigen::Dynamic, AxisNumber> u(n_, AxisNumber);

  Eigen::Array<T, Eigen::Dynamic, 1> superdiag(n_);
  Eigen::Array<T, Eigen::Dynamic, 1> diag(n_);
  Eigen::Array<T, Eigen::Dynamic, 1> subdiag(n_);

  Eigen::Array<T, Eigen::Dynamic, Eigen::Dynamic> rhs(n_, batch_);

  Eigen::Array<T, Eigen::Dynamic, Eigen::Dynamic> x(n_, batch_);

  const T zero = 0;

  for (int i = 0; i < n_; i++) {
    for (int j = 0; j < batch_; j++) {
      rhs(i, j) = *(b + i * batch_ + j);
    }
  }

  for (int i = 0; i < n_; i++) {
    superdiag(i) = *(a + i);
    diag(i) = *(a + n_ + i);
    subdiag(i) = *(a + n_ + n_ + i);
  }

  if (diag(0) == zero) {
    MS_LOG(EXCEPTION) << "The first element of diag should not be zero";
    return false;
  }

  u(0) = superdiag(0) / diag(0);
  x.row(0) = rhs.row(0) / diag(0);
  for (int i = 1; i < n_; ++i) {
    auto denom = diag(i) - subdiag(i) * u(i - 1);
    if (denom == zero) {
      MS_LOG(EXCEPTION) << "The diag should not be zero";
      return false;
    }
    u(i) = superdiag(i) / denom;
    x.row(i) = (rhs.row(i) - subdiag(i) * x.row(i - 1)) / denom;
  }
  for (int i = n_ - 2; i >= 0; --i) {
    x.row(i) -= u(i) * x.row(i + 1);
  }

  for (int i = 0; i < n_; i++) {
    for (int j = 0; j < batch_; j++) {
      *(value + i * batch_ + j) = x(i, j);
    }
  }

  return true;
}

bool TridiagonalSolveCPUKernelMod::ChooseDataType_(const std::vector<AddressPtr> &inputs,
                                                const std::vector<AddressPtr> &outputs, size_t nth_batch, int i) {
  if (partial_pivoting_) {
    if (dtype_ == kNumberTypeFloat32) {
      res_ = DoComputeWithPartPivoting_<float>(inputs, outputs, nth_batch, i);
    } else if (dtype_ == kNumberTypeFloat64) {
      res_ = DoComputeWithPartPivoting_<double>(inputs, outputs, nth_batch, i);
    } else if (dtype_ == kNumberTypeComplex64) {
      res_ = DoComputeWithPartPivoting_<std::complex<float>>(inputs, outputs, nth_batch, i);
    } else if (dtype_ == kNumberTypeComplex128) {
      res_ = DoComputeWithPartPivoting_<std::complex<double>>(inputs, outputs, nth_batch, i);
    } else {
      MS_LOG(EXCEPTION) << "TridiagonalSolve kernel data type " << TypeIdLabel(dtype_) << " not support.";
      return false;
    }
  } else {
    if (dtype_ == kNumberTypeFloat32) {
      res_ = DoComputeWithoutPartPivoting_<float>(inputs, outputs, nth_batch, i);
    } else if (dtype_ == kNumberTypeFloat64) {
      res_ = DoComputeWithoutPartPivoting_<double>(inputs, outputs, nth_batch, i);
    } else if (dtype_ == kNumberTypeComplex64) {
      res_ = DoComputeWithoutPartPivoting_<std::complex<float>>(inputs, outputs, nth_batch, i);
    } else if (dtype_ == kNumberTypeComplex128) {
      res_ = DoComputeWithoutPartPivoting_<std::complex<double>>(inputs, outputs, nth_batch, i);
    } else {
      MS_LOG(EXCEPTION) << "TridiagonalSolve kernel data type " << TypeIdLabel(dtype_) << " not support.";
      return false;
    }
  }
  return res_;
}

bool TridiagonalSolveCPUKernelMod::CheckInputValue_(const std::vector<kernel::AddressPtr> &inputs,
                                                 const std::vector<AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }

  auto input0_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 0);
  auto input1_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 1);

  if (inputs.size() != InputSize || outputs.size() != OutputSize) {
    MS_LOG(EXCEPTION) << "TridiagonalSolve check input and output number failed.";
  }
  u_int thedimensionofinput0_shape = 2;
  if (input0_shape.size() < thedimensionofinput0_shape) {
    MS_LOG(EXCEPTION) << "Expected diags to have rank at least 2, got[%d]", input0_shape.size();
    return false;
  }

  if (input1_shape.size() != input0_shape.size()) {
    MS_LOG(EXCEPTION) << "Expected the rank of rhs to be [%d] , got [%d]", input0_shape.size(), input1_shape.size();
    return false;
  }
  int number2 = 2;
  if (input0_shape[input0_shape.size() - number2] != AxisNumber) {
    MS_LOG(EXCEPTION) << "Expected 3 diagonals got [%d]", input0_shape[input0_shape.size() - number2];
    return false;
  }

  for (size_t i = 0; i < input0_shape.size() - number2; i++) {
    if (input0_shape[i] != input1_shape[i]) {
      MS_LOG(EXCEPTION) << "Batch shapes of diags and rhs are incompatible";
      return false;
    }
  }

  if (diag_dtype_ != rhs_dtype_) {
    MS_LOG(EXCEPTION) << "The type of diags and rhs are incompatible";
    return false;
  }

  if (input0_shape.size() == 0 || input1_shape.size() == 0) {
    MS_LOG(EXCEPTION) << "The input is null";
    return false;
  }

  dtype_ = diag_dtype_;
  int dim_size1 = input0_shape[input0_shape.size() - 1];
  int rhs_size0 = input1_shape[input1_shape.size() - number2];
  if (dim_size1 != rhs_size0) {
    MS_LOG(EXCEPTION) << "The length of diags and rhs are incompatible";
    return false;
  }

  if (dtype_ != kNumberTypeFloat32 && dtype_ != kNumberTypeFloat64 && dtype_ != kNumberTypeComplex64 &&
      dtype_ != kNumberTypeComplex128) {
    MS_LOG(EXCEPTION) << "The type of inputs are invalid";
    return false;
  }
  return true;
}

template <typename T>
bool TridiagonalSolveCPUKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  res_ = CheckInputValue_(inputs, outputs);
  if (!res_) {
    return res_;
  }

  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }

  auto input0_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 0);
  auto input1_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 1);
  int64_t m = input0_shape[input0_shape.size() - 1];
  int64_t size_m3 = m * 3;
  int64_t k = input1_shape[input1_shape.size() - 1];

  diags_size_ = size_m3;
  rhs_size_ = m * k;

  if (size_m3 > 0) {
    size_t input_num = 1;
    for (size_t i = 0; i < input0_shape.size(); i++) {
      input_num *= input0_shape[i];
    }
    size_t matrix_num = input_num / size_m3;
    int64_t data_size = input_num;

    if (data_size >= ParallelDataNumSameShape) {
      auto shared_tridiagonalsolve = [&](size_t start, size_t end) {
        for (size_t nth_batch = start; nth_batch < end; nth_batch++)
          res_ = ChooseDataType_(inputs, outputs, nth_batch, -1);
      };
      CPUKernelUtils::ParallelFor(shared_tridiagonalsolve, matrix_num);
    } else {
      for (size_t nth_batch = 0; nth_batch < matrix_num; nth_batch++)
        res_ = ChooseDataType_(inputs, outputs, -1, nth_batch);
    }
  }
  return res_;
}
std::vector<std::pair<KernelAttr, TridiagonalSolveCPUKernelMod::ConcatFunc>> TridiagonalSolveCPUKernelMod::func_list_ = {
  {KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &TridiagonalSolveCPUKernelMod::LaunchKernel<float>},
  {KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &TridiagonalSolveCPUKernelMod::LaunchKernel<double>},
  {KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
   &TridiagonalSolveCPUKernelMod::LaunchKernel<std::complex<float>>},
  {KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
   &TridiagonalSolveCPUKernelMod::LaunchKernel<std::complex<double>>}};

std::vector<KernelAttr> TridiagonalSolveCPUKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, ConcatFunc> &pair) { return pair.first; });

  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, TridiagonalSolve, TridiagonalSolveCPUKernelMod);
}  // namespace kernel
}  // namespace mindspore
