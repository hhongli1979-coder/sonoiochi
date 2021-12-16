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
#include "plugin/device/cpu/kernel/choleskygrad_cpu_kernel.h"
#include <Eigen/Dense>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputNum = 2;
constexpr size_t kOutputNum = 1;
size_t get_element_num(const std::vector<size_t> &shape) {
  size_t size = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    size *= shape[i];
  }
  return size;
}
}  // namespace

void CholeskyGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  x_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  grad_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  y_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);
  size_t x_shape_size = x_shape_.size();
  size_t grad_shape_size = grad_shape_.size();
  size_t y_shape_size = y_shape_.size();
  size_t x_datanum = get_element_num(x_shape_);
  size_t grad_datanum = get_element_num(grad_shape_);
  constexpr int kInputDimension = 2;
  if (x_datanum == 0 || grad_datanum == 0) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " Input x or grad is empty.";
  }
  if (x_shape_size != kInputDimension) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " Input x is not square.";
  }
  if (grad_shape_size != kInputDimension) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " Input grad is not square.";
  }
  if (y_shape_size != kInputDimension) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " Output y is not square.";
  }
  if (x_shape_[0] != grad_shape_[0] || x_shape_[1] != grad_shape_[1]) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " input x and grad's shape is not same.";
  }
  if (x_shape_[0] != y_shape_[0] || x_shape_[1] != y_shape_[1]) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " input x and y's shape is not same.";
  }
}

bool CholeskyGradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &,
                                      const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of 'var' should be Float32 or Float64, but got "
                      << TypeIdToType(dtype_)->ToString();
  }
  return true;
}

template <typename T>
void CholeskyGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  auto x_ptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto grad_ptr = reinterpret_cast<T *>(inputs[1]->addr);
  auto y_ptr = reinterpret_cast<T *>(outputs[0]->addr);
  size_t n = SizeToInt(x_shape_[0]);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> eigengrad(n, n);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> eigenl(n, n);
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      if (j >= i) {
        eigengrad.data()[i * n + j] = grad_ptr[i * n + j];
        eigenl.data()[i * n + j] = x_ptr[i * n + j];
      }
    }
  }
  constexpr float Two = 2.;
  for (int64_t j = SizeToLong(n - 1); j >= 0; j--) {
    if (j < SizeToLong(n - 1)) {
      eigengrad(j, j) -=
        (eigenl.block(j + 1, j, n - j - 1, 1).transpose() * eigengrad.block(j + 1, j, n - j - 1, 1))(0) / eigenl(j, j);
      eigengrad.block(j + 1, j, n - j - 1, 1) /= eigenl(j, j);
    }
    eigengrad(j, j) /= eigenl(j, j);
    if (j > 0) {
      eigengrad.block(j, 0, 1, j) -= eigengrad(j, j) * eigenl.block(j, 0, 1, j);
    }
    if (j > 0 && j < SizeToLong(n - 1)) {
      eigengrad.block(j, 0, 1, j) -=
        eigengrad.block(j + 1, j, n - j - 1, 1).transpose() * eigenl.block(j + 1, 0, n - j - 1, j);
      eigengrad.block(j + 1, 0, n - j - 1, j) -= eigengrad.block(j + 1, j, n - j - 1, 1) * eigenl.block(j, 0, 1, j);
    }
    eigengrad(j, j) /= Two;
  }

  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      if (j > i) {
        y_ptr[i * n + j] = eigengrad(j, i) / Two;
      } else if (j < i) {
        y_ptr[i * n + j] = eigengrad(i, j) / Two;
      } else {
        y_ptr[i * n + j] = eigengrad(i, j);
      }
    }
  }
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, CholeskyGrad, CholeskyGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
