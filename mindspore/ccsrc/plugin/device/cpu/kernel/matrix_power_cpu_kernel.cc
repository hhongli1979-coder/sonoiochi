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

#include <Eigen/Dense>

#include "plugin/device/cpu/kernel/matrix_power_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatrixPowerInputsNum = 1;
constexpr size_t kMatrixPowerOutputsNum = 1;
static constexpr int kNumber2 = 2;
}  // namespace

void MatrixPowerCpuKernelMod::CheckParam(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kMatrixPowerInputsNum, kernel_name_);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kMatrixPowerOutputsNum, kernel_name_);
}

bool MatrixPowerCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat16) {
    LaunchKernel<Eigen::half>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "Data type is " << TypeIdLabel(dtype_) << " which is not supported.";
  }
  return true;
}

void MatrixPowerCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  CheckParam(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  powervalue_ = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "n");
  auto x_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  batch_ = x_shape[0];
  dim_ = x_shape[1];
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
}

template <typename T>
void MatrixPowerCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  auto x_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto y_addr = reinterpret_cast<T *>(outputs[0]->addr);
  if (powervalue_ < 0) {
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> A(dim_, dim_);
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> B(dim_, dim_);
    for (size_t i = 0; i < batch_; i++) {
      for (size_t p = 0; p < dim_; p++) {
        for (size_t q = 0; q < dim_; q++) {
          B(p, q) = static_cast<float>(x_addr[i * dim_ * dim_ + p * dim_ + q]);
        }
      }
      Eigen::FullPivLU<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>> LU(B);
      if (!(LU.isInvertible())) {
        MS_EXCEPTION(ValueError) << "For MatrixPower, the " << i << "-th matrix is singular"
                                 << ", but got n is negative.";
      }
      A = LU.inverse();
      B.setIdentity();
      int64_t n = -powervalue_;
      while (n > 0) {
        if (n % kNumber2 == 1) {
          B = B * A;
        }
        n = n / kNumber2;
        A = A * A;
      }
      for (size_t p = 0; p < dim_; p++) {
        for (size_t q = 0; q < dim_; q++) {
          y_addr[i * dim_ * dim_ + p * dim_ + q] = (T)B(p, q);
        }
      }
    }
  } else {
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> A(dim_, dim_);
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> B(dim_, dim_);
    for (size_t i = 0; i < batch_; i++) {
      for (size_t p = 0; p < dim_; p++) {
        for (size_t q = 0; q < dim_; q++) {
          A(p, q) = static_cast<float>(x_addr[i * dim_ * dim_ + p * dim_ + q]);
        }
      }
      B.setIdentity();
      int64_t n = powervalue_;
      while (n > 0) {
        if (n % kNumber2 == 1) {
          B = B * A;
        }
        n = n / kNumber2;
        A = A * A;
      }
      for (size_t p = 0; p < dim_; p++) {
        for (size_t q = 0; q < dim_; q++) {
          y_addr[i * dim_ * dim_ + p * dim_ + q] = (T)B(p, q);
        }
      }
    }
  }
}
}  // namespace kernel
}  // namespace mindspore
