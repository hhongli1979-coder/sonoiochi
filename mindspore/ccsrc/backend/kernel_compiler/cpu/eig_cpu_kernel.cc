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

#include "backend/kernel_compiler/cpu/eig_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include <vector>
#include <string>
#include <map>
#include <Eigen/Dense>

namespace mindspore {
namespace kernel {
constexpr int64_t kInputNum = 1;
constexpr int64_t kOutputNum = 2;

void EigCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  std::vector<size_t> x_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  dim = x_shape[0];
  compute_v = AnfAlgo::GetNodeAttr<bool>(kernel_node, "compute_v");
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
}

bool EigCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                          const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "Data type is " << TypeIdLabel(dtype_) << " which is not supported.";
  }
  return true;
}

template <typename T>
void EigCPUKernel::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                const std::vector<kernel::AddressPtr> &outputs) {
  T * inputptr = reinterpret_cast<T *>(inputs[0]->addr);
  T * eigvalptr = reinterpret_cast<T *>(outputs[0]->addr);
  T * eigvecptr = reinterpret_cast<T *>(outputs[1]->addr);
  int64_t n = dim;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> A(n, n);
  for (int64_t i = 0; i < n * n; i++) {
    A.data()[i] = inputptr[i];
  }
  Eigen::EigenSolver<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> es(A);
  Eigen::Matrix<T, Eigen::Dynamic, 2, Eigen::RowMajor> D(n, 2);
  D.col(0) = es.eigenvalues().real();
  D.col(1) = es.eigenvalues().imag();
  for (int64_t i = 0; i < 2 * n; i++) {
    eigvalptr[i] = D.data()[i];
  }
  if (compute_v) {
    Eigen::Matrix<std::complex<T>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> V = es.eigenvectors();
    int i = 0;
    while (i < n) {
      if (D.col(1)[i] != 0) {
        V.col(i + 1) = V.col(i).imag();
        V.col(i) = V.col(i).real();
        i += 2;
      } else {
        i++;
      }
    }
    for (i = 0; i < n * n; i++) {
      eigvecptr[i] = V.data()[i].real();
    }
  }
}

void EigCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);
}

}  // namespace kernel
}  // namespace mindspore
