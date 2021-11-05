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

#include "backend/kernel_compiler/cpu/eig_grad_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include <vector>
#include <string>
#include <map>
#include <Eigen/Dense>

namespace mindspore {
namespace kernel {
constexpr int64_t kInputNum = 5;
constexpr int64_t kOutputNum = 1;

void EigGradCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  std::vector<size_t> x_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 2);
  dim = x_shape[0];
  eigenvectors = AnfAlgo::GetNodeAttr<bool>(kernel_node, "eigenvectors");
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
}

bool EigGradCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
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
void EigGradCPUKernel::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                    const std::vector<kernel::AddressPtr> &outputs) {
  if (!eigenvectors) {
    MS_LOG(EXCEPTION) << "eig is not differentiable without eigenvectors!";
  }
  T * xptr = reinterpret_cast<T *>(inputs[2]->addr);
  T * eigvalgradptr = reinterpret_cast<T *>(inputs[0]->addr);
  T * eigvecgradptr = reinterpret_cast<T *>(inputs[1]->addr);
  T * eigvalptr = reinterpret_cast<T *>(inputs[3]->addr);
  T * eigvecptr = reinterpret_cast<T *>(inputs[4]->addr);
  T * xgradptr = reinterpret_cast<T *>(outputs[0]->addr);
  int64_t n = dim;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> x(n, n);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> valgrad(n, 2);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> vecgrad(n, n);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> val(n, 2);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> vec(n, n);
  for (int64_t i = 0; i < n * n; i++) {
    x.data()[i] = xptr[i];
    vec.data()[i] = eigvecptr[i];
    vecgrad.data()[i] = eigvecgradptr[i];
  }
  for (int64_t i = 0; i < n * 2; i++) {
    val.data()[i] = eigvalptr[i];
    valgrad.data()[i] = eigvalgradptr[i];
  }
  if (val.col(1).norm() != 0) {
    MS_LOG(EXCEPTION) << "Backward calculation does not support complex eigenvalues for real"
                      << "inputs at the moment.";
  }
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> vech = vec.transpose();
  // vec_contrib
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> F(n, n);
  for (int64_t i = 0; i < n; i++) {
    for (int64_t j = 0; j < n; j++) {
      F(i, j) = val.col(0)[j] - val.col(0)[i];
    }
  }
  for (int64_t i = 0; i < n; i++) {
    F(i, i) = 1 / F(i, i);
  }
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      F(i, j) = 1 / F(i, j);
    }
  }
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> vecgrad_vec = vech * vecgrad;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> vech_vec = vech * vec;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> P(n, n);
  for (int64_t i = 0; i < n; i++) {
    for (int64_t j = 0; j < n; j++) {
      P(j, i) = vecgrad_vec(i, i);
    }
  }
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
      vec_contrib = F.cwiseProduct((vecgrad_vec - vech_vec.cwiseProduct(P)));
  // val_contrib
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
      val_contrib = valgrad.col(0).asDiagonal();
  // solve the output
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> xgrad =
      vech.colPivHouseholderQr().solve((val_contrib + vec_contrib) * vech);
  for (int64_t i = 0; i < n * n; i++) {
    xgradptr[i] = xgrad.data()[i];
  }
}

void EigGradCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);
}

}  // namespace kernel
}  // namespace mindspore
