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

#include "backend/kernel_compiler/cpu/eigen/cholesky_cpu_kernel.h"
#include "Eigen/Cholesky"
#include "Eigen/Dense"

namespace mindspore {
namespace kernel {
constexpr size_t kInputIndex = 0;
constexpr size_t kOutputIndex = 0;
constexpr size_t kInputNum = 1;
constexpr size_t kOutputNum = 1;
constexpr size_t kDefaultRank = 2;
constexpr size_t kRowIndex = 2;
constexpr size_t kColIndex = 1;

void CholeskyCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  std::vector<size_t> x_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kInputIndex);
  size_t rank = x_shape.size();
  size_t count = 1;
  if (rank > kDefaultRank) {
    for (size_t m = 0; m < rank - kDefaultRank; m++) {
      count *= x_shape[m];
    }
  }
  batch_size = count;
  dim = x_shape[rank - kColIndex];
  lower = AnfAlgo::GetNodeAttr<bool>(kernel_node, "lower");
  clean = AnfAlgo::GetNodeAttr<bool>(kernel_node, "clean");
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputIndex);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
}

bool CholeskyCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                               const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError) << "Data type is " << TypeIdLabel(dtype_) << " which is not supported by Cholesky.";
  }
  return true;
}

template <typename T>
void CholeskyCPUKernel::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  T *inputptr = reinterpret_cast<T *>(inputs[kInputIndex]->addr);
  T *outputptr = reinterpret_cast<T *>(outputs[kOutputIndex]->addr);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> A(dim, dim);
  for (size_t k = 0; k < batch_size; k++) {
    for (size_t i = 0; i < dim * dim; i++) {
      A.data()[i] = inputptr[k * dim * dim + i];
    }
    Eigen::LLT<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> A_llt(A);
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> out;
    if (!A.isApprox(A.transpose()) || A_llt.info() == Eigen::NumericalIssue) {
      MS_EXCEPTION(ValueError) << "There exists non semi-positive definitie matrix for Cholesky!";
    }
    if (clean) {
      if (lower) {
        out = A_llt.matrixL();
      } else {
        out = A_llt.matrixU();
      }
    } else {
      if (lower) {
        out = A_llt.matrixLLT();
      } else {
        out = A_llt.matrixLLT().transpose();
      }
    }
    for (size_t i = 0; i < dim * dim; i++) {
      outputptr[k * dim * dim + i] = out.data()[i];
    }
  }
}

void CholeskyCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);
}
}  // namespace kernel
}  // namespace mindspore
