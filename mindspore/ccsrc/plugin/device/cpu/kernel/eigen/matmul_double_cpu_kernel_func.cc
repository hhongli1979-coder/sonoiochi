/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/eigen/matmul_double_cpu_kernel_func.h"
#include <Eigen/Dense>
#include <vector>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatMulInputsNum = 2;
constexpr size_t kMatMulOutputsNum = 1;
constexpr auto kAMatrixDimNum = 2;
const size_t kIndexOffset = 2;
using Eigen::Map;
using Eigen::RowMajor;
}  // namespace

void MatmulDoubleCpuKernelFunc::InitFunc(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  std::vector<size_t> a_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<size_t> b_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  std::vector<size_t> out_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  if (a_shape.size() != kAMatrixDimNum || b_shape.size() != kAMatrixDimNum || out_shape.size() != kAMatrixDimNum) {
    MS_LOG(EXCEPTION) << "The tensor rank of MatMul should be equal to 2.";
  }
  trans_a_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_A);
  trans_b_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_B);

  a_row_ = a_shape[kDim0];
  a_col_ = a_shape[kDim1];
  b_row_ = b_shape[kDim0];
  b_col_ = b_shape[kDim1];
  out_row_ = out_shape[kDim0];
  out_col_ = out_shape[kDim1];
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
}

bool MatmulDoubleCpuKernelFunc::RunFunc(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> &,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeInt32) {
    MatMul<int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    MatMul<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    MatMul<complex64>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    MatMul<complex128>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "Unsupported input data type.";
  }
  return true;
}

template <typename T>
void MatmulDoubleCpuKernelFunc::MatMul(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatMulInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatMulOutputsNum, kernel_name_);
  const auto a_addr = reinterpret_cast<T *>(inputs[0]->addr);
  const auto b_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  using MatrixMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  MatrixMap input0(a_addr, a_row_, a_col_);
  MatrixMap input1(b_addr, b_row_, b_col_);
  MatrixMap output(output_addr, out_row_, out_col_);
  if (trans_a_) {
    if (trans_b_) {
      output.noalias() = input0.transpose() * input1.transpose();
    } else {
      output.noalias() = input0.transpose() * input1;
    }
  } else {
    if (trans_b_) {
      output.noalias() = input0 * input1.transpose();
    } else {
      output.noalias() = input0 * input1;
    }
  }
}
}  // namespace kernel
}  // namespace mindspore
