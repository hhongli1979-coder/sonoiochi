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

#include "plugin/device/cpu/kernel/openblas/matmul_double_cpu_kernel_func.h"
#include <vector>
#include "openblas/cblas.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatMulInputsNum = 2;
constexpr size_t kMatMulOutputsNum = 1;
constexpr auto kAMatrixDimNum = 2;
const size_t kIndexOffset = 2;
}  // namespace
void MatmulDoubleCpuKernelFunc::InitFunc(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);

  MS_LOG(ERROR) << "Init MatmulDoubleCpuKernelFunc";

  std::vector<size_t> a_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<size_t> b_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  std::vector<size_t> out_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  if (a_shape.size() != kAMatrixDimNum || b_shape.size() != kAMatrixDimNum || out_shape.size() != kAMatrixDimNum) {
    MS_LOG(EXCEPTION) << "The tensor rank of MatMul must be equal to 2.";
  }
  bool trans_a = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_A);
  bool trans_b = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_B);
  trans_a_ = trans_a ? CblasTrans : CblasNoTrans;
  trans_b_ = trans_b ? CblasTrans : CblasNoTrans;

  M_ = out_shape[kDim0];
  N_ = out_shape[kDim1];
  K_ = trans_a ? a_shape[kDim0] : a_shape[kDim1];

  lda_ = trans_a ? SizeToInt(M_) : SizeToInt(K_);
  ldb_ = trans_b ? SizeToInt(K_) : SizeToInt(N_);
  ldc_ = N_;
}

bool MatmulDoubleCpuKernelFunc::RunFunc(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> &,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatMulInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatMulOutputsNum, kernel_name_);
  const auto a_addr = reinterpret_cast<double *>(inputs[0]->addr);
  const auto b_addr = reinterpret_cast<double *>(inputs[1]->addr);
  auto output_addr = reinterpret_cast<double *>(outputs[0]->addr);

  MS_LOG(ERROR) << "Call before cblas_dgemm";

  cblas_dgemm(order_, trans_a_, trans_b_, M_, N_, K_, alpha_, a_addr, lda_, b_addr, ldb_, beta_, output_addr, ldc_);

  MS_LOG(ERROR) << "Call after cblas_dgemm";

  return true;
}
}  // namespace kernel
}  // namespace mindspore
