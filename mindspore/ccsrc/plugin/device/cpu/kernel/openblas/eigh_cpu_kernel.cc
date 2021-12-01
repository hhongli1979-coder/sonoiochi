/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/openblas/eigh_cpu_kernel.h"
#include <algorithm>
#include <tuple>
#include <type_traits>
#include "openblas/lapacke.h"
#include "utils/ms_utils.h"
#include "nnacl/base/transpose_base.h"
#include "nnacl/fp32/transpose_fp32.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputsNum = 1;
constexpr size_t kOutputsNum = 2;
}  // namespace
void EighCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  compute_eigen_vectors_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, C_EIEH_VECTOR);
  bool lower = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, LOWER);

  uplo_c_ = lower ? 'L' : 'U';
  job_z_ = compute_eigen_vectors_ ? 'V' : 'N';

  auto A_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  if (A_shape.size() != kShape2dDims) {
    MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name_ << "', a must be 2D, but got [" << A_shape.size()
                      << "] dimensions.";
  }
  if (A_shape[kDim0] != A_shape[kDim1]) {
    MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name_
                      << "', a must be a squre matrix like [N X N], but got [" << A_shape[kDim0] << " X "
                      << A_shape[kDim1] << "].";
  }
  m_ = A_shape[kDim0];

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "Eigh does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = std::get<1>(func_list_[index]);
  const size_t kTwoIdx = 2;
  init_io_func_ = std::get<kTwoIdx>(func_list_[index]);
}

template <typename T>
void EighCpuKernelMod::InitIOFunc(const CNodePtr &kernel_node) {
  DeprecatedNativeCpuKernelMod::InitInputOutputSize(kernel_node);
  if (!compute_eigen_vectors_) {
    (void)workspace_size_list_.emplace_back(m_ * m_ * sizeof(T));
  }
}

template <typename T>
void Real2Complex(const T *in_real, T *out_complex, const int m) {
  for (int i = 0; i < m; ++i) {
    const int real_index = i;
    const int complex_index = i * 2;
    out_complex[complex_index] = in_real[real_index];
  }
}

template <typename T>
bool EighCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                    const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputsNum, kernel_name_);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  // if eigen vectors are needed to be calculated, use output as buffer directly.
  AddressPtr inout_space = compute_eigen_vectors_ ? outputs[1] : workspace[0];
  auto a_in_out = reinterpret_cast<T *>(inout_space->addr);

  memcpy_s(a_in_out, inout_space->size, inputs[0]->addr, inputs[0]->size);
  if constexpr (std::is_same_v<T, float>) {
    LAPACKE_ssyevd(LAPACK_ROW_MAJOR, job_z_, uplo_c_, m_, a_in_out, m_, output_addr);
  } else if constexpr (std::is_same_v<T, double>) {
    LAPACKE_dsyevd(LAPACK_ROW_MAJOR, job_z_, uplo_c_, m_, a_in_out, m_, output_addr);
  }
  return true;
}

std::vector<std::tuple<KernelAttr, EighCpuKernelMod::EighFunc, EighCpuKernelMod::EighInitFunc>>
  EighCpuKernelMod::func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &EighCpuKernelMod::LaunchKernel<float>, &EighCpuKernelMod::InitIOFunc<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &EighCpuKernelMod::LaunchKernel<double>, &EighCpuKernelMod::InitIOFunc<double>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &EighCpuKernelMod::LaunchKernel<float>, &EighCpuKernelMod::InitIOFunc<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &EighCpuKernelMod::LaunchKernel<double>, &EighCpuKernelMod::InitIOFunc<double>},
};

std::vector<KernelAttr> EighCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::tuple<KernelAttr, EighFunc, EighInitFunc> &item) { return std::get<0>(item); });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Eigh, EighCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
