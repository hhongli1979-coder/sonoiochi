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

#include "plugin/device/cpu/kernel/eigen/schur_cpu_kernel.h"
#include <algorithm>
#include <string>
#include <vector>
#include <utility>
#include "Eigen/Eigenvalues"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSchurInputsNum = 1;
constexpr size_t kSchurOutputsNum = 2;
constexpr size_t kSchuraIndex = 0;
constexpr size_t kRowIndex = 2;
constexpr size_t kColIndex = 1;
}  // namespace

int SchurCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  if (int ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto x_shape = LongVecToSizeVec(inputs[kSchuraIndex]->GetShapeVector());
  row_ = x_shape[x_shape.size() - kRowIndex];
  col_ = x_shape[x_shape.size() - kRowIndex];
  return KRET_OK;
}

bool SchurCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  size_t input_num = inputs.size();
  CHECK_KERNEL_INPUTS_NUM(input_num, kSchurInputsNum, kernel_name_);
  size_t output_num = outputs.size();
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kSchurOutputsNum, kernel_name_);

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;

  return true;
}

template <typename T>
bool SchurCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                     const std::vector<kernel::KernelTensor *> &,
                                     const std::vector<kernel::KernelTensor *> &outputs) {
  auto input_a = reinterpret_cast<T *>(inputs[0]->device_ptr());
  auto output_t = reinterpret_cast<T *>(outputs[0]->device_ptr());
  auto output_u = reinterpret_cast<T *>(outputs[1]->device_ptr());
  typedef Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MatrixX;

  size_t size_mm = row_ * col_;
  if (size_mm > 0) {
    size_t input_num = static_cast<size_t>(inputs[0]->size() / sizeof(T));
    size_t matrix_num = input_num / size_mm;
    auto task = [&](int64_t start, int64_t end) {
      for (; start < end; ++start) {
        Eigen::Map<MatrixX> matrix_a(input_a + start * size_mm, row_, col_);
        Eigen::RealSchur<MatrixX> schur(matrix_a, true);
        Eigen::Map<MatrixX> matrix_t(output_t + start * size_mm, row_, col_);
        Eigen::Map<MatrixX> matrix_u(output_u + start * size_mm, row_, col_);
        matrix_t = schur.matrixT();
        matrix_u = schur.matrixU();
      }
    };
    ParallelLaunchAutoSearch(task, matrix_num, this, &parallel_search_info_);
  }
  return true;
}

template <typename T>
bool SchurCpuKernelMod::LaunchComplexKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                            const std::vector<kernel::KernelTensor *> &,
                                            const std::vector<kernel::KernelTensor *> &outputs) {
  auto input_a = reinterpret_cast<T *>(inputs[0]->device_ptr());
  auto output_t = reinterpret_cast<T *>(outputs[0]->device_ptr());
  auto output_u = reinterpret_cast<T *>(outputs[1]->device_ptr());
  typedef Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MatrixX;

  size_t size_mm = row_ * col_;
  if (size_mm > 0) {
    size_t input_num = static_cast<size_t>(inputs[0]->size() / sizeof(T));
    size_t matrix_num = input_num / size_mm;
    auto task = [&](int64_t start, int64_t end) {
      for (; start < end; ++start) {
        Eigen::Map<MatrixX> matrix_a(input_a + start * size_mm, row_, col_);
        Eigen::ComplexSchur<MatrixX> schur(matrix_a, true);
        Eigen::Map<MatrixX> matrix_t(output_t + start * size_mm, row_, col_);
        Eigen::Map<MatrixX> matrix_u(output_u + start * size_mm, row_, col_);
        matrix_t = schur.matrixT();
        matrix_u = schur.matrixU();
      }
    };
    ParallelLaunchAutoSearch(task, matrix_num, this, &parallel_search_info_);
  }
  return true;
}

std::vector<std::pair<KernelAttr, SchurCpuKernelMod::SchurFunc>> SchurCpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &SchurCpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &SchurCpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &SchurCpuKernelMod::LaunchComplexKernel<std::complex<float>>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &SchurCpuKernelMod::LaunchComplexKernel<std::complex<double>>}};

std::vector<KernelAttr> SchurCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SchurFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Schur, SchurCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
