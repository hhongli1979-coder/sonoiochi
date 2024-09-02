/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/select_cpu_kernel.h"
#include <algorithm>
#include <utility>
#include <complex>
#include "mindspore/ops/infer/ops_func_impl/select.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
#define TypeB kNumberTypeBool
#define F64 kNumberTypeFloat64
#define F32 kNumberTypeFloat32
#define F16 kNumberTypeFloat16
#define I8 kNumberTypeInt8
#define I16 kNumberTypeInt16
#define I32 kNumberTypeInt32
#define I64 kNumberTypeInt64
#define U8 kNumberTypeUInt8
#define U16 kNumberTypeUInt16
#define U32 kNumberTypeUInt32
#define U64 kNumberTypeUInt64
#define C64 kNumberTypeComplex64
#define C128 kNumberTypeComplex128

using float_complex = std::complex<float>;
using double_complex = std::complex<double>;
constexpr size_t kSelectInputsNum = 3;
constexpr size_t kSelectOutputsNum = 1;
}  // namespace

bool SelectCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  if (!MatchKernelFunc(kernel_name_, inputs, outputs)) {
    return false;
  }
  return true;
}

int SelectCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  int ret = KRET_OK;
  if ((ret = KernelMod::Resize(inputs, outputs)) != 0) {
    return ret;
  }
  auto cond_shape = LongVecToSizeVec(inputs.at(kIndex0)->GetShapeVector());
  auto x_shape = LongVecToSizeVec(inputs.at(kIndex1)->GetShapeVector());
  auto y_shape = LongVecToSizeVec(inputs.at(kIndex2)->GetShapeVector());
  auto output_shape = LongVecToSizeVec(outputs.at(kIndex0)->GetShapeVector());
  is_need_broadcast_ = (cond_shape != x_shape) || (cond_shape != y_shape);
  if (is_need_broadcast_) {
    GetBroadCastIndex(cond_shape, output_shape, &index_list1_);
    GetBroadCastIndex(x_shape, output_shape, &index_list2_);
    GetBroadCastIndex(y_shape, output_shape, &index_list3_);
  }
  return KRET_OK;
}

template <typename T>
bool SelectCpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                      const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSelectInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSelectOutputsNum, kernel_name_);
  auto *input_cond = reinterpret_cast<bool *>(inputs[0]->device_ptr());
  auto *input_x = reinterpret_cast<T *>(inputs[1]->device_ptr());
  auto *input_y = reinterpret_cast<T *>(inputs[2]->device_ptr());
  auto *output = reinterpret_cast<T *>(outputs[0]->device_ptr());

  CTask task;
  if (!is_need_broadcast_) {
    task = [this, &input_x, &input_y, &output, &input_cond](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        output[i] = input_cond[i] ? input_x[i] : input_y[i];
      }
    };
  } else {
    task = [this, &input_x, &input_y, &output, &input_cond](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        auto idx1 = index_list1_[i];
        auto idx2 = index_list2_[i];
        auto idx3 = index_list3_[i];
        output[i] = input_cond[idx1] ? input_x[idx2] : input_y[idx3];
      }
    };
  }
  size_t elem_num = outputs[kIndex0]->size() / sizeof(T);
  ParallelLaunchAutoSearch(task, elem_num, this, &parallel_search_info_);
  return true;
}

using selectPair = std::pair<KernelAttr, SelectCpuKernelMod::KernelRunFunc>;
const std::vector<selectPair> &SelectCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, SelectCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(F32).AddOutputAttr(F32),
     &SelectCpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F64).AddInputAttr(F64).AddOutputAttr(F64),
     &SelectCpuKernelMod::LaunchKernel<double>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F64).AddInputAttr(F32).AddOutputAttr(F64),
     &SelectCpuKernelMod::LaunchKernel<double>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(F64).AddOutputAttr(F64),
     &SelectCpuKernelMod::LaunchKernel<double>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F16).AddInputAttr(F16).AddOutputAttr(F16),
     &SelectCpuKernelMod::LaunchKernel<float16>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F16).AddInputAttr(F32).AddOutputAttr(F16),
     &SelectCpuKernelMod::LaunchKernel<float16>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(F16).AddOutputAttr(F16),
     &SelectCpuKernelMod::LaunchKernel<float16>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I8).AddInputAttr(I8).AddOutputAttr(I8),
     &SelectCpuKernelMod::LaunchKernel<int8_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I8).AddInputAttr(F32).AddOutputAttr(I8),
     &SelectCpuKernelMod::LaunchKernel<int8_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(I8).AddOutputAttr(I8),
     &SelectCpuKernelMod::LaunchKernel<int8_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I16).AddInputAttr(I16).AddOutputAttr(I16),
     &SelectCpuKernelMod::LaunchKernel<int16_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I16).AddInputAttr(F32).AddOutputAttr(I16),
     &SelectCpuKernelMod::LaunchKernel<int16_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(I16).AddOutputAttr(I16),
     &SelectCpuKernelMod::LaunchKernel<int16_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I32).AddInputAttr(I32).AddOutputAttr(I32),
     &SelectCpuKernelMod::LaunchKernel<int32_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I32).AddInputAttr(F32).AddOutputAttr(I32),
     &SelectCpuKernelMod::LaunchKernel<int32_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(I32).AddOutputAttr(I32),
     &SelectCpuKernelMod::LaunchKernel<int32_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I64).AddInputAttr(I64).AddOutputAttr(I64),
     &SelectCpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(I64).AddInputAttr(F32).AddOutputAttr(I64),
     &SelectCpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(I64).AddOutputAttr(I64),
     &SelectCpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U8).AddInputAttr(U8).AddOutputAttr(U8),
     &SelectCpuKernelMod::LaunchKernel<uint8_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U8).AddInputAttr(F32).AddOutputAttr(U8),
     &SelectCpuKernelMod::LaunchKernel<uint8_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(U8).AddOutputAttr(U8),
     &SelectCpuKernelMod::LaunchKernel<uint8_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U16).AddInputAttr(U16).AddOutputAttr(U16),
     &SelectCpuKernelMod::LaunchKernel<uint16_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U16).AddInputAttr(F32).AddOutputAttr(U16),
     &SelectCpuKernelMod::LaunchKernel<uint16_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(U16).AddOutputAttr(U16),
     &SelectCpuKernelMod::LaunchKernel<uint16_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U32).AddInputAttr(U32).AddOutputAttr(U32),
     &SelectCpuKernelMod::LaunchKernel<uint32_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U32).AddInputAttr(F32).AddOutputAttr(U32),
     &SelectCpuKernelMod::LaunchKernel<uint32_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(U32).AddOutputAttr(U32),
     &SelectCpuKernelMod::LaunchKernel<uint32_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U64).AddInputAttr(U64).AddOutputAttr(U64),
     &SelectCpuKernelMod::LaunchKernel<uint64_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(U64).AddInputAttr(F32).AddOutputAttr(U64),
     &SelectCpuKernelMod::LaunchKernel<uint64_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(U64).AddOutputAttr(U64),
     &SelectCpuKernelMod::LaunchKernel<uint64_t>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(TypeB).AddInputAttr(TypeB).AddOutputAttr(TypeB),
     &SelectCpuKernelMod::LaunchKernel<bool>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(TypeB).AddInputAttr(F32).AddOutputAttr(TypeB),
     &SelectCpuKernelMod::LaunchKernel<bool>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(TypeB).AddOutputAttr(TypeB),
     &SelectCpuKernelMod::LaunchKernel<bool>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(C64).AddInputAttr(C64).AddOutputAttr(C64),
     &SelectCpuKernelMod::LaunchKernel<float_complex>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(C64).AddInputAttr(F32).AddOutputAttr(C64),
     &SelectCpuKernelMod::LaunchKernel<float_complex>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(C64).AddOutputAttr(C64),
     &SelectCpuKernelMod::LaunchKernel<float_complex>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(C128).AddInputAttr(C128).AddOutputAttr(C128),
     &SelectCpuKernelMod::LaunchKernel<double_complex>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(C128).AddInputAttr(F32).AddOutputAttr(C128),
     &SelectCpuKernelMod::LaunchKernel<double_complex>},
    {KernelAttr().AddInputAttr(TypeB).AddInputAttr(F32).AddInputAttr(C128).AddOutputAttr(C128),
     &SelectCpuKernelMod::LaunchKernel<double_complex>}};
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Select, SelectCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
