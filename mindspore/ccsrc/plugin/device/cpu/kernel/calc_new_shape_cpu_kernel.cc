/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <vector>
#include <algorithm>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/calc_new_shape_cpu_kernel.h"
#include "include/common/utils/utils.h"
#include "ops/calc_new_shape.h"

namespace mindspore {
namespace kernel {

bool CalcNewShapeCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                            const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto kernel_ptr = std::dynamic_pointer_cast<ops::CalcNewShape>(base_operator);
  position_ = kernel_ptr->get_position();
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
bool CalcNewShapeCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensorPtr> &inputs,
                                    const std::vector<kernel::KernelTensorPtr> &outputs,
                                    const std::vector<kernel::AddressPtr> &workspace) {
  auto shape_addr = reinterpret_cast<T *>(inputs[0]->GetData()->addr);
  auto axes_addr = reinterpret_cast<T *>(inputs[1]->GetData()->addr);
  auto new_shape_addr = reinterpret_cast<T *>(outputs[0]->GetData()->addr);
  auto transpose_perm_addr = reinterpret_cast<T *>(outputs[1]->GetData()->addr);
  auto free_dims_addr = reinterpret_cast<T *>(outputs[2]->GetData()->addr);

  auto contraction_axis0 = axes_addr[0];
  auto contraction_axis1 = axes_addr[1];
  auto shape_len = input_shapes_[0][0];
  MS_LOG(ERROR) << "shape_len:" << shape_len;
  MS_LOG(ERROR) << "shape_value:" << shape_addr[0] << ", " << shape_addr[1] << ", " << shape_addr[2];
  MS_LOG(ERROR) << "axes:" << axes_addr[0] << ", " << axes_addr[1];

  if (contraction_axis0 < 0) {
    contraction_axis0 += shape_len;
  }

  if (contraction_axis1 < 0) {
    contraction_axis1 += shape_len;
  }

  auto prod_contraction = shape_addr[LongToSize(contraction_axis0)] * shape_addr[LongToSize(contraction_axis1)];

  std::vector<T> free_axes;
  for (int64_t i = 0; i < shape_len; i++) {
    if (i != contraction_axis0 && i != contraction_axis1) {
      (void)free_axes.push_back(i);
    }
  }

  std::vector<T> free_dims;
  for (size_t i = 0; i < free_axes.size(); i++) {
    (void)free_dims.push_back(shape_addr[LongToSize(free_axes[i])]);
  }

  auto prod_free = std::accumulate(free_dims.begin(), free_dims.end(), 1, std::multiplies<T>());
  if (position_ == 0) {
    auto free_axes_size = sizeof(T) * free_axes.size();
    error_t ret = EOK;
    if (free_axes_size != 0) {
      ret = memcpy_s(transpose_perm_addr, free_axes_size, free_axes.data(), free_axes_size);
      if (ret != EOK) {
        MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", memcpy error, errorno: " << ret;
      }
    }

    (transpose_perm_addr + free_axes.size())[0] = contraction_axis0;
    (transpose_perm_addr + free_axes.size())[1] = contraction_axis1;

    new_shape_addr[0] = prod_free;
    new_shape_addr[1] = prod_contraction;
  } else {
    transpose_perm_addr[0] = contraction_axis0;
    transpose_perm_addr[1] = contraction_axis1;
    auto free_axes_size = sizeof(T) * free_axes.size();
    error_t ret = EOK;
    if (free_axes_size != 0) {
      ret = memcpy_s(transpose_perm_addr + 2, free_axes_size, free_axes.data(), free_axes_size);
      if (ret != EOK) {
        MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", memcpy error, errorno: " << ret;
      }
    }
    new_shape_addr[0] = prod_contraction;
    new_shape_addr[1] = prod_free;
  }

  auto free_dims_size = sizeof(T) * free_dims.size();
  if (free_dims_size != 0) {
    auto ret = memcpy_s(free_dims_addr, free_dims_size, free_dims.data(), free_dims_size);
    if (ret != EOK) {
      MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", memcpy for free_dims error, errorno: " << ret;
    }
  }
  MS_LOG(ERROR) << "new_shape:" << new_shape_addr[0] << ", " << new_shape_addr[1];
  MS_LOG(ERROR) << "perm:" << transpose_perm_addr[0] << ", " << transpose_perm_addr[1] << ", " << transpose_perm_addr[2];
  MS_LOG(ERROR) << "freedim:" << free_dims_addr[0] << ", size:" << free_dims_size;
  return true;
}

std::vector<std::pair<KernelAttr, CalcNewShapeCpuKernelMod::CalcNewShapeFunc>> CalcNewShapeCpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kObjectTypeTuple, kNumberTypeInt32).AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
               .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32).AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32).AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &CalcNewShapeCpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr().AddInputAttr(kObjectTypeTuple, kNumberTypeInt64).AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
               .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64).AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64).AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &CalcNewShapeCpuKernelMod::LaunchKernel<int64_t>},
};

std::vector<KernelAttr> CalcNewShapeCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, CalcNewShapeFunc> &item) { return item.first; });

  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, CalcNewShape, CalcNewShapeCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
