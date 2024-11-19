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

#include "kernel/cpu/pool_and_tile_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "mindspore/ops/infer/pool_and_tile.h"
#include "nnacl/errorcode.h"
#include "nnacl/fp32/reduce_fp32.h"

namespace mindspore {
namespace kernel {
bool PoolAndTileCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);

  if (primitive_->HasAttr("drop_last")) {
    drop_last_ = GetValue<bool>(primitive_->GetAttr("drop_last"));
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;

  x_shape_.clear();
  length_map_shape_.clear();
  x_shape_ = inputs[0]->GetShapeVector();
  x_dtype_ = inputs.at(kIndex0)->dtype_id();
  length_map_shape_ = inputs[1]->GetShapeVector();
  return true;
}

int PoolAndTileCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
  if (auto ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  workspace_size_list_.clear();
  size_t type_size = GetTypeByte(TypeIdToType(x_dtype_));
  row_size_ = type_size * LongToSize(x_shape_[1]);
  for (int64_t i = 0; i < length_map_shape_[0]; ++i) {
    workspace_size_list_.emplace_back(row_size_);
  }
  return KRET_OK;
}

template <typename T>
bool PoolAndTileCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                           const std::vector<kernel::KernelTensor *> &workspace,
                                           const std::vector<kernel::KernelTensor *> &outputs) {
  auto *input_x = reinterpret_cast<T *>(inputs[0]->device_ptr());
  auto *length_map = reinterpret_cast<int64_t *>(inputs[1]->device_ptr());
  // lenght_map [begin_0, begin_1, end_0, end_1, mutiples_0, multiples_1]
  auto *output = reinterpret_cast<T *>(outputs[0]->device_ptr());
  std::vector<T *> workspace_list;
  for (size_t i = 0; i < workspace.size(); ++i) {
    workspace_list.emplace_back(reinterpret_cast<T *>(workspace[i]->device_ptr()));
  }

  auto task_reduce = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      size_t start_idx = length_map[i * length_map_shape_[1]];
      size_t compute_per_slice = length_map[i * length_map_shape_[1] + kReduceIdx];
      int ret = ReduceSumDim2Axis0(x_shape_[1], x_shape_[1], compute_per_slice, input_x + start_idx * x_shape_[1],
                                   workspace_list[i]);
      if (ret != NNACL_OK) {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', ReduceSumDim2Axis0 failed. Error no: " << ret;
      }
      T avg_ele = static_cast<T>(compute_per_slice);
      for (int64_t j = 0; j < x_shape_[1]; ++j) {
        workspace_list[i][j] /= avg_ele;
      }
    }
  };
  if (drop_last_) {
    ParallelLaunchAutoSearch(task_reduce, length_map_shape_[0] - 1, this, &parallel_search_info_);
  } else {
    ParallelLaunchAutoSearch(task_reduce, length_map_shape_[0], this, &parallel_search_info_);
  }

  // Tiling
  auto length_map_steps = ComputeTileSteps(length_map);
  auto task_tile = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      for (int64_t j = 0; j < length_map_steps[i].second; ++j) {
        int ret =
          memcpy_s(output + (length_map_steps[i].first + j) * x_shape_[1], row_size_, workspace_list[i], row_size_);
        if (ret != EOK) {
          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', memcpy_s failed. Error no: " << ret;
        }
      }
    }
  };
  if (drop_last_) {
    ParallelLaunchAutoSearch(task_tile, length_map_shape_[0] - 1, this, &parallel_search_info_);
    size_t set_zero_size = length_map_steps[length_map_shape_[0] - 1].second * row_size_;
    int ret = memset_s(output + length_map_steps[length_map_shape_[0] - 1].first * x_shape_[1], set_zero_size, 0,
                       set_zero_size);
    if (ret != EOK) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', memset_s failed. Error no: " << ret;
    }
  } else {
    ParallelLaunchAutoSearch(task_tile, length_map_shape_[0], this, &parallel_search_info_);
  }

  return true;
}

// compute the start and length for each slice.
std::vector<std::pair<int64_t, int64_t>> PoolAndTileCpuKernelMod::ComputeTileSteps(int64_t *length_map) {
  int64_t start = 0;
  std::vector<std::pair<int64_t, int64_t>> length_map_steps;
  length_map_steps.reserve(length_map_shape_[0]);
  for (int64_t i = 0; i < length_map_shape_[0]; ++i) {
    int64_t length = length_map[kTileIdx + i * length_map_shape_[1]];
    length_map_steps.emplace_back(std::pair<int64_t, int64_t>{start, length});
    start += length;
  }
  return length_map_steps;
}

std::vector<std::pair<KernelAttr, PoolAndTileCpuKernelMod::PoolAndTileFunc>> PoolAndTileCpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat32),
   &PoolAndTileCpuKernelMod::LaunchKernel<float>}};

std::vector<KernelAttr> PoolAndTileCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, PoolAndTileFunc> &pair) { return pair.first; });

  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, PoolAndTile, PoolAndTileCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
