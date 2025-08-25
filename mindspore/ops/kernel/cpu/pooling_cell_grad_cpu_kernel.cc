/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/pooling_cell_grad_cpu_kernel.h"
#include "nnacl/fp32/reduce_fp32.h"

#include "nnacl/errorcode.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kPoolingCellGradInputsNum = 3;
constexpr size_t kPoolingCellGradOutputsNum = 1;
constexpr size_t kLengthMapIndex = 2;
}  // namespace

bool PoolingCellGradCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  last_dim_ = inputs[0]->GetShapeVector()[1];
  length_map_shape_ = inputs[kLengthMapIndex]->GetShapeVector();
  return true;
}

bool PoolingCellGradCpuKernelMod::Launch(const std::vector<kernel::KernelTensor *> &inputs,
                                         const std::vector<kernel::KernelTensor *> & /* workspace */,
                                         const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kPoolingCellGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kPoolingCellGradOutputsNum, kernel_name_);
  auto dout = reinterpret_cast<float *>(inputs[0]->device_ptr());
  auto length_map = reinterpret_cast<int64_t *>(inputs[kLengthMapIndex]->device_ptr());
  auto dx = reinterpret_cast<float *>(outputs[0]->device_ptr());
  if (memset_s(dx, outputs[0]->size(), 0, outputs[0]->size()) != EOK) {
    MS_LOG(EXCEPTION) << "For PoolingCellGrad, memset outputs to 0 failed.";
  }

  const int64_t len_pos = 2;
  const int64_t multiple_pos = 4;
  const size_t copy_size = last_dim_ * sizeof(float);
  std::atomic<bool> ret = true;
  auto task = [this, len_pos, multiple_pos, &dout, &length_map, &dx, &ret, &copy_size](size_t start, size_t end) {
    for (int64_t i = SizeToLong(start); i < SizeToLong(end); i++) {
      int64_t start_a = 0;
      int64_t start_b = 0;
      for (int64_t j = 0; j < i; j++) {
        start_a += length_map[j * length_map_shape_[1] + len_pos] * last_dim_;
        start_b += length_map[j * length_map_shape_[1] + multiple_pos] * last_dim_;
      }
      int64_t len_a = length_map[i * length_map_shape_[1] + len_pos];
      int64_t len_b = length_map[i * length_map_shape_[1] + multiple_pos];

      if (ReduceSumDim2Axis0(last_dim_, last_dim_, len_b, dout + start_b, dx + start_a) != NNACL_OK) {
        MS_LOG(ERROR) << "For PoolingCellGrad, reduce sum failed.";
        ret = false;
        return;
      }
      if (len_a < 1) {
        return;
      }
      for (int64_t j = 0; j < last_dim_; j++) {
        dx[start_a + j] /= len_a;
      }
      for (int64_t j = 1; j < len_a; j++) {
        if (memcpy_s(dx + start_a + j * last_dim_, copy_size, dx + start_a, copy_size) != EOK) {
          ret = false;
          MS_LOG(ERROR) << "For PoolingCellGrad, memcpy failed.";
          return;
        }
      }
    }
  };
  ParallelLaunchAutoSearch(task, length_map_shape_[0] - 1, this, &parallel_search_info_);
  if (!ret) {
    MS_LOG(EXCEPTION) << "For PoolingCellGrad, launch kernel failed.";
  }
  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, PoolingCellGrad, PoolingCellGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
