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

#include "plugin/device/cpu/kernel/layer_norm_cpu_kernel.h"
#include "kernel/common_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kLayerNormInputsNum = 3;
constexpr size_t kLayerNormOutputsNum = 3;
}  // namespace

bool LayerNormCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  dtype_ = inputs[0]->GetDtype();
  batch_rank_ = base_operator->get_batch_rank();
  auto x_shape = inputs[0]->GetShapeVector();

  auto begin_norm_axis_ptr = base_operator->GetAttr("begin_norm_axis");
  MS_EXCEPTION_IF_NULL(begin_norm_axis_ptr);
  auto begin_norm_axis = GetValue<int64_t>(begin_norm_axis_ptr);

  auto begin_params_axis_ptr = base_operator->GetAttr("begin_params_axis");
  MS_EXCEPTION_IF_NULL(begin_params_axis_ptr);
  auto begin_params_axis = GetValue<int64_t>(begin_params_axis_ptr);

  for (size_t i = 0; i < longToSize(batch_rank_); i++) {
    batch_size_ *= x_shape[i];
  }

  if (begin_norm_axis < 0) {
    begin_norm_axis += (SizeToLong(x_shape.size()) - batch_rank_);
  }
  if (begin_params_axis < 0) {
    begin_params_axis += (SizeToLong(x_shape.size()) - batch_rank);
  }
  for (size_t i = batch_rank_; i < LongToSize(begin_norm_axis) + LongToSize(batch_rank_); i++) {
    block_num_ *= x_shape[i];
  }
  for (size_t i = LongToSize(begin_norm_axis) + LongToSize(batch_rank_); i < x_shape.size(); i++) {
    block_size_ *= x_shape[i];
  }
  for (size_t i = LongToSize(begin_params_axis) + LongToSize(batch_rank_); i < x_shape.size(); i++) {
    param_num_ *= x_shape[i];
  }
  if (block_num_ == 0 || block_size_ == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of 'input_x' must be at least 1, but got "
                      << Vector2Str(x_shape);
  }
  return True;
}

int LayerNormCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                  const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs,
                                  const std::map<uint32_t, tensor::TensorPtr> &others) {
  int ret = NativeCpuKernelMod::Resize(base_operator, inputs, outputs, others);
  if (ret != 0) {
    MS_LOG(WARNING) << kernel_name_ << "resize failed";
    return ret;
  }
  return KRET_OK;
}

bool LayerNormCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                   const std::vector<kernel::AddressPtr> &,
                                   const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kLayerNormInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kLayerNormOutputsNum, kernel_name_);
  if (dtype_ == kNumberTypeFloat16) {
    LaunchKernel<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32 || dtype_ == kNumberTypeFloat64) {
    LaunchKernel<float>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dtype of 'input_x' must be float16, float32, or float64, but got " << dtype_;
  }
  return true;
}

template <typename T>
void LayerNormCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &outputs) {
  size_t f_size = sizeof(T);
  if (inputs[1]->size != batch_size_ * f_size * param_num_ || inputs[2]->size != batch_size * f_size * param_num_) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the product of gamma and beta's shape must be " << param_num_;
  }
  if (outputs[1]->size != batch_size_ * f_size * block_num_ || outputs[2]->size != batch_size * f_size * block_num_) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the product of mean and var's shape must be " << block_num_;
  }
  auto x = reinterpret_cast<T *>(inputs[0]->addr);
  auto gamma = reinterpret_cast<T *>(inputs[1]->addr);
  auto beta = reinterpret_cast<T *>(inputs[2]->addr);
  auto y = reinterpret_cast<T *>(outputs[0]->addr);
  auto mean = reinterpret_cast<T *>(outputs[1]->addr);
  auto var = reinterpret_cast<T *>(outputs[2]->addr);
  size_t thread_num = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  if (block_num_ * batch_size_ < thread_num) {
    thread_num = block_num_ * batch_size_;
  }
  std::vector<common::Task> tasks;
  tasks.reserve(thread_num);
  auto task = [this, &x, &gamma, &beta, &y, &mean, &var, thread_num](size_t start) {
    for (size_t c = 0; c < ceil(static_cast<double>(block_num_ * batch_size_) / thread_num); ++c) {
      if (c * thread_num + start >= block_num_ * batch_size_) {
        continue;
      }
      size_t i = c * thread_num + start;
      T sum = (T)0.0;
      T square_sum = (T)0.0;
      for (size_t j = i * block_size_; j < (i + 1) * block_size_; ++j) {
        sum += x[j];
        square_sum += x[j] * x[j];
      }
      T block_mean = sum / static_cast<T>(block_size_);
      T block_var = square_sum / static_cast<T>(block_size_) - block_mean * block_mean;
      auto gamma_tmp = gamma + i / block_num_ * param_num_;
      auto beta_tmp = beta + i / block_num_ * param_num_;
      for (size_t j = i * block_size_; j < (i + 1) * block_size_; ++j) {
        auto param_shift = j % param_num_;
        y[j] = (x[j] - block_mean) / (T)std::sqrt(static_cast<double>(block_var) + eps_) * gamma_tmp[param_shift] +
               beta_tmp[param_shift];
      }
      mean[i] = block_mean;
      var[i] = block_var;
    }
  };
  for (size_t i = 0; i < thread_num; ++i) {
    auto block = [&, i]() {
      task(i);
      return common::SUCCESS;
    };
    (void)tasks.emplace_back(block);
  }
  ParallelLaunch(tasks);
}

std::vector<KernelAttr> LayerNormCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, LayerNorm, LayerNormCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
