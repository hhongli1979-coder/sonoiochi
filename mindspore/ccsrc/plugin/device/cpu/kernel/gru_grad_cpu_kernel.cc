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

#include "plugin/device/cpu/kernel/gru_grad_cpu_kernel.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>
#include <cmath>

#include "mindspore/core/ops/grad/gru_v2_grad.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"
namespace mindspore {
namespace kernel {
namespace {
constexpr auto kReluGradV2 = "GRUGradV2";
constexpr const size_t kGRUGradV2InputsNum = 6;
constexpr const size_t kGRUGradV2OutputsNum = 7;
}  // namespace

bool GRUGradV2CpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::GRUV2Grad>(base_operator);
  MS_ERROR_IF_NULL_W_RET_VAL(kernel_ptr, false);
  kernel_name_ = kernel_ptr->name();
  if (inputs.size() != kGRUGradV2InputsNum || outputs.size() != kGRUGradV2OutputsNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input and output size must be " << kGRUGradV2InputsNum << " and "
                  << kGRUGradV2OutputsNum << ", but got " << inputs.size() << " and " << outputs.size();
    return false;
  }

  auto kernel_ptr = std::dynamic_pointer_cast<ops::GRUV2Grad>(base_operator);
  if (!kernel_ptr) {
    MS_LOG(ERROR) << "Cast GRUV2 ops failed!";
    return false;
  }
  // false
  bidirectional_ = kernel_ptr->get_bidirectional();
  // 10
  input_size_ = kernel_ptr->get_input_size();
  // 3
  hidden_size_ = kernel_ptr->get_hidden_size();
  // 1
  num_layers_ = kernel_ptr->get_num_layers();
  // true
  has_bias_ = kernel_ptr->get_has_bias();
  constexpr int kBidirectional = 2;
  num_directions_ = 1;
  if (bidirectional_) {
    num_directions_ = kBidirectional;
  }
  // gate_size = 3* 3 = 9
  const int gate_size = kGateNum * hidden_size_;
  if (num_layers_ <= 0) {
    MS_LOG(EXCEPTION) << "Layers must be greater than zero!";
  }
  if (num_layers_ > kMaxGRULayer) {
    MS_LOG(EXCEPTION) << "Layers must be lower than 100!";
  }
  for (int i = 0; i < num_layers_; ++i) {
    weight_size_ += gate_size * (i == 0 ? input_size_ : hidden_size_ * num_directions_);
    weight_h_size_ += gate_size * hidden_size_;
  }
  // weight_size = 9*10
  weight_size_ = weight_size_ * num_directions_;
  // weight_h_size = 9*3
  weight_h_size_ = weight_h_size_ * num_directions_;

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto pair = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!pair.first) {
    MS_LOG(ERROR) << "'" << kernel_name_ << "' does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[pair.second].second;
  return true;
}

std::vector<std::pair<KernelAttr, GRUGradV2CpuKernelMod::GRUGradV2LaunchFunc>> GRUGradV2CpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)   // input （5，3，10）
     .AddInputAttr(kNumberTypeFloat32)   // h  initial state （1，3，3）  9个
     .AddInputAttr(kNumberTypeFloat32)   // w  （135,1,1)
     .AddInputAttr(kNumberTypeFloat32)   // output  (5,3,3)
     .AddInputAttr(kNumberTypeFloat32)   // h_n  {1,3,3}
     .AddOutputAttr(kNumberTypeFloat32)  // di
     .AddOutputAttr(kNumberTypeFloat32)  // dh
     .AddOutputAttr(kNumberTypeFloat32)  // dw_ih
     .AddOutputAttr(kNumberTypeFloat32)  // dw_hh
     .AddOutputAttr(kNumberTypeFloat32)  // d_bias
     .AddOutputAttr(kNumberTypeFloat32),
   &GRUGradV2CpuKernelMod::LaunchKernel<float>}};

template <typename T>
bool GRUGradV2CpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &workspace,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  // TODO(yangluhang): ops impl
  return true;
}

std::vector<KernelAttr> GRUGradV2CpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, GRUGradV2LaunchFunc> &pair) { return pair.first; });
  return support_list;
}

int GRUGradV2CpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs,
                                  const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = 0;
  if ((ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost)) != 0) {
    return ret;
  }
  // TODO(yangluhang): ops impl
  return 0;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, GRUV2Grad, GRUGradV2CpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
