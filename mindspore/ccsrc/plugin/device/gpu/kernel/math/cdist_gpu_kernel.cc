/**
 * Copyright 2022Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/arrays/cdist_gpu_kernel.h"
#include <utility>
#include <algorithm>
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))

namespace mindspore {
namespace kernel {
bool CdistGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                            const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr_ = std::dynamic_pointer_cast<ops::Cdist>(base_operator);
  kernel_name_ = kernel_ptr_->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the kernel type should be in [float16, float32, double], but got:
                     " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;
  std::vector<int64_t> x_shape = std::vector<int64_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  std::vector<int64_t> y_shape = std::vector<int64_t>(inputs.at(kIndex1)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex1)->GetDeviceShapeAdaptively().end());
  std::vector<int64_t> p_shape = std::vector<int64_t>(inputs.at(kIndex2)->GetDeviceShapeAdaptively().begin(),
                                                          inputs.at(kIndex2)->GetDeviceShapeAdaptively().end());
  auto in_shape_size = x_shape.size();
//  if (y_shape.size() != in_shape_size || in_shape_size < 2) {
//    MS_LOG(ERROR) << "invalid input shape, input0 shape size " << in_shape_size << ", input1 shape size "
//                  << in_shape1.size() << ", kernel_name_ " << kernel_name_;
//    return KRET_RESIZE_FAILED;
//  }
  p_ = kernel_ptr_->get_p();

  unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  InitSizeLists();
  if (!is_input_dynamic_shape_.has_value()) {
    bool is_input_dynamic_shape = false;
    for (const auto &input : inputs) {
      auto input_shape_d = input->GetShapeVector();
      if (std::any_of(input_shape_d.begin(), input_shape_d.end(), [](int64_t dim) { return dim < 0; })) {
        is_input_dynamic_shape = true;
        break;
      }
    }
    is_input_dynamic_shape_ = is_input_dynamic_shape;
  }
  return true;
}

int CdistGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs,
                             const std::map<uint32_t, tensor::TensorPtr> &) {
  for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  if (is_input_dynamic_shape_.has_value() && is_input_dynamic_shape_.value()) {
    DestroyResource();
    ResetResource();
    if (!Init(base_operator, inputs, outputs)) {
      return KRET_RESIZE_FAILED;
    }
  }
  std::vector<int64_t> in_shape0 = inputs[0]->GetShapeVector();
  std::vector<int64_t> in_shape1 = inputs[1]->GetShapeVector();
  std::vector<int64_t> output_shape = outputs[0]->GetShapeVector();
  x_size_ = std::accumulate(in_shape0.begin(), in_shape0.end(), 1, std::multiplies<int64_t>());
  y_size_ = std::accumulate(in_shape1.begin(), in_shape1.end(), 1, std::multiplies<int64_t>());
  out_size_ = std::accumulate(output_shape.begin(), output_shape.end(), 1, std::multiplies<int64_t>());
  auto in_shape_size = in_shape0.size();
  if (in_shape1.size() != in_shape_size || in_shape_size < 2) {
    MS_LOG(ERROR) << "invalid input shape, input0 shape size " << in_shape_size << ", input1 shape size "
                  << in_shape1.size() << ", kernel_name_ " << kernel_name_;
    return KRET_RESIZE_FAILED;
  }
  batch_ = 0;
  for (size_t i = 0; i < in_shape_size - 2; i++) {
    batch_ += in_shape0[i];
  }
  batch_ = (batch_ <= 0) ? 1 : batch_;
  r0_ = in_shape0[in_shape_size - 2];
  m_ = in_shape0[in_shape_size - 1];
  r1_ = in_shape1[in_shape_size - 2];
  thread_num_ = std::min(static_cast<size_t>(batch_), pool_->GetKernelThreadNum());

  return KRET_OK;
}

template <typename T>
bool CdistGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                    const std::vector<AddressPtr> &outputs) {
  T *in_data0_ = GetDeviceAddress<T>(inputs, 0);
  T *in_data1_ = GetDeviceAddress<T>(inputs, 1);
  T *out_data_ = GetDeviceAddress<T>(outputs, 0);

  auto batch_per_thread = UP_DIV(batch_, thread_num_);
  int64_t start = batch_per_thread * device_id_;
  int64_t end = start + batch_per_thread;
  end = std::min(end, batch_);

  const auto *in_data0 = reinterpret_cast<T *>(in_data0_) + start * r0_ * m_;
  const auto *in_data1 = reinterpret_cast<T *>(in_data1_) + start * r1_ * m_;
  auto *out_data = reinterpret_cast<T *>(out_data_) + start * r0_ * r1_;
  CalCdist(out_size_, *in_data0_, *in_data1_, *out_data_, r0_, r1_, m_, p_, start, end, device_id_,
           reinterpret_cast<cudaStream_t>(cuda_stream_));
// const size_t size, Tensor& result, const Tensor& x1, const Tensor& x2, double p,
//                                    const uint32_t &device_id, cudaStream_t cuda_stream);
  return true;
}

std::vector<std::pair<KernelAttr, TriuGpuKernelMod::TriuFunc>> CdistGpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &CdistGpuKernelMod::LaunchKernel<half>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &CdistGpuKernelMod::LaunchKernel<float>}};
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &CdistGpuKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> CdistGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, CdistFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Cdist, CdistGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
