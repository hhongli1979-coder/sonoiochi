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

#include "plugin/device/gpu/kernel/math/gumbel_softmax_gpu_kernel.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include <memory>
#include "include/curand.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "mindspore/core/ops/gumbel_softmax.h"
#include "abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/gumbel_softmax_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/transpose_impl.cuh"
#include "plugin/device/gpu/hal/device/gpu_common.h"

namespace mindspore {
namespace kernel {

bool GumbelSoftmaxGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs) {
  ResetResource();
  kernel_name_ = base_operator->name();
  if (inputs.size() != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the number of inputs must be 1, but got " << inputs.size();
    return false;
  }
  if (outputs.size() != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the number of outputs must be 1, but got " << outputs.size();
    return false;
  }

  auto input_shape = inputs[0]->GetShapeVector();
  (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(input_shape_), LongToSize);

  auto kernel_ptr = std::make_shared<ops::GumbelSoftmax>(base_operator->GetPrim());
  tau_ = kernel_ptr->get_tau();
  hard_ = kernel_ptr->get_hard();
  int64_t dim = kernel_ptr->get_dim();
  if (dim < 0) {
    dim_ = static_cast<size_t>(dim + static_cast<int64_t>(input_shape.size()));
  } else {
    dim_ = static_cast<size_t>(dim);
  }
  if (tau_ < 1e-6) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the value of 'tau' must be positive, but got " << tau_;
    return false;
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;

  cudnn_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&input_descriptor_),
                                      "create input_descriptor failed");
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&output_descriptor_),
                                      "create output_descriptor failed");
  auto ret = Resize(base_operator, inputs, outputs, {});
  if (ret != KRET_OK) {
    return false;
  }
  return true;
}

int GumbelSoftmaxGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                      const std::vector<KernelTensorPtr> &outputs,
                                      const std::map<uint32_t, tensor::TensorPtr> &) {
  if (inputs.size() != 1 || outputs.size() != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_
                  << "', the inputs num and outputs num must be 1, but got inputs num: " << inputs.size()
                  << ", outputs num: " << outputs.size();
    return KRET_RESIZE_FAILED;
  }
  auto ret = KernelMod::Resize(base_operator, inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  workspace_size_list_.clear();
  input_shape_.clear();
  size_t type_size = GetTypeByte(TypeIdToType(inputs[0]->GetDtype()));
  auto input_shape = inputs[0]->GetShapeVector();
  (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(input_shape_), LongToSize);
  size_t tensor_size = input_shape_.empty() ? type_size
                                            : std::accumulate(input_shape_.begin(), input_shape_.end(), type_size,
                                                              std::multiplies<size_t>());
  tensor_size = std::max(tensor_size, type_size);

  shape_size_ = input_shape_.size() * sizeof(size_t);

  workspace_size_list_.emplace_back(tensor_size);
  workspace_size_list_.emplace_back(sizeof(curandState));
  if (!hard_ && dim_ != input_shape_.size() - 1) {
    workspace_size_list_.emplace_back(shape_size_);
    workspace_size_list_.emplace_back(shape_size_);
    workspace_size_list_.emplace_back(shape_size_);
    workspace_size_list_.emplace_back(tensor_size);
    workspace_size_list_.emplace_back(tensor_size);
  }

  cudnnDataType_t cudnn_data_type;
  if (!GetCudnnDataType(TypeIdLabel(inputs[0]->GetDtype()), &cudnn_data_type)) {
    MS_LOG(ERROR) << "get cudnn datatype failed.";
    return KRET_RESIZE_FAILED;
  }
  size_t batch_size = 1;
  for (size_t i = 0; i < input_shape_.size(); ++i) {
    if (i != dim_) {
      batch_size *= input_shape_[i];
    }
  }
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
    cudnnSetTensor4dDescriptor(input_descriptor_, CUDNN_TENSOR_NCHW, cudnn_data_type, SizeToInt(batch_size),
                               SizeToInt(input_shape_[dim_]), SizeToInt(1), SizeToInt(1)),
    "set input_descriptor failed");
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(

    cudnnSetTensor4dDescriptor(output_descriptor_, CUDNN_TENSOR_NCHW, cudnn_data_type, SizeToInt(batch_size),
                               SizeToInt(input_shape_[dim_]), SizeToInt(1), SizeToInt(1)),
    "set output_descriptor failed");
  return KRET_OK;
}

void GumbelSoftmaxGpuKernelMod::ResetResource() noexcept {
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

template <typename T>
bool GumbelSoftmaxGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                             const std::vector<AddressPtr> &workspace,
                                             const std::vector<AddressPtr> &outputs) {
  T *input = GetDeviceAddress<T>(inputs, kIndex0);
  T *output = GetDeviceAddress<T>(outputs, kIndex0);
  T *gumbels = GetDeviceAddress<T>(workspace, kIndex0);
  curandState *devStates = reinterpret_cast<curandState *>(GetDeviceAddress<void *>(workspace, kIndex1));

  // set output to zero
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemset(output, 0, outputs.at(kIndex0)->size),
                                    "For GumbelSoftmaxGpuKernelMod failed to cudaMemset");
  // calculate gumbels, todo::add seed
  int seed = 0;
  T tau = static_cast<T>(tau_);
  GumbelForward(seed, input, tau, devStates, count_, gumbels, device_id_, reinterpret_cast<cudaStream_t>(cuda_stream_));
  if (hard_) {
    // onehot
    size_t bound = input_shape_[dim_];
    size_t outer_size =
      std::accumulate(input_shape_.begin(), input_shape_.begin() + dim_, 1, std::multiplies<size_t>());
    size_t inner_size =
      std::accumulate(input_shape_.begin() + dim_ + 1, input_shape_.end(), 1, std::multiplies<size_t>());
    TransToOnehotForward(gumbels, bound, outer_size, inner_size, output, device_id_,
                         reinterpret_cast<cudaStream_t>(cuda_stream_));
  } else {
    // softmax
    const float alpha = 1;
    const float beta = 0;
    cudnnSoftmaxAlgorithm_t algo = CUDNN_SOFTMAX_ACCURATE;
    cudnnSoftmaxMode_t mode = CUDNN_SOFTMAX_MODE_INSTANCE;
    if (dim_ == input_shape_.size() - 1) {
      CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnSoftmaxForward(cudnn_handle_, algo, mode, &alpha, input_descriptor_,
                                                              gumbels, &beta, output_descriptor_, output),
                                          "cudnnSoftmaxForward failed");
    } else {
      std::vector<size_t> transpose_shape = input_shape_;
      std::vector<size_t> transpose_axis(input_shape_.size());
      transpose_shape[dim_] = input_shape_[input_shape_.size() - 1];
      transpose_shape[input_shape_.size() - 1] = input_shape_[dim_];
      std::iota(transpose_axis.begin(), transpose_axis.end(), 0);
      transpose_axis[dim_] = input_shape_.size() - 1;
      transpose_axis[input_shape_.size() - 1] = dim_;

      size_t *input_shape_device = GetDeviceAddress<size_t>(workspace, 2);
      size_t *transpose_shape_device = GetDeviceAddress<size_t>(workspace, 3);
      size_t *transpose_axis_device = GetDeviceAddress<size_t>(workspace, 4);
      T *transpose_input_addr = GetDeviceAddress<T>(workspace, 5);
      T *transpose_output_addr = GetDeviceAddress<T>(workspace, 6);
      CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
        cudaMemcpyAsync(input_shape_device, &input_shape_[0], shape_size_, cudaMemcpyHostToDevice,
                        reinterpret_cast<cudaStream_t>(cuda_stream_)),
        "cudaMemcpyAsync input_shape failed");
      CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
        cudaMemcpyAsync(transpose_shape_device, &transpose_shape[0], shape_size_, cudaMemcpyHostToDevice,
                        reinterpret_cast<cudaStream_t>(cuda_stream_)),
        "cudaMemcpyAsync input_shape failed");
      CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
        cudaMemcpyAsync(transpose_axis_device, &transpose_axis[0], shape_size_, cudaMemcpyHostToDevice,
                        reinterpret_cast<cudaStream_t>(cuda_stream_)),
        "cudaMemcpyAsync input_axis failed");
      CalTranspose(count_, gumbels, input_shape_device, transpose_axis_device, shape_size_, transpose_input_addr,
                   reinterpret_cast<cudaStream_t>(cuda_stream_));
      CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
        cudnnSoftmaxForward(cudnn_handle_, algo, mode, &alpha, input_descriptor_, transpose_input_addr, &beta,
                            output_descriptor_, transpose_output_addr),
        "cudnnSoftmaxForward failed");
      CalTranspose(count_, transpose_output_addr, transpose_shape_device, transpose_axis_device, shape_size_, output,
                   reinterpret_cast<cudaStream_t>(cuda_stream_));
    }
  }
  return true;
}

std::vector<std::pair<KernelAttr, GumbelSoftmaxGpuKernelMod::GumbelSoftmaxFunc>> GumbelSoftmaxGpuKernelMod::func_list_ =
  {{KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
    &GumbelSoftmaxGpuKernelMod::LaunchKernel<half>},
   {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
    &GumbelSoftmaxGpuKernelMod::LaunchKernel<float>},
   {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
    &GumbelSoftmaxGpuKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> GumbelSoftmaxGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, GumbelSoftmaxFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, GumbelSoftmax, GumbelSoftmaxGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
