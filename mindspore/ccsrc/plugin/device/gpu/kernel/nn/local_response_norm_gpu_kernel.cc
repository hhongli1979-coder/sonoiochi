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

#include "plugin/device/gpu/kernel/nn/local_response_norm_gpu_kernel.h"

namespace mindspore {
namespace kernel {
using KernelRunFunc = LocalResponseNormGpuKernelMod::KernelRunFunc;

bool LocalResponseNormGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  PrimitivePtr prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);
  kernel_name_ = prim->name();
  if (inputs.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs must be 1, but got " << inputs.size();
  }
  if (outputs.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs must be 1, but got " << outputs.size();
  }

  depth_radius_ = static_cast<int>(GetValue<int64_t>(prim->GetAttr("depth_radius")));
  bias_ = GetValue<float>(prim->GetAttr("bias"));
  alpha_ = GetValue<float>(prim->GetAttr("alpha"));
  beta_ = GetValue<float>(prim->GetAttr("beta"));
  use_native_ = false;
  const unsigned int lrnN = 2 * depth_radius_ + 1;
  if (lrnN < CUDNN_LRN_MIN_N || lrnN > CUDNN_LRN_MAX_N || bias_ < CUDNN_LRN_MIN_K || beta_ < CUDNN_LRN_MIN_BETA) {
    use_native_ = true;
  }
  return true;
}

int LocalResponseNormGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs,
                                          const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost); ret != KRET_OK) {
    return ret;
  }
  ResetResource();
  auto shape_signed = inputs[0]->GetShapeVector();
  auto input_shape = Convert2SizeTClipNeg(shape_signed);
  is_null_input_ = CHECK_SHAPE_NULL(input_shape, kernel_name_, "input");
  if (is_null_input_) {
    return KRET_OK;
  }
  if (input_shape.size() != 4) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of input must be 4, but got "
                      << input_shape.size();
  }

  num_elements_ = 1;
  for (auto x : input_shape) {
    input_shape_.push_back(x);
    num_elements_ *= x;
  }
  transpose_shape_.push_back(input_shape_[0]);
  transpose_shape_.push_back(input_shape_[2]);
  transpose_shape_.push_back(input_shape_[3]);
  transpose_shape_.push_back(input_shape_[1]);

  return KRET_OK;
}

template <typename T>
bool LocalResponseNormGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                 const std::vector<AddressPtr> &workspace,
                                                 const std::vector<AddressPtr> &outputs) {
  // get device buffer ptr
  T *input = GetDeviceAddress<T>(inputs, 0);
  T *output = GetDeviceAddress<T>(outputs, 0);
  // get input size

  std::vector<size_t> to_nhwc_axis = {0, 2, 3, 1};
  std::vector<size_t> to_nchw_axis = {0, 3, 1, 2};
  const size_t shape_size = 4 * sizeof(size_t);
  size_t *ws_input_shape = GetDeviceAddress<size_t>(workspace, 0);
  size_t *ws_transpose_shape = GetDeviceAddress<size_t>(workspace, 1);
  size_t *ws_to_nhwc_axis = GetDeviceAddress<size_t>(workspace, 2);
  size_t *ws_to_nchw_axis =

    GetDeviceAddress<size_t>(workspace, 3);
  T *ws_x = GetDeviceAddress<T>(workspace, 4);
  T *ws_y = GetDeviceAddress<T>(workspace, 5);
  float *ws_scale = GetDeviceAddress<float>(workspace, 6);

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(ws_input_shape, &input_shape_[0], shape_size, cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr_)),
    "cudaMemcpyAsync input_shape_ failed");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(ws_transpose_shape, &transpose_shape_[0], shape_size, cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr_)),
    "cudaMemcpyAsync transpose_shape_ failed");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(ws_to_nhwc_axis, &to_nhwc_axis[0], shape_size, cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr_)),
    "cudaMemcpyAsync to_nhwc_axis failed");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(ws_to_nchw_axis, &to_nchw_axis[0], shape_size, cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr_)),
    "cudaMemcpyAsync to_nchw_axis failed");

  CalNCHW2NHWCInterface(num_elements_, 4, input, &input_shape_[0], &to_nhwc_axis[0], ws_input_shape, ws_to_nhwc_axis,
                        ws_x, reinterpret_cast<cudaStream_t>(stream_ptr_));

  CalLocalResponseNormNHWC(ws_x, depth_radius_, bias_, alpha_, beta_, transpose_shape_[3], num_elements_, ws_scale,
                           ws_y, reinterpret_cast<cudaStream_t>(stream_ptr_));

  CalNHWC2NCHWInterface(num_elements_, 4, ws_y, &transpose_shape_[0], &to_nchw_axis[0], ws_transpose_shape,
                        ws_to_nchw_axis, output, reinterpret_cast<cudaStream_t>(stream_ptr_));

  return true;
}

#define DTYPE_REGISTER_ATTR(INPUT, OUTPUT, T) \
  { KernelAttr().AddInputAttr(INPUT).AddOutputAttr(OUTPUT), &LocalResponseNormGpuKernelMod::LaunchKernel<T> }

const std::vector<std::pair<KernelAttr, KernelRunFunc>> &LocalResponseNormGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, KernelRunFunc>> func_list = {
    DTYPE_REGISTER_ATTR(kNumberTypeFloat32, kNumberTypeFloat32, float),
    DTYPE_REGISTER_ATTR(kNumberTypeFloat16, kNumberTypeFloat16, half)};

  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, LRN, LocalResponseNormGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
