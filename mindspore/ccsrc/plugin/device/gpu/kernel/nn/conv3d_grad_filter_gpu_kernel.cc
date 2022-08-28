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

#include "plugin/device/gpu/kernel/nn/conv3d_grad_filter_gpu_kernel.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include <memory>
#include "abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/pad_impl.cuh"

namespace mindspore {
namespace kernel {

bool Conv3dGradFilterGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                        const std::vector<KernelTensorPtr> &inputs,
                                        const std::vector<KernelTensorPtr> &outputs) {
  constexpr int INPUT_NUM_TWO = 2;
  constexpr int INPUT_NUM_THREE = 3;
  if (inputs.size() != INPUT_NUM_TWO && inputs.size() != INPUT_NUM_THREE) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 2 or 3, but got "
                      << inputs.size();
  }

  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }

  Resize(base_operator, inputs, outputs);
  return true;
}

int Conv3dGradFilterGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs,
                                         const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  for (const auto &input : inputs) {
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  std::cout << inputs[0] << std::endl;
  for (const auto &output : outputs) {
    auto output_shape = output->GetShapeVector();
    if (!IsValidShape(output_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  std::cout << outputs[0] << std::endl;
  ResetResource();
  auto kernel_ptr = std::dynamic_pointer_cast<ops::Conv3DBackpropFilter>(base_operator);
  kernel_name_ = kernel_ptr->name();
  InitResource();
  cudnn_data_type_ = GetCudnnDataType(TypeIdLabel(inputs.at(kIndex0)->GetDtype()));
  kernel_size_ = kernel_ptr->get_kernel_size();
  std::vector<int64_t> stride_me = kernel_ptr->get_strides();
  std::vector<int64_t> dilation_me = kernel_ptr->get_dilations();
  pad_mode_ = kernel_ptr->get_pad_mode();
  pad_ = kernel_ptr->get_pad();
  mode_ = kernel_ptr->get_mode();
  out_channel_ = kernel_ptr->get_out_channel();
  group_ = kernel_ptr->get_group();
  format_ = kernel_ptr->get_format();
  if (pad_mode_ != "valid" && pad_mode_ != "same" && pad_mode_ != "pad") {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', pad_mode_ must be same, valid or pad, but got " << pad_mode_ << ".";
    return -1;
  }
  if (format_ != "NCDHW") {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', data_format must be NCDHW, but got " << format_ << ".";
    return -1;
  }
  if (mode_ != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', mode must be equal to 1, but got " << mode_ << ".";
    return -1;
  }
  if (group_ != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', group must be equal to 1, but got " << group_ << ".";
    return -1;
  }

  auto input_shape = inputs[kIndex0]->GetShapeVector();
  auto dy_shape = inputs[kIndex1]->GetShapeVector();
  auto filter_shape = outputs[kIndex0]->GetShapeVector();
  num_output_elements_ = 1;
  for (auto x : filter_shape) {
    num_output_elements_ *= x;
  }
  is_null_input_ = CHECK_SHAPE_NULL(input_shape, kernel_name_, "x") || CHECK_SHAPE_NULL(dy_shape, kernel_name_, "dy");
  if (is_null_input_) {
    InitSizeLists();
    return true;
  }
  (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(input_shape_), LongToSize);
  input_size_ = std::accumulate(input_shape_.begin(), input_shape_.end(), size_t(1), std::multiplies<size_t>());
  (void)std::transform(dy_shape.begin(), dy_shape.end(), std::back_inserter(dy_shape_), LongToSize);
  dy_size_ = std::accumulate(dy_shape_.begin(), dy_shape_.end(), size_t(1), std::multiplies<size_t>());

  if (input_shape_.size() != kInputDimSize) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'input' must be equal to 5, but got "
                  << input_shape_.size() << ".";
  }
  if (dy_shape_.size() != kDoutDimSize) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'dout' must be equal to 5, but got "
                  << dy_shape_.size() << ".";
  }

  n_ = LongToInt(input_shape[kInDimIdxForN]);
  c_ = LongToInt(input_shape[kInDimIdxForC]);
  old_depth_ = LongToInt(input_shape[kInDimIdxForD]);
  old_height_ = LongToInt(input_shape[kInDimIdxForH]);
  old_width_ = LongToInt(input_shape[kInDimIdxForW]);

  compute_format_ = CUDNN_TENSOR_NCHW;
  SetNDDesc(dy_shape, filter_shape, input_shape);
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnSetConvolutionGroupCount(conv_desc_, group_),
                                      "cudnnSetConvGroupCount failed");
  // set pad.
  std::vector<int> pad_list;
  (void)std::transform(pad_.begin(), pad_.end(), std::back_inserter(pad_list),
                       [](const int64_t &value) { return static_cast<int>(value); });
  if (pad_list.size() != k3DPadSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'pad' must be 6, but got " << pad_list.size();
  }
  pad_depth_ = pad_list[kHead3DPadIdx];
  pad_height_ = pad_list[kTop3DPadIdx];
  pad_width_ = pad_list[kLeft3DPadIdx];
  use_pad_ = (pad_depth_ != pad_list[kTail3DPadIdx]) || (pad_height_ != pad_list[kBottom3DPadIdx]) ||
             (pad_width_ != pad_list[kRight3DPadIdx]);
  // set stride and dilation.
  (void)std::transform(stride_me.begin(), stride_me.end(), std::back_inserter(stride_),
                       [](const int64_t &value) { return static_cast<int>(value); });
  (void)std::transform(dilation_me.begin(), dilation_me.end(), std::back_inserter(dilation_),
                       [](const int64_t &value) { return static_cast<int>(value); });
  if (stride_.size() != k3DStrideSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'stride' must be 5, but got " << stride_.size();
  }
  if (stride_[0] != 1 || stride_[1] != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the value of 'stride' at 0 and 1 axis must be 1, but got "
                      << "stride[0]: " << stride_[0] << ", stride[1]: " << stride_[1];
  }
  if (dilation_.size() != k3DDilationSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'dilation' must be 5, but got "
                      << dilation_.size();
  }
  if (dilation_[0] != 1 || dilation_[1] != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the value of 'dilation' at 0 and 1 axis must be 1, but got "
                      << "dilation[0]: " << dilation_[0] << ", dilation[1]: " << dilation_[1];
  }

  auto x_desc_real = GetXDescReal(pad_list);
  if (cudnn_data_type_ == CUDNN_DATA_HALF) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnSetConvolutionMathType(conv_desc_, CUDNN_TENSOR_OP_MATH),
                                        "cudnnSetConvolutionMathType failed.")
  }
  SelectAlgorithm(x_desc_real);
  InitSizeLists();
  return KRET_OK;
}

template <typename T>
bool Conv3dGradFilterGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                const std::vector<AddressPtr> &workspace,
                                                const std::vector<AddressPtr> &outputs) {
  if (is_null_input_) {
    return true;
  }
  T *x = GetDeviceAddress<T>(inputs, kIndex0);
  T *dy = GetDeviceAddress<T>(inputs, kIndex1);

  T *work_space = GetPossiblyNullDeviceAddress<T>(workspace, kIndex0);

  T *dw = nullptr;
  float *dw_float32 = nullptr;
  if (cudnn_data_type_ == CUDNN_DATA_HALF) {
    dw = GetDeviceAddress<T>(workspace, kIndex1);
    dw_float32 = GetDeviceAddress<float>(outputs, kIndex0);
  } else {
    dw = GetDeviceAddress<T>(outputs, kIndex0);
  }

  T alpha = static_cast<T>(1.0f);
  T beta = static_cast<T>(0.0f);
  if (use_pad_) {
    T *padded = GetDeviceAddress<T>(workspace, kIndex1);
    CalPad3d(padded_size_ / sizeof(T), x, n_, c_, old_depth_, old_height_, old_width_, old_depth_ + pad_depth_,
             old_height_ + pad_height_, old_width_ + pad_width_, pad_head_, pad_top_, pad_left_, pad_value_, padded,
             reinterpret_cast<cudaStream_t>(cuda_stream_));
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnConvolutionBackwardFilter(cudnn_handle_, &alpha, padded_descriptor_, padded, dy_desc_, dy, conv_desc_, algo_,
                                     work_space, workspace_size_, &beta, dw_desc_, dw),
      "ConvolutionBackwardFilter failed");
    return true;
  }
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
    cudnnConvolutionBackwardFilter(cudnn_handle_, &alpha, x_desc_, x, dy_desc_, dy, conv_desc_, algo_, work_space,
                                   workspace_size_, &beta, dw_desc_, dw),
    "ConvolutionBackwardFilter failed");

  if (cudnn_data_type_ == CUDNN_DATA_HALF) {
    Cast(num_output_elements_, dw, dw_float32, reinterpret_cast<cudaStream_t>(cuda_stream_));
  }
  return true;
}

const std::vector<std::pair<KernelAttr, Conv3dGradFilterGpuKernelMod::KernelRunFunc>>
  &Conv3dGradFilterGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, Conv3dGradFilterGpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &Conv3dGradFilterGpuKernelMod::LaunchKernel<half>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &Conv3dGradFilterGpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &Conv3dGradFilterGpuKernelMod::LaunchKernel<double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16),
     &Conv3dGradFilterGpuKernelMod::LaunchKernel<half>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32),
     &Conv3dGradFilterGpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64),
     &Conv3dGradFilterGpuKernelMod::LaunchKernel<double>}};
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Conv3DBackpropFilter, Conv3dGradFilterGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
