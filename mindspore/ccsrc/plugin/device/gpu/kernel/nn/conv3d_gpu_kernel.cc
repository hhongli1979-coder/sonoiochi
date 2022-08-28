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

#include "plugin/device/gpu/kernel/nn/conv3d_gpu_kernel.h"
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

constexpr size_t InputIndex = 0;
constexpr size_t FilterIndex = 1;
constexpr size_t OutputIndex = 0;

bool Conv3DGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs) {
  constexpr int INPUT_NUM = 2;
  if (inputs.size() != INPUT_NUM) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 2, but got " << inputs.size();
  }
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  Resize(base_operator, inputs, outputs);
  return true;
}

int Conv3DGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs,
                               const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  for (const auto &input : inputs) {
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  // for (const auto &output : outputs) {
  //   auto output_shape = output->GetShapeVector();
  //   if (!IsValidShape(output_shape)) {
  //     return KRET_UNKNOWN_SHAPE;
  //   }
  // }
  ResetResource();
  auto kernel_ptr = std::dynamic_pointer_cast<ops::Conv3D>(base_operator);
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

  auto input_shape = inputs[InputIndex]->GetShapeVector();
  auto filter_shape = inputs[FilterIndex]->GetShapeVector();
  auto output_shape = outputs[OutputIndex]->GetShapeVector();
  is_null_input_ = CHECK_SHAPE_NULL(input_shape, kernel_name_, "x") ||
                   CHECK_SHAPE_NULL(filter_shape, kernel_name_, "w") ||
                   CHECK_SHAPE_NULL(output_shape, kernel_name_, "output");
  if (is_null_input_ || AnfAlgo::IsShapesDynamic({input_shape, filter_shape, output_shape})) {
    InitSizeLists();
    return true;
  }
  (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(input_shape_), LongToSize);
  input_size_ = std::accumulate(input_shape_.begin(), input_shape_.end(), size_t(1), std::multiplies<size_t>());
  (void)std::transform(filter_shape.begin(), filter_shape.end(), std::back_inserter(filter_shape_), LongToSize);
  filter_size_ = std::accumulate(filter_shape_.begin(), filter_shape_.end(), size_t(1), std::multiplies<size_t>());
  (void)std::transform(output_shape.begin(), output_shape.end(), std::back_inserter(output_shape_), LongToSize);
  output_size_ = std::accumulate(output_shape_.begin(), output_shape_.end(), size_t(1), std::multiplies<size_t>());
  if (input_shape_.size() != kInputDimSize) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'input' must be equal to 5, but got "
                  << input_shape_.size() << ".";
  }
  if (filter_shape_.size() != kFilterDimSize) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'filter' must be equal to 5, but got "
                  << filter_shape_.size() << ".";
  }
  if (output_shape_.size() != kOutputDimSize) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'output' must be equal to 5, but got "
                  << output_shape_.size() << ".";
  }
  n_ = LongToInt(input_shape[kInDimIdxForN]);
  c_ = LongToInt(input_shape[kInDimIdxForC]);
  old_depth_ = LongToInt(input_shape[kInDimIdxForD]);
  old_height_ = LongToInt(input_shape[kInDimIdxForH]);
  old_width_ = LongToInt(input_shape[kInDimIdxForW]);

  compute_format_ = CUDNN_TENSOR_NCHW;
  SetNDDesc(input_shape, filter_shape, output_shape);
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

  auto input_descriptor_real = GetInputDescReal(pad_list);
  if (cudnn_data_type_ == CUDNN_DATA_HALF) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnSetConvolutionMathType(conv_desc_, CUDNN_TENSOR_OP_MATH),
                                        "cudnnSetConvolutionMathType failed.")
  }
  // else if (cudnn_data_type_ == CUDNN_DATA_DOUBLE) {
  //   CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnSetConvolutionMathType(conv_desc_, CUDNN_TENSOR_OP_MATH),
  //                               "cudnnSetConvolutionMathType failed.")
  // }
  SelectAlgorithm(input_descriptor_real);
  InitSizeLists();
  return KRET_OK;
}

template <typename T>
bool Conv3DGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                      const std::vector<AddressPtr> &outputs) {
  if (is_null_input_) {
    return true;
  }
  T *input_addr = GetDeviceAddress<T>(inputs, InputIndex);
  T *filter_addr = GetDeviceAddress<T>(inputs, FilterIndex);
  T *output_addr = GetDeviceAddress<T>(outputs, OutputIndex);
  T *workspace_addr = GetPossiblyNullDeviceAddress<T>(workspace, kIndex0);
  // const float alpha = 1;
  // const float beta = 0;
  T alpha = static_cast<T>(1.0f);
  T beta = static_cast<T>(0.0f);
  if (use_pad_) {
    T *padded_addr = GetDeviceAddress<T>(workspace, kIndex1);
    CalPad3d(padded_size_ / sizeof(T), input_addr, n_, c_, old_depth_, old_height_, old_width_, old_depth_ + pad_depth_,
             old_height_ + pad_height_, old_width_ + pad_width_, pad_head_, pad_top_, pad_left_, pad_value_,
             padded_addr, reinterpret_cast<cudaStream_t>(cuda_stream_));
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnConvolutionForward(cudnn_handle_, &alpha, padded_desc_, padded_addr, filter_desc_, filter_addr, conv_desc_,
                              conv_algorithm_, workspace_addr, workspace_size_, &beta, output_desc_, output_addr),
      "cudnnConvolutionForward failed");
  } else {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnConvolutionForward(cudnn_handle_, &alpha, input_desc_, input_addr, filter_desc_, filter_addr, conv_desc_,
                              conv_algorithm_, workspace_addr, workspace_size_, &beta, output_desc_, output_addr),
      "cudnnConvolutionForward failed");
  }
  return true;
}

const std::vector<std::pair<KernelAttr, Conv3DGpuKernelMod::KernelRunFunc>> &Conv3DGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, Conv3DGpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &Conv3DGpuKernelMod::LaunchKernel<half>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &Conv3DGpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &Conv3DGpuKernelMod::LaunchKernel<double>},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Conv3D, Conv3DGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
