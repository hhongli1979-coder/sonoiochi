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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_POOLING_GPU_KERNEL_DEMO_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_POOLING_GPU_KERNEL_DEMO_H_

#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <functional>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "mindspore/core/ops/math_ops.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "mindspore/core/ops/op_utils.h"

namespace mindspore {
namespace kernel {
constexpr auto kNumberFive = 5;
constexpr auto kInputNums = 5;

template <typename T>
class PoolingFwdGpuKernelMod : public NativeGpuKernelMod {
 public:
  PoolingFwdGpuKernelMod()
      : cudnn_handle_(nullptr),
        input_descriptor_(nullptr),
        output_descriptor_(nullptr),
        pooling_descriptor_(nullptr),
        pooling_mode_(CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING),
        cudnn_data_type_(CUDNN_DATA_FLOAT),
        compute_format_(CUDNN_TENSOR_NCHW),
        old_depth_(0),
        old_height_(0),
        old_width_(0),
        pad_depth_(0),
        pad_height_(0),
        pad_width_(0),
        pad_front_(0),
        pad_top_(0),
        pad_left_(0),
        n_(0),
        c_(0),
        pad_value_(0),
        is_null_input_(false),
        format_inited_(false),
        setpad_inited_(false),
        format_idx_(0),
        pad_mode_idx_(0),
        stride_idx_(0),
        kernel_size_idx_(0),
        kernel_name_("AvgPool"),
        input_size_(0),
        output_size_(0),
        workspace_size_(0) {}
  ~PoolingFwdGpuKernelMod() override { DestroyResource(); }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) {
    if (is_null_input_) {
      return true;
    }
    T *input_addr = GetDeviceAddress<T>(inputs, 0);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);
    T alpha = static_cast<T>(1.0f);
    T beta = static_cast<T>(0.0f);
    if (cudnn_data_type_ == CUDNN_DATA_DOUBLE) {
      CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
        cudnnPoolingForward(cudnn_handle_, pooling_descriptor_, &alpha, input_descriptor_, input_addr, &beta,
                            output_descriptor_, output_addr),
        "cudnnPoolingForward failed");
    } else {
      const float alphaf = static_cast<float>(alpha);
      const float betaf = static_cast<float>(beta);
      CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
        cudnnPoolingForward(cudnn_handle_, pooling_descriptor_, &alphaf, input_descriptor_, input_addr, &betaf,
                            output_descriptor_, output_addr),
        "cudnnPoolingForward failed");
    }
    return true;
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) {
    auto prim = base_operator->GetPrim();
    MS_EXCEPTION_IF_NULL(prim);
    kernel_name_ = prim->name();
    InitResource();
    // Change attribute to inputs.
    // Avgpool input, kernel_size, strides, pad_mode, data_format
    if (inputs.size() != kInputNums) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs must be 5, but got " << inputs.size();
    }
    cudnn_data_type_ = GetCudnnDataType(TypeIdLabel(inputs[0]->GetDtype()));
    data_format_ = mindspore::FormatEnumToString(inputs[0]->GetFormat());
    /// Get format position in inputs, and try to get the value form input kenreltensor.
    format_idx_ = ops::GetInputIndexByName(kernel_name_, "data_format");
    auto format_input = inputs[format_idx_]->GetVaule<mindspore::Format>();
    if (format_input.has_value()) {
      format_inited_ = true;
      auto format_input_str = mindspore::FormatEnumToString(format_input.value());
      if (Anyone(format_input_str, kOpFormat_NHWC, kOpFormat_NDHWC)) {
        data_format_ = format_input_str;
      }
    }
    pad_mode_idx_ = ops::GetInputIndexByName(kernel_name_, "pad_mode");
    auto pad_mode_input = inputs[pad_mode_idx_]->GetVaule<mindspore::PadMode>();
    stride_idx_ = ops::GetInputIndexByName(kernel_name_, "strides");
    auto stride_input = inputs[stride_idx_]->GetVaule<std::vector<int64_t>>();
    kernel_size_idx_ = ops::GetInputIndexByName(kernel_name_, "kernel_size");
    auto kernel_size_input = inputs[kernel_size_idx_]->GetVaule<std::vector<int64_t>>();
    if (pad_mode_input.has_value() && kernel_size_input.has_value() && stride_input.has_value()) {
      setpad_inited_ = true;
      pad_mode_ = pad_mode_input.value();
      auto window_me = kernel_size_input.value();
      auto stride_me = stride_input.value();
      (void)std::transform(stride_me.begin(), stride_me.end(), std::back_inserter(stride_),
                           [](const int64_t &value) { return static_cast<int>(value); });
      (void)std::transform(window_me.begin(), window_me.end(), std::back_inserter(window_),
                           [](const int64_t &value) { return static_cast<int>(value); });
    }
    return true;
  }

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs,
             const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost = std::map<uint32_t, tensor::TensorPtr>()) {
    if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
      return ret;
    }
    ResetResource();
    auto input_shape = inputs[0]->GetDeviceShapeAdaptively();
    auto output_shape = outputs[0]->GetDeviceShapeAdaptively();
    is_null_input_ =
      CHECK_SHAPE_NULL(input_shape, kernel_name_, "input") || CHECK_SHAPE_NULL(output_shape, kernel_name_, "output");
    if (is_null_input_) {
      InitSizeLists();
      return true;
    }
    CheckTensorSize({input_shape, output_shape});
    auto dim = input_shape.size();
    int dimA[kDim2DShapeSize];
    int strideAin[kDim2DShapeSize];
    int dimAout[kDim2DShapeSize];
    int strideAout[kDim2DShapeSize];
    /// if format can not be confirmed, return KRET_UNKNOWN_VALUE
    if (!format_inited_) {
      auto format_input = inputs[format_idx_]->GetVaule<mindspore::Format>();
      if (format_input.has_value()) {
        format_inited_ = true;
        data_format_ = format_input.value();
      } else {
        return KRET_UNKNOWN_VALUE;
      }
    }
    SetNCHW(input_shape, &n_, &c_, &old_height_, &old_width_, data_format_);
    SetDimA(input_shape, dimA, dim, data_format_);
    SetStrideA(input_shape, strideAin, dim, data_format_);
    SetDimA(output_shape, dimAout, dim, data_format_);
    SetStrideA(output_shape, strideAout, dim, data_format_);
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnSetTensorNdDescriptor(input_descriptor_, cudnn_data_type_, dim, dimA, strideAin),
      "cudnnSetTensorNdDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnSetTensorNdDescriptor(output_descriptor_, cudnn_data_type_, dim, dimAout, strideAout),
      "cudnnSetTensorNdDescriptor failed");

    SetPad(base_operator, inputs);
    InitSizeLists();
    if (format_inited_ && setpad_inited_) {
      return KRET_OK;
    } else {
      return KRET_UNKNOWN_VALUE;
    }
  }

  void DestroyResource() noexcept override {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyPoolingDescriptor(pooling_descriptor_),
                                        "cudnnDestroyPoolingDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(output_descriptor_),
                                        "cudnnDestroyTensorDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(input_descriptor_),
                                        "cudnnDestroyTensorDescriptor failed");
  }

 protected:
  void InitResource() {
    cudnn_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();

    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&input_descriptor_),
                                        "cudnnCreateTensorDescriptor failed");

    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&output_descriptor_),
                                        "cudnnCreateTensorDescriptor failed");

    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreatePoolingDescriptor(&pooling_descriptor_),
                                        "cudnnCreatePoolingDescriptor failed");
  }
  void InitSizeLists() {
    if (!is_null_input_) {
      CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
        cudnnGetTensorSizeInBytes(input_descriptor_, reinterpret_cast<size_t *>(&input_size_)),
        "cudnnGetTensorSizeInBytes failed");
      CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
        cudnnGetTensorSizeInBytes(output_descriptor_, reinterpret_cast<size_t *>(&output_size_)),
        "cudnnGetTensorSizeInBytes failed");
    }
    input_size_list_.push_back(input_size_);
    output_size_list_.push_back(output_size_);
    workspace_size_list_.push_back(output_size_);
  }
  void ResetResource() {
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
    stride_.clear();
  }

 private:
  void SetPad(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs) {
    auto prim = base_operator->GetPrim();
    MS_EXCEPTION_IF_NULL(prim);
    std::vector<int64_t> window_me;
    std::vector<int64_t> stride_me;
    if (!setpad_inited_) {
      auto pad_mode_input = inputs[pad_mode_idx_]->GetVaule<mindspore::PadMode>();
      auto stride_input = inputs[stride_idx_]->GetVaule<std::vector<int64_t>>();
      auto kernel_size_input = inputs[kernel_size_idx_]->GetVaule<std::vector<int64_t>>();
      pad_mode_ = pad_mode_input.value();
      window_me = kernel_size_input.value();
      stride_me = stride_input.value();
      if (pad_mode_input.has_value() && kernel_size_input.has_value() && stride_input.has_value()) {
        setpad_inited_ = true;
        (void)std::transform(stride_me.begin(), stride_me.end(), std::back_inserter(stride_),
                             [](const int64_t &value) { return static_cast<int>(value); });
        (void)std::transform(window_me.begin(), window_me.end(), std::back_inserter(window_),
                             [](const int64_t &value) { return static_cast<int>(value); });
      }
    }
    int strideA[2] = {0, 0};
    int windowDimA[2] = {0, 0};
    if (setpad_inited_) {
      if (window_.size() < 4) {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'kernel_size' cannot be less than 4, but got "
                          << window_.size();
        windowDimA[0] = window_[2];
        windowDimA[1] = window_[3];
      }
      if (stride_.size() < 4) {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'strides' cannot be less than 4, but got "
                          << stride_.size();
      }
      strideA[0] = stride_[2];
      strideA[1] = stride_[3];
    } else {
      MS_LOG(DEBUG) << "SetPad is not inited!";
      return;
    }
    int paddingA[2] = {0, 0};
    const size_t k2dDim = 2;
    if (pad_mode_ == mindspore::PadMode::SAME) {
      pad_height_ = GetPad(old_height_, windowDimA[0], strideA[0]);
      pad_width_ = GetPad(old_width_, windowDimA[1], strideA[1]);
      pad_top_ = pad_height_ / 2;
      pad_left_ = pad_width_ / 2;
      paddingA[0] = pad_top_;
      paddingA[1] = pad_left_;
    } else {
      pad_height_ = 0;
      pad_width_ = 0;
    }
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnSetPoolingNdDescriptor(pooling_descriptor_, pooling_mode_, CUDNN_NOT_PROPAGATE_NAN, k2dDim, windowDimA,
                                  paddingA, strideA),
      "cudnnSetPoolingNdDescriptor failed");
  }

  cudnnHandle_t cudnn_handle_;
  cudnnTensorDescriptor_t input_descriptor_;
  cudnnTensorDescriptor_t output_descriptor_;
  cudnnPoolingDescriptor_t pooling_descriptor_;
  cudnnPoolingMode_t pooling_mode_ = CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING;
  std::vector<int> stride_;
  std::vector<int> window_;
  std::vector<int64_t> kernel_size_;
  std::vector<int64_t> shape_exclude_nc_;
  std::vector<int64_t> output_shape_exclude_nc_;
  mindspore::PadMode pad_mode_ = mindspore::PadMode::PAD;
  std::string data_format_ = kOpFormat_NCHW;

  cudnnDataType_t cudnn_data_type_;
  cudnnTensorFormat_t compute_format_;
  int old_depth_;
  int old_height_;
  int old_width_;
  int pad_depth_;
  int pad_height_;
  int pad_width_;
  int pad_front_;
  int pad_top_;
  int pad_left_;
  int n_;
  int c_;
  float pad_value_;
  bool is_null_input_;
  bool format_inited_;
  bool setpad_inited_;
  size_t format_idx_;
  size_t pad_mode_idx_;
  size_t stride_idx_;
  size_t kernel_size_idx_;
  std::string kernel_name_;
  size_t input_size_;
  size_t output_size_;
  size_t workspace_size_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_POOLING_GPU_KERNEL_DEMO_H_
