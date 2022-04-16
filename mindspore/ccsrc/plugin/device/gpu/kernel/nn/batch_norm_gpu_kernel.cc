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

#include "plugin/device/gpu/kernel/nn/batch_norm_gpu_kernel.h"

namespace mindspore {
namespace kernel {
constexpr auto kBatchNorm = "BatchNorm";
constexpr auto kBatchNormWithActivation = "BatchNormWithActivation";
constexpr auto kBatchNormWithAddAndActivation = "BatchNormWithAddAndActivation";
std::map<std::string, std::vector<std::pair<KernelAttr, BatchNormGpuKernelMod::BNFunc>>>
  BatchNormGpuKernelMod::func_list_ = {{kBatchNorm,
                                        {{KernelAttr()
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32),
                                          &BatchNormGpuKernelMod::LaunchKernel<float>},
                                         {KernelAttr()
                                            .AddInputAttr(kNumberTypeFloat16)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat16)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32),
                                          &BatchNormGpuKernelMod::LaunchKernel<half>}}},
                                       {kBatchNormWithActivation,
                                        {{KernelAttr()
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32),
                                          &BatchNormGpuKernelMod::LaunchKernel<float>},
                                         {KernelAttr()
                                            .AddInputAttr(kNumberTypeFloat16)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat16)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32),
                                          &BatchNormGpuKernelMod::LaunchKernel<half>}}},
                                       {kBatchNormWithAddAndActivation,
                                        {{KernelAttr()
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32),
                                          &BatchNormGpuKernelMod::LaunchKernel<float>},
                                         {KernelAttr()
                                            .AddInputAttr(kNumberTypeFloat16)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat32)
                                            .AddInputAttr(kNumberTypeFloat16)
                                            .AddOutputAttr(kNumberTypeFloat16)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32)
                                            .AddOutputAttr(kNumberTypeFloat32),
                                          &BatchNormGpuKernelMod::LaunchKernel<half>}}}};

bool BatchNormGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    return false;
  }
  kernel_func_ = func_list_[kernel_type_][index].second;

  kernel_ptr_ = std::dynamic_pointer_cast<ops::BatchNorm>(base_operator);
  kernel_name_ = kernel_ptr_->name();
  if (kernel_name_ == kBatchNorm) {
    bn_ops_ = CUDNN_BATCHNORM_OPS_BN;
  } else if (kernel_name_ == kBatchNormWithActivation) {
    bn_ops_ = CUDNN_BATCHNORM_OPS_BN_ACTIVATION;
  } else if (kernel_name_ == kBatchNormWithAddAndActivation) {
    bn_ops_ = CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION;
  } else {
    MS_LOG(ERROR) << "Only support these kernel names: " << kBatchNorm << ", " << kBatchNormWithActivation << ", "
                  << kBatchNormWithAddAndActivation << ", but got " << kernel_name_;
    return false;
  }
  is_train_ = kernel_ptr_->get_is_training();
  epsilon_ = kernel_ptr_->get_epsilon();
  exp_avg_factor_ = kernel_ptr_->get_momentum();
  CreateResource();
  return true;
}
void BatchNormGpuKernelMod::ResetResource() {
  input_x_size_ = 0;
  input_z_size_ = 0;
  para_size_ = 0;
  output_size_ = 0;
  workspace_size_ = 0;
  reserve_size_ = 0;
  mode_ = CUDNN_BATCHNORM_SPATIAL;
  bn_ops_ = CUDNN_BATCHNORM_OPS_BN;
  epsilon_ = 10e-5;
  exp_avg_factor_ = 0.1;
  is_train_ = false;
  is_null_input_ = false;
  x_desc_ = nullptr;
  y_desc_ = nullptr;
  z_desc_ = nullptr;
  scale_bias_mean_var_desc_ = nullptr;
  activation_desc_ = nullptr;
  handle_ = nullptr;
  cudnn_data_type_ = CUDNN_DATA_FLOAT;
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}
void BatchNormGpuKernelMod::DestroyResource() noexcept {
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(x_desc_), "Destroy x desc failed");
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(y_desc_), "Destroy y desc failed");
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(scale_bias_mean_var_desc_),
                                      "Destroy para desc failed");
  if (bn_ops_ == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(z_desc_), "Destroy z desc failed");
  }

  if (bn_ops_ != CUDNN_BATCHNORM_OPS_BN) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyActivationDescriptor(activation_desc_),
                                        "Destroy activation descriptor failed");
  }
}
bool BatchNormGpuKernelMod::Reinit(const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs,
                                   const std::shared_ptr<ReinitArgs> &args) {
  ResetResource();
  if (!GetCudnnDataType(TypeIdLabel(inputs[0]->GetDtype()), &cudnn_data_type_)) {
    return false;
  }
  size_t input_num = inputs.size();
  if (bn_ops_ == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) {
    if (input_num != CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION_INPUT_NUM) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the number of inputs should be "
                    << CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION_INPUT_NUM << ", but got " << input_num;
      return false;
    }
  } else {
    if (input_num != NO_CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION_INPUT_NUM) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the number of inputs should be "
                    << NO_CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION_INPUT_NUM << ", but got " << input_num;
      return false;
    }
  }
  auto shape = inputs[0]->GetShapeVector();
  if (shape.size() != 4 && shape.size() != 2) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of input should be 2 or 4, but got " << shape.size();
    return false;
  }
  std::vector<size_t>size_t_shape;
  std::transform(shape.begin(), shape.end(), std::back_inserter(size_t_shape), LongToSize);
  is_null_input_ = CHECK_SHAPE_NULL(size_t_shape, kernel_name_, "input");
  if (is_null_input_) {
    InitSizeLists();
    return true;
  }

  if (size_t_shape.size() == 2) {
    mode_ = CUDNN_BATCHNORM_PER_ACTIVATION;
  } else if (is_train_) {
    mode_ = CUDNN_BATCHNORM_SPATIAL_PERSISTENT;
  } else {
    mode_ = CUDNN_BATCHNORM_SPATIAL;
  }

  auto format = inputs[0]->GetFormat();
  auto format_attr = kernel_ptr_->get_format();
  if (format_attr == Format::NHWC) {
    format = Format::NHWC;
  }
  if (!CheckTensorSize({size_t_shape})) {
    return false;
  }
  SetTensorDescriptor(format, size_t_shape);
  InitSizeLists();
  return true;
}

void BatchNormGpuKernelMod::SetTensorDescriptor(const mindspore::Format &format, const std::vector<size_t> &shape) {
  cudnnTensorFormat_t cudnn_format;
  int batch, channel, height, width;
  if (shape.size() == 2) {
    batch = SizeToInt(shape[0]);
    channel = SizeToInt(shape[1]);
    height = 1;
    width = 1;
    cudnn_format = CUDNN_TENSOR_NCHW;
  } else if (format == Format::NHWC) {
    batch = SizeToInt(shape[0]);
    height = SizeToInt(shape[1]);
    width = SizeToInt(shape[2]);
    channel = SizeToInt(shape[3]);
    cudnn_format = CUDNN_TENSOR_NHWC;
  } else {
    batch = SizeToInt(shape[0]);
    channel = SizeToInt(shape[1]);
    height = SizeToInt(shape[2]);
    width = SizeToInt(shape[3]);
    cudnn_format = CUDNN_TENSOR_NCHW;
  }
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
    cudnnSetTensor4dDescriptor(x_desc_, cudnn_format, cudnn_data_type_, batch, channel, height, width),
    "Set x desc failed");

  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
    cudnnSetTensor4dDescriptor(y_desc_, cudnn_format, cudnn_data_type_, batch, channel, height, width),
    "Set y desc failed");

  if (bn_ops_ == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnSetTensor4dDescriptor(z_desc_, cudnn_format, cudnn_data_type_, batch, channel, height, width),
      "Set z desc failed");
  }

  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
    cudnnSetTensor4dDescriptor(scale_bias_mean_var_desc_, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, channel, 1, 1),
    "Set para desc failed");

  if (bn_ops_ != CUDNN_BATCHNORM_OPS_BN) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
      cudnnSetActivationDescriptor(activation_desc_, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0.0),
      "cudnnSetActivationDescriptor failed");
  }
}

void BatchNormGpuKernelMod::CreateResource() {
  handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&x_desc_), "Create x desc failed");
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&y_desc_), "Create y desc failed");
  if (bn_ops_ == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&z_desc_), "Create z desc failed");
  }
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateTensorDescriptor(&scale_bias_mean_var_desc_),
                                      "Create para desc failed");

  if (bn_ops_ != CUDNN_BATCHNORM_OPS_BN) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnCreateActivationDescriptor(&activation_desc_),
                                        "Create activation descriptor failed");
  }
}

void BatchNormGpuKernelMod::DestroyResource() {
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(x_desc_), "Destroy x desc failed");
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(y_desc_), "Destroy y desc failed");
  CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(scale_bias_mean_var_desc_),
                                      "Destroy para desc failed");
  if (bn_ops_ == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyTensorDescriptor(z_desc_), "Destroy z desc failed");
  }

  if (bn_ops_ != CUDNN_BATCHNORM_OPS_BN) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnDestroyActivationDescriptor(activation_desc_),
                                        "Destroy activation descriptor failed");
  }
}
void BatchNormGpuKernelMod::InitSizeLists() {
  if (!is_null_input_) {
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnGetTensorSizeInBytes(x_desc_, &input_x_size_), "Get input x size failed");
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnGetTensorSizeInBytes(scale_bias_mean_var_desc_, &para_size_),
                                        "Get para size failed");
    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnGetTensorSizeInBytes(y_desc_, &output_size_), "Get output size failed");
    if (bn_ops_ == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) {
      CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnGetTensorSizeInBytes(z_desc_, &input_z_size_),
                                          "Get input z size failed");
    }

    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
                                          handle_, mode_, bn_ops_, x_desc_, z_desc_, y_desc_, scale_bias_mean_var_desc_,
                                          activation_desc_, &workspace_size_),
                                        "cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize failed");

    CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
                                          handle_, mode_, bn_ops_, activation_desc_, x_desc_, &reserve_size_),
                                        "Get reserve size failed");
  }

  input_size_list_.push_back(input_x_size_);  // input x
  input_size_list_.push_back(para_size_);     // scale
  input_size_list_.push_back(para_size_);     // bias
  input_size_list_.push_back(para_size_);     // mean
  input_size_list_.push_back(para_size_);     // variance
  if (bn_ops_ == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) {
    input_size_list_.push_back(input_z_size_);  // input z
  }

  output_size_list_.push_back(output_size_);   // output
  output_size_list_.push_back(para_size_);     // save scale
  output_size_list_.push_back(reserve_size_);  // reserve space
  output_size_list_.push_back(para_size_);     // save mean
  output_size_list_.push_back(para_size_);     // save variance

  workspace_size_list_.push_back(workspace_size_);
}
std::vector<KernelAttr> BatchNormGpuKernelMod::GetOpSupport() {
  auto iter = func_list_.find(kernel_type_);
  if (iter == func_list_.end()) {
    MS_LOG(ERROR) << "BatchNorm does not support " << kernel_type_;
    return {};
  }

  std::vector<KernelAttr> support_list;
  (void)std::transform(iter->second.begin(), iter->second.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, BNFunc> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG_WITH_NAME_PARAM(NativeGpuKernelMod, BatchNorm, BatchNormGpuKernelMod);
MS_KERNEL_FACTORY_REG_WITH_NAME_PARAM(NativeGpuKernelMod, BatchNormWithActivation, BatchNormGpuKernelMod);
MS_KERNEL_FACTORY_REG_WITH_NAME_PARAM(NativeGpuKernelMod, BatchNormWithAddAndActivation, BatchNormGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
