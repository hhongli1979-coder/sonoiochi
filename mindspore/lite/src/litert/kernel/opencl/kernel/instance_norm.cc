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
#include <algorithm>
#include <set>
#include <vector>
#include <string>
#include "nnacl/instance_norm_parameter.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/opencl/kernel/instance_norm.h"
#include "src/litert/kernel/opencl/utils.h"
#include "src/litert/kernel/opencl/cl/instance_norm.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_InstanceNorm;

namespace mindspore::kernel {
constexpr size_t X_INDEX = 0;
constexpr size_t SCALE_INDEX = 1;
constexpr size_t BIAS_INDEX = 2;
constexpr size_t Y_INDEX = 0;
constexpr int SUPPORTED_BATCH_NUMBER = 1;
int InstanceNormOpenCLKernel::CheckSpecs() {
  auto param = reinterpret_cast<InstanceNormParameter *>(this->op_parameter_);
  if (param == nullptr) {
    MS_LOG(ERROR) << "Parameters in " << this->name() << " failed.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3) {
    MS_LOG(WARNING) << "Supported inputs number is " << INPUT_TENSOR_SIZE_3 << ", got " << in_tensors_.size();
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(WARNING) << "Supported outputs number is " << OUTPUT_TENSOR_SIZE_1 << ", got " << out_tensors_.size();
    return RET_ERROR;
  }
  auto *input = in_tensors_.at(X_INDEX);
  if (input == nullptr) {
    MS_LOG(WARNING) << "Can not find input 'src' in " << this->name();
    return RET_ERROR;
  }
  if (input->shape().size() != DIMENSION_4D) {
    MS_LOG(WARNING) << "Supported input rank is " << DIMENSION_4D << ", got " << input->shape().size();
    return RET_ERROR;
  }
  if (input->format() != NHWC) {
    MS_LOG(WARNING) << "Supported input format is NHWC, but got " << input->format();
    return RET_ERROR;
  }
  if (input->shape()[kNHWC_N] != SUPPORTED_BATCH_NUMBER) {
    MS_LOG(WARNING) << "Support Batch size is " << SUPPORTED_BATCH_NUMBER << ", got " << input->shape()[kNHWC_N];
    return RET_ERROR;
  }
  if (in_tensors_.at(SCALE_INDEX) == nullptr) {
    MS_LOG(WARNING) << "Can not find scale in " << this->name();
    return RET_ERROR;
  }
  if (in_tensors_.at(BIAS_INDEX) == nullptr) {
    MS_LOG(WARNING) << "Can not find bias in " << this->name();
    return RET_ERROR;
  }
  epsilon_ = param->epsilon_;
  return RET_OK;
}

int InstanceNormGetWorkGroup(const std::vector<size_t> &global, std::vector<size_t> *local, int max_size) {
  const int max_divider = 8;
  const int max_x = 4;
  const int max_y = 8;
  int x = std::min(GetMaxDivisorStrategy1(global[0], max_divider), max_x);
  if (x == 0) {
    return RET_ERROR;
  }
  int yz = max_size / x;
  int y = std::min(std::min(GetMaxDivisorStrategy1(global[1], max_divider), yz), max_y);
  if (y == 0) {
    return RET_ERROR;
  }
  int z = std::min(yz / y, static_cast<int>(UP_DIV(global[2], C2NUM)));
  local->clear();
  *local = {static_cast<size_t>(x), static_cast<size_t>(y), static_cast<size_t>(z)};
  return RET_OK;
}

int InstanceNormOpenCLKernel::SetConstArgs() {
  int arg_cn = 6;
  GpuTensorInfo input_info(in_tensors_.at(X_INDEX));
  in_shape_.s[kNHWC_N] = input_info.N;
  in_shape_.s[kNHWC_H] = input_info.H;
  in_shape_.s[kNHWC_W] = input_info.W;
  in_shape_.s[kNHWC_C] = UP_DIV(input_info.C, C4NUM);
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, in_shape_) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg in_shape to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, epsilon_) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg epsilon to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, static_cast<int>(input_info.C)) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg input_info.C to kernel failed in " << this->name();
    return RET_ERROR;
  }
  int third_input_in_kernel_mean_var = 3;
  if (ocl_runtime_->SetKernelArg(kernel_mean_var_, third_input_in_kernel_mean_var, in_shape_) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg in_shape to kernel_mean_var failed in " << this->name();
    return RET_ERROR;
  }
  return RET_OK;
}

int InstanceNormOpenCLKernel::SetGlobalLocal() {
  size_t oh = in_shape_.s[kNHWC_N] * in_shape_.s[kNHWC_H];
  size_t ow = in_shape_.s[kNHWC_W];
  size_t oc = in_shape_.s[kNHWC_C];
  local_size_ = {1, 1, 1};
  global_size_ = {oh, ow, oc};
  const std::vector<size_t> &max_global = ocl_runtime_->GetWorkItemSize();
  auto ret = InstanceNormGetWorkGroup(global_size_, &local_size_, max_global[0]);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "InstanceNorm Get Work Group failed.";
    return RET_ERROR;
  }
  dynamic_cast<OpenCLKernel *>(this)->AlignGlobalLocal(global_size_, local_size_);
  local_mean_var_ = cl::NDRange(1, 1, 1);
  global_mean_var_ = cl::NDRange(static_cast<int>(oc), 1, 1);
  return RET_OK;
}

bool InstanceNormOpenCLKernel::MemoryCopy(const lite::Tensor &lite_tensor, const size_t &memory_size,
                                          void *memory_ptr) {
#ifndef ENABLE_FP16
  memcpy(memory_ptr, lite_tensor.data(), memory_size);
#else
  if (lite_tensor.data_type() == kNumberTypeFloat16) {
    if (use_fp16_enable_) {
      memcpy(memory_ptr, lite_tensor.data(), memory_size);
    } else {
      auto memory_fp32 = reinterpret_cast<float *>(memory_ptr);
      auto tensor_data = reinterpret_cast<float16_t *>(lite_tensor.data());
      for (int64_t i = 0; i < lite_tensor.ElementsNum(); i++) {
        memory_fp32[i] = static_cast<float>(tensor_data[i]);
      }
    }
  } else {
    if (use_fp16_enable_) {
      auto memory_fp16 = reinterpret_cast<float16_t *>(memory_ptr);
      auto tensor_data = reinterpret_cast<float *>(lite_tensor.data());
      for (int64_t i = 0; i < lite_tensor.ElementsNum(); i++) {
        memory_fp16[i] = static_cast<float16_t>(tensor_data[i]);
      }
    } else {
      memcpy(memory_ptr, lite_tensor.data(), memory_size);
    }
  }
#endif
  return true;
}

int InstanceNormOpenCLKernel::InitWeight() {
  auto allocator = ocl_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Can not find allocator in " << this->name();
    return RET_ERROR;
  }
  use_fp16_enable_ = ocl_runtime_->GetFp16Enable();
  size_t float_size = use_fp16_enable_ ? sizeof(cl_half) : sizeof(cl_float);
  // allocated memory for scale and init value.
  auto scale_tensor = in_tensors_.at(SCALE_INDEX);
  GpuTensorInfo scale_info(scale_tensor);
  size_t scale_size = scale_info.ElementsC4Num * float_size;
  scale_ = allocator->Malloc(scale_size, lite::opencl::MemType::BUF);
  if (scale_ == nullptr) {
    MS_LOG(ERROR) << "Malloc scale failed in " << this->name();
    return RET_ERROR;
  }
  if (allocator->MapBuffer(scale_, CL_MAP_WRITE, nullptr, true) == nullptr) {
    MS_LOG(ERROR) << "Map Buffer for scale in " << this->name() << " failed.";
    return RET_ERROR;
  }
  memset(scale_, 0x01, scale_size);
  if (scale_tensor->data() == nullptr) {
    MS_LOG(ERROR) << "Scale tensor is null in " << this->name();
    return RET_ERROR;
  }
  if (!MemoryCopy(*scale_tensor, scale_size, scale_)) {
    MS_LOG(ERROR) << "Copy Scale value to OpenCL kernel failed in " << this->name();
    return RET_ERROR;
  }

  // allocated memory for bias and init value.
  auto bias_tensor = in_tensors_.at(BIAS_INDEX);
  GpuTensorInfo bias_info(bias_tensor);
  size_t bias_size = bias_info.ElementsC4Num * float_size;
  bias_ = allocator->Malloc(bias_size, lite::opencl::MemType::BUF);
  if (bias_ == nullptr) {
    MS_LOG(ERROR) << "Malloc bias failed in " << this->name();
    return RET_ERROR;
  }
  if (allocator->MapBuffer(bias_, CL_MAP_WRITE, nullptr, true) == nullptr) {
    MS_LOG(ERROR) << "Map Buffer for bias in " << this->name() << "failed.";
    return RET_ERROR;
  }
  memset(bias_, 0x00, bias_size);
  if (bias_tensor->data() == nullptr) {
    MS_LOG(ERROR) << "Bias tensor is null in " << this->name();
    return RET_ERROR;
  }
  if (!MemoryCopy(*bias_tensor, bias_size, bias_)) {
    MS_LOG(ERROR) << "Copy Bias value to OpenCL kernel failed in " << this->name();
    return RET_ERROR;
  }
  return RET_OK;
}

int InstanceNormOpenCLKernel::Prepare() {
  int ret = InitWeight();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "InitWeight failed in " << this->name();
    return ret;
  }
  auto *input = in_tensors_.at(X_INDEX);
  size_t float_size = use_fp16_enable_ ? sizeof(cl_half) : sizeof(cl_float);
  size_t mean_size = input->Channel() * float_size;
  size_t var_size = input->Channel() * float_size;
  auto allocator = ocl_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Can not find allocator in " << this->name();
    return RET_ERROR;
  }
  mean_ = allocator->Malloc(mean_size, lite::opencl::MemType::BUF);
  if (mean_ == nullptr) {
    MS_LOG(ERROR) << "Malloc mean failed in " << this->name();
    return RET_ERROR;
  }
  var_ = allocator->Malloc(var_size, lite::opencl::MemType::BUF);
  if (var_ == nullptr) {
    MS_LOG(ERROR) << "Malloc var failed in " << this->name();
    return RET_ERROR;
  }

  const std::string kernel_name = "InstanceNorm_NHWC4";
  const std::string kernel_name_mean_var = "ComputeMeanVarHW";
  std::string source = instance_norm_source;
  const std::string program_name = "InstanceNormalization";
  if (!ocl_runtime_->LoadSource(program_name, source)) {
    MS_LOG(ERROR) << "Load source failed in " << this->name();
    return RET_ERROR;
  }
  auto build_option_ext = CreateBuildOptionsExtByDType(this->registry_data_type_);
  ret = ocl_runtime_->BuildKernel(kernel_, program_name, kernel_name, build_option_ext);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Build kernel failed in " << this->name();
    return ret;
  }
  ret = ocl_runtime_->BuildKernel(kernel_mean_var_, program_name, kernel_name_mean_var, build_option_ext);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Build kernel_mean_var failed in " << this->name();
    return RET_ERROR;
  }
  if (SetConstArgs() != RET_OK) {
    MS_LOG(ERROR) << "SetConstArgs failed in " << this->name();
    return RET_ERROR;
  }
  if (SetGlobalLocal() != RET_OK) {
    MS_LOG(ERROR) << "SetGlobalLocal failed in " << this->name();
    return RET_ERROR;
  }
  return RET_OK;
}

int InstanceNormOpenCLKernel::Run() {
  int arg1_cn = 0;
  if (ocl_runtime_->SetKernelArg(kernel_mean_var_, arg1_cn++, in_tensors_.at(X_INDEX)->data()) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg input to kernel_mean_var failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_mean_var_, arg1_cn++, mean_, true) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg mean to kernel_mean_var failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_mean_var_, arg1_cn++, var_, true) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg var to kernel_mean_var failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->RunKernel(kernel_mean_var_, global_mean_var_, local_mean_var_, nullptr, &event_) != RET_OK) {
    MS_LOG(ERROR) << "Run kernel_mean_var failed in " << this->name();
    return RET_ERROR;
  }

  int arg_cn = 0;
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, in_tensors_.at(X_INDEX)->data()) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg input to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, out_tensors_.at(Y_INDEX)->data()) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg output to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, mean_, true) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg mean to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, var_, true) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg var to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, scale_, true) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg scale to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_cn++, bias_, true) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg bias to kernel failed in " << this->name();
    return RET_ERROR;
  }
  if (ocl_runtime_->RunKernel(kernel_, global_range_, local_range_, nullptr, &event_) != RET_OK) {
    MS_LOG(ERROR) << "Run kernel failed in " << this->name();
    return RET_ERROR;
  }
  return RET_OK;
}
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_InstanceNorm, OpenCLKernelCreator<InstanceNormOpenCLKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_InstanceNorm, OpenCLKernelCreator<InstanceNormOpenCLKernel>)
}  // namespace mindspore::kernel
