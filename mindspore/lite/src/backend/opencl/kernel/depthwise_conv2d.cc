/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "src/backend/opencl/kernel/depthwise_conv2d.h"
#include <string>
#include <set>
#include "src/kernel_registry.h"
#include "src/runtime/opencl/opencl_runtime.h"
#include "src/backend/arm/fp32/convolution_depthwise.h"
#include "src/backend/arm/opclib/pack.h"
#include "src/backend/opencl/cl/fp16/depthwise_conv2d.cl.inc"
#include "src/backend/opencl/cl/fp32/depthwise_conv2d.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;


namespace mindspore::kernel {

int DepthwiseConv2dOpenCLKernel::Init() {
  std::set<std::string> build_options;
  // build_options.emplace("-DPOOL_AVG");
#ifdef ENABLE_FP16
  std::string source = depthwise_conv2d_source_fp16;
#else
  std::string source = depthwise_conv2d_source_fp32;
#endif
  std::string program_name = "DepthwiseConv2d";
  std::string kernel_name = "DepthwiseConv2d_NC4HW4";
  auto io_NHWC4 = inputs_[0]->GetFormat() == schema::Format_NHWC4 && outputs_[0]->GetFormat() == schema::Format_NHWC4;
  auto io_NC4HW4 = inputs_[0]->GetFormat() == schema::Format_NC4HW4 && outputs_[0]->GetFormat() == schema::Format_NC4HW4;
  if (!io_NHWC4 && !io_NC4HW4) {
    MS_LOG(ERROR) << "input and output data_format not support!";
  }
  if (io_NHWC4) {
    kernel_name = "DepthwiseConv2d_NHWC4";
  }
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
  this->InitBuffer();
  return 0;
}
int DepthwiseConv2dOpenCLKernel::InitBuffer() {
  auto parameter = reinterpret_cast<ConvParameter*>(opParameter);
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());

  // weight: o, h, w, i; o == group, i == 1
  auto origin_weight = reinterpret_cast<FLOAT_t *>(inputs_.at(kWeightIndex)->Data());
  int CO4 = UP_DIV(outputs_[0]->Channel(), C4NUM);
  int pack_weight_size = C4NUM * CO4 * parameter->kernel_h_ * parameter->kernel_w_;

  packed_weight_ = reinterpret_cast<FLOAT_t *>(allocator->Malloc(pack_weight_size * sizeof(FLOAT_t)));
  packed_weight_ = reinterpret_cast<FLOAT_t *>(allocator->MapBuffer(packed_weight_, CL_MAP_WRITE, nullptr, true));
  int plane = parameter->kernel_h_ * parameter->kernel_w_;
#ifdef ENABLE_FP16
  PackNCHWToNC4HW4Fp16(origin_weight, packed_weight_, 1, plane, outputs_[0]->Channel());
#else
  PackNCHWToNC4HW4Fp32(origin_weight, packed_weight_, 1, plane, outputs_[0]->Channel());
  // memcpy(packed_weight_, origin_weight, pack_weight_size * sizeof(FLOAT_t));
#endif

  allocator->UnmapBuffer(packed_weight_);

  // init bias
  if (inputs_.size() == kInputSize2) {
    bias_data_ = reinterpret_cast<FLOAT_t *>(allocator->Malloc(C4NUM * CO4 * sizeof(FLOAT_t)));
    bias_data_ = reinterpret_cast<FLOAT_t *>(allocator->MapBuffer(bias_data_, CL_MAP_WRITE, nullptr, true));
    memset(bias_data_, 0, C4NUM * CO4 * sizeof(FLOAT_t));
    auto ori_bias = reinterpret_cast<FLOAT_t *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias, outputs_[0]->Channel() * sizeof(FLOAT_t));
    allocator->UnmapBuffer(bias_data_);
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }
  return 0;
}
int DepthwiseConv2dOpenCLKernel::ReSize() {
  return 0;
}

int DepthwiseConv2dOpenCLKernel::Run() {
  auto parameter = reinterpret_cast<ConvParameter*>(opParameter);
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  size_t CO4 = UP_DIV(outputs_[0]->Channel(), C4NUM);
  size_t CI4 = UP_DIV(inputs_[0]->Channel(), C4NUM);
  std::vector<size_t> global = {(size_t)outputs_[0]->Width(), (size_t)outputs_[0]->Height(), CO4};
  std::vector<size_t> local = {1, 1, 1};

  float relu_clip1 = 6.0;
  cl_int2 kernel_size = {parameter->kernel_h_, parameter->kernel_w_};
  cl_int2 stride = {parameter->stride_h_, parameter->stride_w_};
  cl_int2 padding = {-parameter->pad_h_, -parameter->pad_w_};
  cl_int2 dilation = {parameter->dilation_h_, parameter->dilation_w_};
  cl_int4 src_size = {inputs_[0]->Width(), inputs_[0]->Height(), (cl_int)CI4, inputs_[0]->Batch()};
  cl_int4 dst_size = {(cl_int)outputs_[0]->Width(), (cl_int)outputs_[0]->Height(), (cl_int)CO4,
                      (cl_int)outputs_[0]->Batch()};
  ocl_runtime->SetKernelArg(kernel_, 0, inputs_[0]->Data());
  ocl_runtime->SetKernelArg(kernel_, 1, packed_weight_);
  ocl_runtime->SetKernelArg(kernel_, 2, bias_data_);
  ocl_runtime->SetKernelArg(kernel_, 3, relu_clip1);
  ocl_runtime->SetKernelArg(kernel_, 4, outputs_[0]->Data());
  ocl_runtime->SetKernelArg(kernel_, 5, kernel_size);
  ocl_runtime->SetKernelArg(kernel_, 6, stride);
  ocl_runtime->SetKernelArg(kernel_, 7, padding);
  ocl_runtime->SetKernelArg(kernel_, 8, dilation);
  ocl_runtime->SetKernelArg(kernel_, 9, src_size);
  ocl_runtime->SetKernelArg(kernel_, 10, dst_size);

  ocl_runtime->RunKernel(kernel_, global, local, nullptr);
  return 0;
}

kernel::LiteKernel *OpenCLDepthwiseConv2dKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                         const std::vector<tensor::Tensor *> &outputs,
                                                         OpParameter *opParameter, const lite::Context *ctx,
                                                         const kernel::KernelKey &desc) {
  auto *kernel = new DepthwiseConv2dOpenCLKernel(reinterpret_cast<OpParameter *>(opParameter), inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init DepthwiseConv2dOpenCLKernel failed!";
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kGPU, PrimitiveType_DepthwiseConv2D, OpenCLDepthwiseConv2dKernelCreator)
}  // namespace mindspore::kernel
