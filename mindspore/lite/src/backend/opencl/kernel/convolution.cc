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

#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/runtime/opencl/opencl_runtime.h"
#include "src/backend/opencl/kernel/convolution.h"
#include "src/backend/opencl/cl/fp32/convolution.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {

int ConvolutionOpenCLKernel::Init() {
  MS_LOG(INFO) << "ConvolutionOpenCLKernel::Init()";
  std::set<std::string> build_options;
  std::string source = convolution_source_fp32;
  std::string program_name = "convolution";
  std::string kernel_name = "convolution";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();

  MS_LOG(INFO) << "start LoadSource()";
  ocl_runtime->LoadSource(program_name, source);

  MS_LOG(INFO) << "start BuildKernel()";
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
  return 0;
}

int ConvolutionOpenCLKernel::ReSize() { return 0; }

int ConvolutionOpenCLKernel::Run() {
  MS_LOG(INFO) << "ConvolutionOpenCLKernel::Run()";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  auto *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());

  auto param = reinterpret_cast<ConvParameter *>(opParameter);
  uint32_t OH = param->output_h_;
  uint32_t OW = param->output_w_;
  size_t OC_TILE_NUM = UP_DIV(param->output_channel_, C4NUM);
  std::vector<size_t> global = {OW, OH, OC_TILE_NUM};
  std::vector<size_t> local = {OW / 2, 1, OC_TILE_NUM};

  auto *input_buffer = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[0]->Data()));
  auto *weight_buffer = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[1]->Data()));
  auto *bias_buffer = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[2]->Data()));
  auto *output_buffer = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(outputs_[0]->Data()));

  cl_int4 input_shape = {param->input_batch_, param->input_h_, param->input_w_, param->input_channel_};
  cl_int4 weight_shape = {param->output_channel_, param->kernel_h_, param->kernel_w_, param->input_channel_};
  cl_int4 output_shape = {param->output_batch_, param->output_h_, param->output_w_, param->output_channel_};
  cl_int2 stride = {param->stride_h_, param->stride_w_};
  cl_int4 pad = {param->pad_u_, param->pad_d_, param->pad_l_, param->pad_r_};
  // cl_int2 dilation = {param->dilation_h_, param->dilation_w_};

  int arg_cn = 0;
  kernel_.setArg(arg_cn++, *input_buffer);
  kernel_.setArg(arg_cn++, *weight_buffer);
  kernel_.setArg(arg_cn++, *bias_buffer);
  kernel_.setArg(arg_cn++, *output_buffer);
  kernel_.setArg(arg_cn++, input_shape);
  kernel_.setArg(arg_cn++, weight_shape);
  kernel_.setArg(arg_cn++, output_shape);
  kernel_.setArg(arg_cn++, stride);
  kernel_.setArg(arg_cn++, pad);

  ocl_runtime->RunKernel(kernel_, global, local, nullptr);
  return 0;
}

kernel::LiteKernel *OpenCLConvolutionKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                   const std::vector<tensor::Tensor *> &outputs,
                                                   OpParameter *opParameter, const lite::Context *ctx,
                                                   const kernel::KernelKey &desc) {
  auto *kernel = new ConvolutionOpenCLKernel((OpParameter *)opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "Create OpenCL Convolution kernel failed!";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: Convolution";
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kGPU, PrimitiveType_Conv2D, OpenCLConvolutionKernelCreator)
}  // namespace mindspore::kernel
