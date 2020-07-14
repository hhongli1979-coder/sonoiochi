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

#include "src/kernel_registry.h"
#include "src/runtime/opencl/opencl_runtime.h"
#include "src/backend/opencl/kernel/depthwise_conv2d.h"
#include "src/backend/opencl/cl/fp16/depthwise_conv2d_fp16.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;


namespace mindspore::kernel {

int DepthwiseConv2dOpenCLKernel::Init() {
  std::set<std::string> build_options;
  //build_options.emplace("-DPOOL_AVG");
  std::string source = kernelSourceFp16;
  std::string program_name = "DepthwiseConv2d";
  std::string kernel_name = "DepthwiseConv2d";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
  return 0;
}
int DepthwiseConv2dOpenCLKernel::InitBuffer() {
  return 0;
}
int DepthwiseConv2dOpenCLKernel::ReSize() {
   return 0;
}

int DepthwiseConv2dOpenCLKernel::Run() {

  uint32_t element_num = outputs_[0]->ElementsNum();
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());
  std::vector<uint32_t> global = {element_num};
  std::vector<uint32_t> local = {32};

  cl::Buffer *src_data = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[0]->Data()));
  cl::Buffer *filters = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[1]->Data()));
  cl::Buffer *biases = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[2]->Data()));
  cl::Buffer *dst_data = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(outputs_[0]->Data()));
  float relu_clip1 = 6.0;
  int kernel_size[] = {parameter_->kernel_h_, parameter_->kernel_w_};               
  int stride[] = {parameter_->stride_h_, parameter_->stride_w_};                  
  int padding[] = {parameter_->pad_h_, parameter_->pad_w_};                    
  int dilation[] = {parameter_->dilation_h_, parameter_->dilation_w_};                   
  int src_size[] = {parameter_->input_batch_, parameter_->input_channel_, parameter_->input_h_, parameter_->input_w_};                   
  int dst_size[] = {parameter_->output_batch_, parameter_->output_channel_, parameter_->output_h_, parameter_->output_w_};                    

  kernel_.setArg(0, *src_data);
  kernel_.setArg(1, *filters);
  kernel_.setArg(2, *biases);
  kernel_.setArg(3, relu_clip1);
  kernel_.setArg(4, *dst_data);
  kernel_.setArg(5, kernel_size);
  kernel_.setArg(6, stride);
  kernel_.setArg(7, padding);
  kernel_.setArg(8, dilation);
  kernel_.setArg(9, src_size);
  kernel_.setArg(10, dst_size);

  ocl_runtime->RunKernel(kernel_, global, local, nullptr);
  return 0;
}

kernel::LiteKernel *OpenCLDepthwiseConv2dKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                         const std::vector<tensor::Tensor *> &outputs,
                                                         OpParameter *opParameter, const lite::Context *ctx,
                                                         const kernel::KernelKey &desc) {
  auto *kernel = new DepthwiseConv2dOpenCLKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    // MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
    //               << ", type: " << lite::EnumNameOpT(opDef.attr_type());
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kGPU, PrimitiveType_DepthwiseConv2D, OpenCLDepthwiseConv2dKernelCreator)
}  // namespace mindspore::kernel
