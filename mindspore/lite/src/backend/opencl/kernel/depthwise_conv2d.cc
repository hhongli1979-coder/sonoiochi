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

using mindspore::kernel::OP_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;


namespace mindspore::kernel {

int DepthwiseConv2dOpenCLKernel::Init() {
  auto ret = InferShape();
  if (ret != 0) {
    return ret;
  }
  std::set<std::string> build_options;
  //build_options.emplace("-DPOOL_AVG");
  std::string source = kernelSourceFp16;
  std::string program_name = "DepthwiseConv2d";
  std::string kernel_name = "DepthwiseConv2d";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
}

int DepthwiseConv2dOpenCLKernel::ReSize() { return 0; }

int DepthwiseConv2dOpenCLKernel::Run() {
  uint32_t element_num = outputs_[0]->ElementsNum();
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());
  std::vector<uint32_t> global = {element_num};
  std::vector<uint32_t> local = {32};

  cl::Buffer *input0 = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[0]->Data()));
  cl::Buffer *input1 = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[1]->Data()));
  cl::Buffer *output = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(outputs_[0]->Data()));

  kernel_.setArg(0, *input0);
  kernel_.setArg(1, *input1);
  kernel_.setArg(2, *output);
  kernel_.setArg(3, element_num);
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

REG_OP(kGPU, PrimitiveType_DepthwiseConv2D, OpenCLDepthwiseConv2dKernelCreator)
}  // namespace mindspore::kernel
