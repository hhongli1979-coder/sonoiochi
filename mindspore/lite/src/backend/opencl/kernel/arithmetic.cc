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

#include "src/backend/opencl/kernel/arithmetic.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/runtime/opencl/opencl_runtime.h"
#include "src/backend/opencl/kernel/arithmetic.h"
#ifndef PROGRAM_WITH_IL
#include "src/backend/opencl/cl/fp32/arithmetic.cl.inc"
#endif

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;

#define kArithOpInputNum 2
namespace mindspore::kernel {

int ArithmeticOpenCLKernel::Init() {
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  std::set<std::string> build_options;
  std::string program_name = "Arithmetic";
  std::string kernel_name = "Arithmetic";
#ifdef PROGRAM_WITH_IL
  ocl_runtime->CreateKernelFromIL(kernel_, kernel_name);
#else
  std::string source = kernel_source_fp32;
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
#endif
  return 0;
}

int ArithmeticOpenCLKernel::Run() {
  uint32_t element_num = outputs_[0]->ElementsNum();
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());
  std::vector<size_t> global = {element_num};
  std::vector<size_t> local;

  cl::Buffer *input0 = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[0]->Data()));
  cl::Buffer *input1 = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[1]->Data()));
  cl::Buffer *output = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(outputs_[0]->Data()));

#ifdef PROGRAM_WITH_IL
  clSetKernelArg(kernel_, 0, sizeof(cl_mem), &(*input0)());
  clSetKernelArg(kernel_, 1, sizeof(cl_mem), &(*input1)());
  clSetKernelArg(kernel_, 2, sizeof(cl_mem), &(*output)());
  clSetKernelArg(kernel_, 3, sizeof(size_t), &element_num);
#else
  kernel_.setArg(0, *input0);
  kernel_.setArg(1, *input1);
  kernel_.setArg(2, *output);
  kernel_.setArg(3, element_num);
#endif
  ocl_runtime->RunKernel(kernel_, global, local, nullptr);
  return 0;
}

kernel::LiteKernel *OpenCLArithmeticKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
                                                      OpParameter *opParameter, const lite::Context *ctx,
                                                      const kernel::KernelKey &desc) {
  auto *kernel = new ArithmeticOpenCLKernel((OpParameter *)opParameter, inputs, outputs);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "Create OpenCL Arithmetic kernel failed!";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (0 != ret) {
     MS_LOG(ERROR) << "Init kernel failed, name: Arithmetic";
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kGPU, PrimitiveType_Mul, OpenCLArithmeticKernelCreator)
REG_KERNEL(kGPU, PrimitiveType_Add, OpenCLArithmeticKernelCreator)
REG_KERNEL(kGPU, PrimitiveType_Sub, OpenCLArithmeticKernelCreator)
REG_KERNEL(kGPU, PrimitiveType_Div, OpenCLArithmeticKernelCreator)
}  // namespace mindspore::kernel
