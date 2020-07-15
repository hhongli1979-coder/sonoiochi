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
#include "src/backend/arm/opclib/op_comm.h"
#include "src/backend/opencl/kernel/matmul.h"
#include "src/backend/opencl/cl/fp16/matmul_fp16.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_MatMul;

namespace mindspore::kernel {

int MatMulOpenCLKernel::Init() {
  std::set<std::string> build_options;
  // build_options.emplace("-DPOOL_AVG");
  std::string source = kernelSourceFp16;
  std::string program_name = "MatMul";
  std::string kernel_name = "MatMul";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
  return 0;
}

int MatMulOpenCLKernel::ReSize() { return 0; }

void MatMulOpenCLKernel::PadWeight(const float *weight, float *padWeight, const int ci, const int co) {
  int divCI = UP_DIV(ci, 4);
  int divCO = UP_DIV(co, 4);
  int index = 0;
  for (int i = 0; i < divCI; ++i) {
    for (int j = 0; j < divCO; ++j) {
      for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < 4; ++l) {
          int src_x = i * 4 + l;
          int src_y = j * 4 + k;
          if (src_x < ci && src_y < co) {
            padWeight[index++] = weight[src_x * co + src_y];
          } else {
            padWeight[index++] = 0;
          }
        }
      }
    }
  }
}

int MatMulOpenCLKernel::Run() {
  std::vector<int> shapex = inputs_[0]->shape();
  std::vector<int> shapew = inputs_[1]->shape();
  int n = shapex[0];
  if (n > 1) {
    MS_LOG(ERROR) << "MatMul n > 1 not supported!";
    return 1;
  }
  int ci = shapew[0];
  int co = shapew[1];
  int divCI = UP_DIV(ci, 4);
  int divCO = UP_DIV(co, 4);
  cl_int2 sizeCI = {ci, divCI};
  cl_int2 sizeCO = {co, divCO};
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());
  std::vector<uint32_t> local = {64, 4};
  std::vector<uint32_t> global = {UP_ROUND(divCO, local[0]), 4};

  cl::Buffer *inputx = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[0]->Data()));
  float *padWeight = reinterpret_cast<float *>(allocator->Malloc(divCI * divCO * 16 * sizeof(float)));
  PadWeight(reinterpret_cast<float *>(inputs_[1]->Data()), padWeight, ci, co);
  cl::Buffer *inputw = reinterpret_cast<cl::Buffer *>(padWeight);
  cl::Buffer *output = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(outputs_[0]->Data()));

  kernel_.setArg(0, *inputx);
  kernel_.setArg(1, *inputw);
  kernel_.setArg(2, *output);
  kernel_.setArg(3, sizeCI);
  kernel_.setArg(4, sizeCO);
  ocl_runtime->RunKernel(kernel_, global, local, nullptr);
  allocator->Free(padWeight);
  return 0;
}

kernel::LiteKernel *OpenCLMatMulKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  auto *kernel = new MatMulOpenCLKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    // MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
    //               << ", type: " << lite::EnumNameOpT(opDef.attr_type());
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kGPU, PrimitiveType_MatMul, OpenCLMatMulKernelCreator)
}  // namespace mindspore::kernel
