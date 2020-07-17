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
#include "src/backend/arm/opclib/fullconnection.h"
#include "src/backend/opencl/kernel/matmul.h"
#include "src/backend/opencl/cl/fp16/matmul.cl.inc"
#include "src/backend/opencl/cl/fp32/matmul.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_FullConnection;
using mindspore::schema::PrimitiveType_MatMul;

namespace mindspore::kernel {

int MatMulOpenCLKernel::Init() {
  std::set<std::string> build_options;
  // build_options.emplace("-DPOOL_AVG");
  std::string source = kernel_source_fp32;
  std::string program_name = "MatMul";
  std::string kernel_name = "MatMul";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
  int ci = inputs_[1]->shape()[0];
  int co = inputs_[1]->shape()[1];
  sizeCI = {ci, UP_DIV(ci, 4)};
  sizeCO = {co, UP_DIV(co, 4)};
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());
  padWeight_ = reinterpret_cast<float *>(allocator->Malloc(sizeCI.s[1] * sizeCO.s[1] * 16 * sizeof(float)));
  return 0;
}

int MatMulOpenCLKernel::ReSize() { return 0; }

void MatMulOpenCLKernel::PadWeight(const float *weight, float *padWeight) {
  int divCI = sizeCI.s[1];
  int divCO = sizeCO.s[1];
  int index = 0;
  for (int i = 0; i < divCI; ++i) {
    for (int j = 0; j < divCO; ++j) {
      for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < 4; ++l) {
          int src_x = i * 4 + l;
          int src_y = j * 4 + k;
          if (src_x < sizeCI.s[0] && src_y < sizeCO.s[0]) {
            padWeight[index++] = weight[src_x * sizeCO.s[0] + src_y];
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
  int n = shapex[0];
  if (n > 1) {
    MS_LOG(ERROR) << "MatMul n > 1 not supported!";
    return 1;
  }
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  // local size should less than MAX_GROUP_SIZE
  std::vector<size_t> local = {64, 4};
  std::vector<size_t> global = {UP_ROUND(sizeCO.s[1], local[0]), 4};
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());
  cl::CommandQueue *command_queue = ocl_runtime->GetDefaultCommandQueue();
  cl::Buffer *inputx = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[0]->Data()));
  
  cl::Buffer *inputw = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(padWeight_));
  ocl_runtime->MapBuffer(*inputw, CL_MAP_WRITE, sizeCI.s[1] * sizeCO.s[1] * 16 * sizeof(float), command_queue, true);
  PadWeight(reinterpret_cast<float *>(inputs_[1]->Data()), padWeight_);
  ocl_runtime->UnmapBuffer(*inputw, padWeight_);
  cl::Buffer *bias;
  if (hasBias_) {
    bias = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[2]->Data()));
  }
  cl::Buffer *output = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(outputs_[0]->Data()));

  kernel_.setArg(0, *inputx);
  kernel_.setArg(1, *inputw);
  kernel_.setArg(2, *output);
  if (hasBias_) {
    kernel_.setArg(3, *bias);
  } else {
    kernel_.setArg(3, NULL);
  }
  kernel_.setArg(4, sizeCI);
  kernel_.setArg(5, sizeCO);
  kernel_.setArg(6, hasBias_?0 :1);
  ocl_runtime->RunKernel(kernel_, global, local, nullptr);
  return 0;
}

kernel::LiteKernel *OpenCLMatMulKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  bool hasBias = false;
  if (opParameter->type == PrimitiveType_FullConnection) {
    hasBias = ((FullconnectionParameter *)opParameter)->has_bias_;
  }
  auto *kernel = new MatMulOpenCLKernel((OpParameter *)opParameter, inputs, outputs, hasBias);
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
REG_KERNEL(kGPU, PrimitiveType_FullConnection, OpenCLMatMulKernelCreator)
}  // namespace mindspore::kernel
