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
#include "src/backend/opencl/kernel/pooling2d.h"
#include "src/backend/opencl/cl/fp32/max_pool2d.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Pooling;

namespace mindspore {
namespace kernel {
int PoolingOpenCLKernel::Init() {
  std::set<std::string> build_options;
  // build_options.emplace("-DPOOL_AVG");
  std::string source = max_pool2d_source_fp32;
  std::string program_name;
  std::string kernel_name;
  if (parameter_->max_pooling_) {
    program_name = "MaxPooling2d";
    kernel_name = "MaxPooling2d";
  } else if (parameter_->avg_pooling_) {
    program_name = "AvgPooling2d";
    kernel_name = "AvgPooling2d";
  } else {
    MS_LOG(ERROR) << "Init `Pooling2d` kernel failed!";
    return -1;
  }

  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
  return 0;
}

int PoolingOpenCLKernel::InitBuffer() { return 0; }
int PoolingOpenCLKernel::ReSize() { return 0; }

int PoolingOpenCLKernel::Run() {
  uint32_t element_num = outputs_[0]->ElementsNum();
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());

  uint32_t X = parameter_->output_h_;
  uint32_t Y = parameter_->output_w_;
  uint32_t Z = UP_ROUND_DIV(parameter_->output_channel_, 4);
  std::vector<size_t> global = {X, Y, Z};
  std::vector<size_t> local={1, 1, 1};

  // attribute
  cl_int2 stride = {parameter_->stride_h_, parameter_->stride_w_};
  cl_int2 padding = {parameter_->pad_u_, parameter_->pad_l_};
  cl_int2 kernel_size = {parameter_->window_h_, parameter_->window_w_};
  cl_int4 input_size = {parameter_->input_batch_, parameter_->input_channel_, parameter_->input_h_,
                        parameter_->input_w_};
  cl_int4 output_size = {parameter_->output_batch_, parameter_->output_channel_, parameter_->output_h_,
                         parameter_->output_w_};

  std::cout << "global" << X << Y << Z << std::endl;
  std::cout << "input_size " << parameter_->input_h_ << parameter_->input_w_ << parameter_->input_channel_ << std::endl;
  std::cout << "output_size " << parameter_->output_h_ << parameter_->output_w_ << parameter_->output_channel_ << std::endl;

  ocl_runtime->SetKernelArg(kernel_,0, inputs_[0]->Data());
  ocl_runtime->SetKernelArg(kernel_,1, outputs_[0]->Data());
  ocl_runtime->SetKernelArg(kernel_,2, input_size);
  ocl_runtime->SetKernelArg(kernel_,3, output_size);
  ocl_runtime->SetKernelArg(kernel_,4, stride);
  ocl_runtime->SetKernelArg(kernel_,5, kernel_size);
  ocl_runtime->SetKernelArg(kernel_,6, padding);

  // run opengl kernel
  ocl_runtime->RunKernel(kernel_, global, local, nullptr);

  return 0;
}

kernel::LiteKernel *OpenCLPooling2dKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                 const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                 const lite::Context *ctx, const kernel::KernelKey &desc) {
  auto *kernel = new PoolingOpenCLKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    // MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
    //               << ", type: " << lite::EnumNameOpT(opDef.attr_type());
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kGPU, PrimitiveType_Pooling, OpenCLPooling2dKernelCreator)
}  // namespace kernel
}  // namespace mindspore
