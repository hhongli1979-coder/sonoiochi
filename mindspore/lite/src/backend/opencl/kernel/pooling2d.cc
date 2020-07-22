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
#include "src/runtime/opencl/opencl_wrapper.h"
#include "src/runtime/opencl/opencl_runtime.h"
#include "src/backend/opencl/image_format.h"
#include "src/backend/opencl/utils.h"
#include "src/backend/opencl/kernel/pooling2d.h"
#include "src/backend/opencl/cl/fp32/max_pool2d.cl.inc"
#include "src/backend/opencl/cl/fp32/avg_pool2d.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Pooling;

namespace mindspore {
namespace kernel {
int PoolingOpenCLKernel::Init() {
  std::set<std::string> build_options;
  // build_options.emplace("-DPOOL_AVG");
  std::string source;
  std::string program_name;
  std::string kernel_name;
  if (parameter_->max_pooling_) {
      source = max_pool2d_source_fp32;
    program_name = "MaxPooling2dImage2d";
    kernel_name = "MaxPooling2dImage2d";
  } else if (parameter_->avg_pooling_) {
      source = avg_pool2d_source_fp32;
    program_name = "AvgPooling2dImage2d";
    kernel_name = "AvgPooling2dImage2d";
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
  std::vector<size_t> local = {1, 1, 1};

  // attribute
  cl_int2 stride = {parameter_->stride_h_, parameter_->stride_w_};
  cl_int2 padding = {parameter_->pad_u_, parameter_->pad_l_};
  cl_int2 kernel_size = {parameter_->window_h_, parameter_->window_w_};
  cl_int4 input_shape = {parameter_->input_h_, parameter_->input_w_, parameter_->input_channel_,
                         UP_ROUND_DIV(parameter_->input_channel_, 4)};
  cl_int4 output_shape = {parameter_->output_h_, parameter_->output_w_, parameter_->output_channel_,
                          UP_ROUND_DIV(parameter_->output_channel_, 4)};

  std::cout << "global" << X << Y << Z << std::endl;
  std::cout << "input_size " << parameter_->input_h_ << parameter_->input_w_ << parameter_->input_channel_ << std::endl;
  std::cout << "output_size " << parameter_->output_h_ << parameter_->output_w_ << parameter_->output_channel_
            << std::endl;

  cl_image_desc image_desc;
  {
    image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    image_desc.image_width = parameter_->input_w_;
    image_desc.image_height = parameter_->input_h_;
    image_desc.image_depth = parameter_->input_channel_;
    image_desc.image_row_pitch = 0;
    image_desc.image_slice_pitch = 0;
    image_desc.num_mip_levels = 0;
    image_desc.num_samples = 0;
    image_desc.buffer = nullptr;
  }

  cl::ImageFormat image_format;
  {
    image_format.image_channel_order = CL_RGBA;
    image_format.image_channel_data_type = ToImageChannelType(inputs_[0]->data_type());
  }

  cl_int in_error_code, out_error_code;
  cl::Image2D in_mem(*ocl_runtime->Context(), CL_MEM_READ_WRITE , image_format, parameter_->input_h_,
                     parameter_->input_w_ * Z, 0, nullptr, &in_error_code);
  cl::Image2D out_mem(*ocl_runtime->Context(), CL_MEM_READ_WRITE , image_format, parameter_->output_h_,
                      parameter_->output_w_ * Z, 0, nullptr, &out_error_code);
  if (in_error_code != CL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to create Texture2D (clCreateImage) in mem - " << CLErrorCodeToString(in_error_code);
    return -1;
  }
  if (out_error_code != CL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to create Texture2D (clCreateImage) out mem - " << CLErrorCodeToString(out_error_code);
    return -1;
  }

  auto origin = cl::array<cl::size_type, 3U>{0, 0, 0};
  auto region = cl::array<cl::size_type, 3U>{X, Y, Z};
  ocl_runtime->GetDefaultCommandQueue()->enqueueWriteImage(in_mem, CL_TRUE, origin, region, 0, 0, inputs_[0]->Data());
  int arg_idx = 0;

  ocl_runtime->SetKernelArg(kernel_, arg_idx++, in_mem);
  ocl_runtime->SetKernelArg(kernel_, arg_idx++, out_mem);
  ocl_runtime->SetKernelArg(kernel_, arg_idx++, input_shape);
  ocl_runtime->SetKernelArg(kernel_, arg_idx++, output_shape);
  ocl_runtime->SetKernelArg(kernel_, arg_idx++, stride);
  ocl_runtime->SetKernelArg(kernel_, arg_idx++, kernel_size);
  ocl_runtime->SetKernelArg(kernel_, arg_idx++, padding);

  // run opengl kernel
  ocl_runtime->RunKernel(kernel_, global, local, nullptr);

  ocl_runtime->GetDefaultCommandQueue()->enqueueReadImage(out_mem, CL_TRUE, origin, region, 0, 0, outputs_[0]->Data());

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
