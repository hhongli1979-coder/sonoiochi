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
#include "src/backend/opencl/cl/fp32/convolution_fp32.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {

int ConvolutionOpenCLKernel::Init() {
    printf("start ConvolutionOpenCLKernel::Init()\n");
    std::set<std::string> build_options;
    std::string source = kernel_source_fp32;
    std::string program_name = "Convolution";
    std::string kernel_name = "Convolution";
    auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
    ocl_runtime->LoadSource(program_name, source);
    return 0;
//    ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
//    return 0;
}

int ConvolutionOpenCLKernel::ReSize() {
    return 0;
}

int DivideRoundUp(int n, int div)
{
    int q = n / div;
    return n % div == 0 ? q : q + 1;
}

int ConvolutionOpenCLKernel::Run() {
    auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
    lite::OpenCLAllocator *allocator = dynamic_cast<lite::OpenCLAllocator *>(ocl_runtime->GetAllocator());

    // NHWC
    uint32_t OH = parameter_->output_w_;
    uint32_t OW = parameter_->output_h_;
    uint32_t OC = DivideRoundUp(parameter_->output_channel_, 4);
    std::vector<size_t> global = {OH, OW, OC};
    std::vector<size_t> local={1, 1, 1};

    cl::Buffer *src_data = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[0]->Data()));
    cl::Buffer *filters = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[1]->Data()));
    cl::Buffer *biases = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(inputs_[2]->Data()));
    cl::Buffer *dst_data = reinterpret_cast<cl::Buffer *>(allocator->GetDeviceBuffer(outputs_[0]->Data()));
    cl_int4 src_size = {parameter_->input_batch_, parameter_->input_channel_, parameter_->input_h_, parameter_->input_w_};
    cl_int4 dst_size = {parameter_->output_batch_, parameter_->output_channel_, parameter_->output_h_, parameter_->output_w_};
    cl_int4 filter_size = {parameter_->output_channel_, parameter_->input_channel_, parameter_->kernel_h_, parameter_->kernel_w_};
    cl_int2 stride = {parameter_->stride_h_, parameter_->stride_w_};
    cl_int4 padding = {parameter_->pad_u_, parameter_->pad_d_, parameter_->pad_l_, parameter_->pad_r_};
    cl_int2 dilation = {parameter_->dilation_h_, parameter_->dilation_w_};

    int arg_cn = 0;
    kernel_.setArg(arg_cn++, *src_data);
    kernel_.setArg(arg_cn++, *filters);
//    kernel_.setArg(2, *biases);
//    kernel_.setArg(3, relu_clip1);
    kernel_.setArg(arg_cn++, *dst_data);
    kernel_.setArg(arg_cn++, src_size);
    kernel_.setArg(arg_cn++, dst_size);
    kernel_.setArg(arg_cn++, filter_size);
    kernel_.setArg(arg_cn++, stride);
    kernel_.setArg(arg_cn++, padding);
//    kernel_.setArg(arg_cn++, dilation);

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
