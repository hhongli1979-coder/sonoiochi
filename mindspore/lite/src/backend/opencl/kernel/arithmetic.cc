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
#include "src/backend/opencl/kernel/arithmetic.h"

using mindspore::kernel::OP_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Add;
using mindspore::schema::PrimitiveType_Mul;
using mindspore::schema::PrimitiveType_Sub;
using mindspore::schema::PrimitiveType_Div;

const char *kernelSource =                                       "\n" \  
"#pragma OPENCL EXTENSION cl_khr_fp64 : enable                    \n" \  
"__kernel void Arithmetic(__global float *a,                      \n" \  
"                         __global float *b,                      \n" \  
"                         __global float *c,                      \n" \  
"                         const unsigned int n)                   \n" \  
"{                                                                \n" \  
"    int id = get_global_id(0);                                   \n" \  
"    //Make sure we do not go out of bounds                       \n" \  
"    if (id < n) {                                                \n" \  
"        c[id] = a[id] + b[id];                                   \n" \  
"    }                                                            \n" \  
"}                                                                \n";

#define kArithOpInputNum 2
namespace mindspore::kernel {

int ArithmeticOpenCLKernel::Init() {
  auto ret = InferShape();
  if (ret != 0) {
    return ret;
  }
  std::set<std::string> build_options;
  //build_options.emplace("-DPOOL_AVG");
  std::string source = kernelSource;
  std::string program_name = "Arithmetic";
  std::string kernel_name = "Arithmetic";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->LoadSource(program_name, source);
  ocl_runtime->BuildKernel(kernel_, program_name, kernel_name, build_options);
}

int ArithmeticOpenCLKernel::InferShape() {
  if (inputs_.size() != kArithOpInputNum) {
    // MS_LOG(ERROR) << "The number of input must be " << kArithOpInputNum << ", nodeName: " << name);
    return -1;
  }
  //  if (outputs_.size() != kArithOpOutputNum) {
  ////    MS_LOG(ERROR) << "The number of output must be " << kArithOpOutputNum << ", nodeName: " << name;
  //    return -1;
  //  }
  auto tensor0 = inputs_[0];
  auto tensor1 = inputs_[1];
  auto outTensor = outputs_.front();

  MS_ASSERT(tensor0 != nullptr);
  MS_ASSERT(tensor1 != nullptr);
  MS_ASSERT(outTensor != nullptr);

  //  if (tensor0->data_type() != tensor1->data_type()) {
  ////    MS_LOG(ERROR) << "All inputs should have same dataType, " << tensor0->data_type() << " vs " <<
  /// tensor1->data_type() /                  << ", nodeName: " << name;
  //    return -1;
  //  }

  auto inShape0 = tensor0->shape();
  auto inShape1 = tensor1->shape();
  arithmeticParameter_->ndim_ = inShape0.size();

  if (inShape0.size() < inShape1.size()) {
    arithmeticParameter_->ndim_ = inShape1.size();
    auto fillDimNum = inShape1.size() - inShape0.size();
    int j = 0;
    for (int i = 0; i < inShape1.size(); i++) {
      if (i < fillDimNum) {
        arithmeticParameter_->in_shape0_[i] = 1;
      } else {
        arithmeticParameter_->in_shape0_[i] = inShape0[j++];
      }
      arithmeticParameter_->in_shape1_[i] = inShape1[i];
    }
  } else if (inShape0.size() > inShape1.size()) {
    arithmeticParameter_->ndim_ = inShape0.size();
    int j = 0;
    auto fillDimNum = inShape0.size() - inShape1.size();
    for (int i = 0; i < inShape0.size(); i++) {
      if (i < fillDimNum) {
        arithmeticParameter_->in_shape1_[i] = 1;
      } else {
        arithmeticParameter_->in_shape1_[i] = inShape1[j++];
      }
      arithmeticParameter_->in_shape0_[i] = inShape0[i];
    }
  } else {
    for (int i = 0; i < inShape0.size(); i++) {
      arithmeticParameter_->in_shape1_[i] = inShape1[i];
      arithmeticParameter_->in_shape0_[i] = inShape0[i];
    }
  }

  arithmeticParameter_->broadcasting_ = false;
  std::vector<int> out_shape;
  for (size_t i = 0; i < arithmeticParameter_->ndim_; i++) {
    if (arithmeticParameter_->in_shape0_[i] != arithmeticParameter_->in_shape1_[i]) {
      arithmeticParameter_->broadcasting_ = true;

      if (arithmeticParameter_->in_shape0_[i] == 1) {
        arithmeticParameter_->out_shape_[i] = arithmeticParameter_->in_shape1_[i];
      } else if (arithmeticParameter_->in_shape1_[i] == 1) {
        arithmeticParameter_->out_shape_[i] = arithmeticParameter_->in_shape0_[i];
      } else {
        MS_LOG(ERROR) << "shapes of input tensors can not be broadCasted";
        return -1;
      }
    } else {
      arithmeticParameter_->out_shape_[i] = arithmeticParameter_->in_shape0_[i];
    }
    out_shape.push_back(arithmeticParameter_->out_shape_[i]);
  }
  outTensor->set_shape(out_shape);
  outTensor->set_data_type(tensor0->data_type());
  return 0;
}

int ArithmeticOpenCLKernel::ReSize() { return 0; }

int ArithmeticOpenCLKernel::Run() {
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

kernel::LiteKernel *OpenCLArithmeticKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                      const std::vector<tensor::Tensor *> &outputs,
                                                      OpParameter *opParameter, const lite::Context *ctx,
                                                      const kernel::KernelKey &desc) {
  // parameter->op_parameter.name = opDef.name()->str().data();
  //  parameter->op_parameter.type = lite::EnumNameOpT(opDef.attr_type();
  auto *kernel = new ArithmeticOpenCLKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (0 != ret) {
    // MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
    //               << ", type: " << lite::EnumNameOpT(opDef.attr_type());
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kGPU, PrimitiveType_Mul, OpenCLArithmeticKernelCreator)
REG_OP(kGPU, PrimitiveType_Add, OpenCLArithmeticKernelCreator)
REG_OP(kGPU, PrimitiveType_Sub, OpenCLArithmeticKernelCreator)
REG_OP(kGPU, PrimitiveType_Div, OpenCLArithmeticKernelCreator)
}  // namespace mindspore::kernel
