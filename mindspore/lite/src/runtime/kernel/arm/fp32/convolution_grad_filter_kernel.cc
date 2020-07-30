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




#include "src/runtime/kernel/arm/fp32/convolution.h"
#include "src/runtime/kernel/arm/fp32/convolution_grad_filter_kernel.h"

#include "src/kernel_registry.h"
#include "src/runtime/kernel/arm/opclib/pack.h"
#include "src/runtime/kernel/arm/opclib/pack_ext.h"
#include "src/runtime/kernel/arm/fp32/gemm.h"



using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Conv2DGradFilter;

namespace mindspore::kernel {
int ConvolutionGradFilterCPUKernel::Init() {
  auto conv_param = (ConvParameter *)opParameter;
  //InitConvParam(conv_param);

  //dx is in input 0
  //x is in input 1

  //dw is output 0

//use def kNHWC_N
  conv_param->output_batch_ = this->inputs_.at(0)->shape().at(0);
  conv_param->input_batch_ = this->inputs_.at(1)->shape().at(0);
  conv_param->input_h_ = this->inputs_.at(1)->shape().at(1);
  conv_param->input_w_ = this->inputs_.at(1)->shape().at(2);
  //assume OutCh|kh|kw|In
  conv_param->input_channel_ = this->inputs_.at(1)->shape().at(3);
  conv_param->output_channel_ = this->outputs_.at(0)->shape().at(0);
  
  int ws_size = conv_param->output_h_*conv_param->output_w_*
                conv_param->kernel_h_*conv_param->kernel_w_*
                conv_param->input_channel_/conv_param->group_;

  workspace = new float [ws_size];
  return 0;
}

int ConvolutionGradFilterCPUKernel::InferShape() {
  if (2 != this->inputs_.size() ) {
    MS_LOG(ERROR) << "Conv2d Grad should has 2 inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Conv2d Grad should has one output";
    return -1;
  }


  auto *input_tensor = inputs_.at(1);
  auto *weight_tensor = outputs_.at(0);
  auto *out_tensor = inputs_.at(0);
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);
  MS_ASSERT(weight_tensor != nullptr);

  //auto in_shape = input_tensor->shape();
  //int input_h = in_shape.at(1);
  //int input_w = in_shape.at(2);
  int output_w = 0, output_h = 0;

  auto conv_param = (ConvParameter *)opParameter;
  output_h = out_tensor->shape()[1];
  output_w = out_tensor->shape()[2];

 // ConvInferShape((ConvParameter *)opParameter, input_h, input_w, &output_h, &output_w);

  std::vector<int> out_shape(4);
  
  out_shape.at(0) = conv_param->output_channel_;
  out_shape.at(1) = conv_param->kernel_h_;
  out_shape.at(2) = conv_param->kernel_w_;
  out_shape.at(3) = conv_param->input_channel_/conv_param->group_;

  //weight is output
  weight_tensor->set_shape(out_shape);
  weight_tensor->set_data_type(input_tensor->data_type());
  
  
  conv_param->output_h_ = output_h;
  conv_param->output_w_ = output_w;


  return 0;
}

int ConvolutionGradFilterCPUKernel::ReSize() { return 0; }

int ConvolutionGradFilterCPUKernel::Run() {
  auto conv_param = (ConvParameter *)opParameter;
  auto *input_dy = inputs_.at(0);
  auto *input_x = inputs_.at(1);
  auto *out_dw = outputs_.at(0);

  auto x_addr = reinterpret_cast<float *>(input_x->Data());
  auto dy_addr = reinterpret_cast<float *>(input_dy->Data());
  auto dw_addr = reinterpret_cast<float *>(out_dw->Data());

  int i, j;
  int nweights = out_dw->ElementsNum();
  int in_ch = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int k_h = conv_param->kernel_h_;//out_dw->shape()[1];
  int k_w = conv_param->kernel_w_;//out_dw->shape()[2];
  int batch = conv_param->output_batch_;
  int out_ch = conv_param->output_channel_;
  int groups = conv_param->group_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;

  int m =  out_h*out_w;   
  int n = k_h * k_w * in_ch / groups;    
  int k = out_ch/ groups;            

  
  //zero out pointer
  memset(dw_addr, 0, out_dw->Size());

  for (i = 0; i < batch; ++i) {
    for (j = 0; j < groups; ++j) {

        float *mat_a = dy_addr + (i*groups)*m*k + j*(out_ch/groups);
        float *mat_b = workspace;
        float *mat_c = dw_addr + j*nweights / groups;
        float *im = x_addr + (i*groups)* (in_ch / groups)*in_h*in_w + j*(in_ch / groups);

        im2row_hwc(im, mat_b, conv_param);                                   
        gemm(1, 1, k, n, m, 1, mat_a, out_ch, mat_b, m, 1, mat_c, n);
    }
  }



  //std::cout << "run succ" << std::endl;
  return 0;
}

kernel::LiteKernel *CpuConvGradFilterFp32KernelCreator(const std::vector<lite::tensor::Tensor *> &inputs,
                                               const std::vector<lite::tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::Context *ctx, const kernel::KernelKey &desc) {
 
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2DGradFilter);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionGradFilterCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name_
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Conv2DGradFilter, CpuConvGradFilterFp32KernelCreator)
}  // namespace mindspore::kernel
