/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/backend/arm/fp32/expandDims.h"
#include "schema/anf_ir_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_ExpandDims;

namespace mindspore::kernel {

int ExpandDimsCPUKernel::Init(){

  return 0;
}

int ExpandDimsCPUKernel::InferShape(){
  if (1 != this->inputs_.size()) {
    MS_LOG(ERROR) << "Add should has one inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return -1;
  }
  auto *in_tensor = inputs_.front();
  auto in_shape = in_tensor->shape();
  int dim = expandDims_param->dim;
  if(dim < 0){
    dim += in_shape.size() + 1;
  }
  if(dim > in_shape.size()){
    MS_LOG(ERROR) << "attribute dim out of range";
    return -1;
  }
  auto out_shape = inputs_.front()->shape();
  out_shape.insert(out_shape.begin() + dim, 1, 1);

  outputs_.front()->set_shape(out_shape);
  outputs_.front()->set_data_type(in_tensor->data_type());

  return 0;
}
int ExpandDimsCPUKernel::ReSize(){ return 0; }


int ExpandDimsCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  size_t data_size = inputs_.at(0)->Size();
  ExpandDims(input_ptr, output_ptr, data_size);
  return 0;
}

kernel::LiteKernel *CpuExpandsDimsFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                       const std::vector<tensor::Tensor *> &outputs,
                                                       OpParameter *opParameter, const lite::Context *ctx,
                                                       const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_ExpandDims);
  auto *kernel = new ExpandDimsCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  return kernel;
}

REG_OP(kCPU, PrimitiveType_ExpandDims, CpuExpandsDimsFp32KernelCreator)
}//mindspore::kernel
