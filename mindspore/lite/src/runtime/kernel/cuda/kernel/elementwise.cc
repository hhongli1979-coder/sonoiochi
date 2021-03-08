/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <map>
#include "src/kernel_registry.h"
#include "src/runtime/kernel/cuda/kernel/elementwise.h"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Add;
using mindspore::schema::PrimitiveType_Div;
using mindspore::schema::PrimitiveType_Maximum;
using mindspore::schema::PrimitiveType_Minimum;
using mindspore::schema::PrimitiveType_Mul;
using mindspore::schema::PrimitiveType_Sub;
namespace mindspore::kernel {
int ElementwiseCudaKernel::CheckSpecs() {
  int inputs_num = in_tensors_.size();
  if (inputs_num != 2) {
    MS_LOG(ERROR) << "Elementwise only supports 2 input Tensor but get " << inputs_num;
    return RET_ERROR;
  }
  int outputs_num = out_tensors_.size();
  if (outputs_num != 1) {
    MS_LOG(ERROR) << "Elementwise only supports 1 output Tensor but get " << outputs_num;
    return RET_ERROR;
  }

  if (in_tensors_[0]->IsConst() || in_tensors_[1]->IsConst()) {
    MS_LOG(ERROR) << "Elementwise only support two activation tensor yet.";
    return RET_ERROR;
  }

  return RET_OK;
}

int ElementwiseCudaKernel::Prepare() {
  switch (op_parameter_->type_) {
    case PrimitiveType_Add:
      element_op = nvinfer1::ElementWiseOperation::kSUM;
      break;
    case PrimitiveType_Sub:
      element_op = nvinfer1::ElementWiseOperation::kSUB;
      break;
    case PrimitiveType_Mul:
      element_op = nvinfer1::ElementWiseOperation::kPROD;
      break;
    case PrimitiveType_Div:
      element_op = nvinfer1::ElementWiseOperation::kDIV;
      break;
    case PrimitiveType_Maximum:
      element_op = nvinfer1::ElementWiseOperation::kMAX;
      break;
    case PrimitiveType_Minimum:
      element_op = nvinfer1::ElementWiseOperation::kMIN;
      break;
    default:
      MS_LOG(ERROR) << "Unsupported Elementwise op " << schema::EnumNamePrimitiveType(Type());
      return RET_ERROR;
  }
  return RET_OK;
}

int ElementwiseCudaKernel::InitWeights() {
  // Add support for const weight
  return RET_OK;
}

nvinfer1::ILayer *ElementwiseCudaKernel::AddToQueue(nvinfer1::INetworkDefinition *network,
                                                    const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) {
  auto pair = tensor_map.find(in_tensors_[0]);
  if (pair == tensor_map.end()) {
    MS_LOG(ERROR) << "Can't find input cuda tensor.";
    return nullptr;
  }
  auto cuda_input0 = pair->second;
  pair = tensor_map.find(in_tensors_[1]);
  if (pair == tensor_map.end()) {
    MS_LOG(ERROR) << "Can't find input cuda tensor.";
    return nullptr;
  }
  auto cuda_input1 = pair->second;
  output_layer_ = network->addElementWise(*cuda_input0, *cuda_input1, element_op);
  layers_.push_back(output_layer_);
  SetLayerName();
  return output_layer_;
}

REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Add, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Add, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Sub, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Sub, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Mul, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Mul, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Div, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Div, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Maximum, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Maximum, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Minimum, CudaKernelCreator<ElementwiseCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Minimum, CudaKernelCreator<ElementwiseCudaKernel>)
}  // namespace mindspore::kernel
