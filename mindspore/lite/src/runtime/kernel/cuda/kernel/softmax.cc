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
#include "src/runtime/kernel/cuda/kernel/softmax.h"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_SoftMax;
namespace mindspore::kernel {
int SoftmaxCudaKernel::CheckSpecs() {
  int inputs_num = in_tensors_.size();
  if (inputs_num != 1) {
    MS_LOG(ERROR) << "Softmax only supports 1 input Tensor but get " << inputs_num;
    return RET_ERROR;
  }
  int outputs_num = out_tensors_.size();
  if (outputs_num != 1) {
    MS_LOG(ERROR) << "Softmax only supports 1 output Tensor but get " << outputs_num;
    return RET_ERROR;
  }

  return RET_OK;
}

int SoftmaxCudaKernel::Prepare() { return RET_OK; }

nvinfer1::ILayer *SoftmaxCudaKernel::AddToQueue(nvinfer1::INetworkDefinition *network,
                                                const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) {
  auto pair = tensor_map.find(in_tensors_[0]);
  if (pair == tensor_map.end()) {
    MS_LOG(ERROR) << "Can't find input cuda tensor.";
    return nullptr;
  }
  auto cuda_input = pair->second;
  auto softmax_layer = network->addSoftMax(*cuda_input);
  int axis = param_->axis_;
  if (axis < 0) {
    axis += in_tensors_[0]->shape().size();
  }
  softmax_layer->setAxes(1 << axis);
  output_layer_ = softmax_layer;
  layers_.push_back(output_layer_);
  SetLayerName();
  return output_layer_;
}

REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_SoftMax, CudaKernelCreator<SoftmaxCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_SoftMax, CudaKernelCreator<SoftmaxCudaKernel>)
}  // namespace mindspore::kernel
