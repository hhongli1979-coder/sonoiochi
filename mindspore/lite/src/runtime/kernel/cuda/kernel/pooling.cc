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
#include "src/runtime/gpu/cuda/cuda_utils.h"
#include "src/runtime/kernel/cuda/kernel/pooling.h"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Pooling;
namespace mindspore::kernel {
int PoolingCudaKernel::CheckSpecs() {
  int inputs_num = in_tensors_.size();
  if (inputs_num != 1) {
    MS_LOG(ERROR) << "Shuffle only supports 1 input Tensor but get " << inputs_num;
    return RET_ERROR;
  }
  int outputs_num = out_tensors_.size();
  if (outputs_num != 1) {
    MS_LOG(ERROR) << "Shuffle only supports 1 output Tensor but get " << outputs_num;
    return RET_ERROR;
  }
  if (param_->act_type_ != ActType_Relu && param_->act_type_ != ActType_Relu6 && param_->act_type_ != ActType_No) {
    MS_LOG(ERROR) << "Unsupported act type " << param_->act_type_;
    return RET_ERROR;
  }
  return RET_OK;
}

int PoolingCudaKernel::Prepare() { return RET_OK; }

nvinfer1::ILayer *PoolingCudaKernel::AddToQueue(nvinfer1::INetworkDefinition *network,
                                                const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) {
  auto pair = tensor_map.find(in_tensors_[0]);
  if (pair == tensor_map.end()) {
    MS_LOG(ERROR) << "Can't find input cuda tensor.";
    return nullptr;
  }
  auto cuda_input = pair->second;
  nvinfer1::PoolingType pooling_type;
  if (param_->pool_mode_ == PoolMode::PoolMode_AvgPool) {
    pooling_type = nvinfer1::PoolingType::kAVERAGE;
  } else {
    pooling_type = nvinfer1::PoolingType::kMAX;
  }
  auto pooling_layer =
    network->addPooling(*cuda_input, pooling_type, nvinfer1::DimsHW{param_->window_h_, param_->window_w_});
  if (pooling_layer == nullptr) {
    MS_LOG(ERROR) << "Create Pooling layer failed for create pooling.";
    return nullptr;
  }
  pooling_layer->setStride(nvinfer1::DimsHW{param_->stride_h_, param_->stride_w_});
  pooling_layer->setPrePadding(nvinfer1::Dims2{param_->pad_u_, param_->pad_l_});
  pooling_layer->setPostPadding(nvinfer1::Dims2{param_->pad_d_, param_->pad_r_});
  output_layer_ = pooling_layer;
  layers_.push_back(output_layer_);
  if (param_->act_type_ == ActType_Relu) {
    auto act_layer = network->addActivation(*(output_layer_->getOutput(0)), nvinfer1::ActivationType::kRELU);
    output_layer_ = act_layer;
  } else if (param_->act_type_ == ActType_Relu6) {
    auto act_layer = network->addActivation(*(output_layer_->getOutput(0)), nvinfer1::ActivationType::kCLIP);
    act_layer->setAlpha(0.f);
    act_layer->setBeta(6.f);
    output_layer_ = act_layer;
  }
  layers_.push_back(output_layer_);
  SetLayerName();
  return output_layer_;
}

REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Pooling, CudaKernelCreator<PoolingCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Pooling, CudaKernelCreator<PoolingCudaKernel>)
}  // namespace mindspore::kernel
