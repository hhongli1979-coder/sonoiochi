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
#include "src/runtime/kernel/cuda/kernel/conv2d.h"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Conv2D;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;
namespace mindspore::kernel {
int Conv2DCudaKernel::CheckSpecs() {
  int inputs_num = in_tensors_.size();
  if (inputs_num != 2 && inputs_num != 3) {
    MS_LOG(ERROR) << "Conv2D only supports 2 or 3 input Tensor but get " << inputs_num;
    return RET_ERROR;
  }
  int outputs_num = out_tensors_.size();
  if (outputs_num != 1) {
    MS_LOG(ERROR) << "Conv2D only supports 1 output Tensor but get " << outputs_num;
    return RET_ERROR;
  }

  int input_ndim = in_tensors_.at(kInputIndex)->shape().size();
  if (input_ndim != 4) {
    MS_LOG(ERROR) << "Conv2D only supports 4D input Tensor but get " << input_ndim << "D.";
    return RET_ERROR;
  }
  int output_ndim = out_tensors_.at(kOutputIndex)->shape().size();
  if (output_ndim != 4) {
    MS_LOG(ERROR) << "Conv2D only supports 4D output Tensor but get " << output_ndim << "D.";
    return RET_ERROR;
  }

  auto *filter_tensor = in_tensors_.at(kWeightIndex);
  int filter_ndim = filter_tensor->shape().size();
  if (filter_ndim != 4) {
    MS_LOG(ERROR) << "Conv2D only supports 4D filter Tensor but get " << filter_ndim << "D.";
    return RET_ERROR;
  }
  if (!filter_tensor->IsConst()) {
    MS_LOG(ERROR) << "Conv2D don't support non-constant filter yet.";
    return RET_ERROR;
  }

  auto *bias_tensor = in_tensors_.size() >= 3 ? in_tensors_.at(kBiasIndex) : nullptr;
  if (bias_tensor != nullptr && !bias_tensor->IsConst()) {
    MS_LOG(ERROR) << "Conv2D don't support non-constant bias yet.";
    return RET_ERROR;
  }
  if (param_->act_type_ != ActType_Relu && param_->act_type_ != ActType_Relu6 && param_->act_type_ != ActType_No) {
    MS_LOG(ERROR) << "Unsupported act type " << param_->act_type_;
    return RET_ERROR;
  }
  return RET_OK;
}

int Conv2DCudaKernel::Prepare() {
  auto ret = InitWeights();
  if (ret != RET_OK) {
    return ret;
  }
  return RET_OK;
}

int Conv2DCudaKernel::InitWeights() {
  auto filter_tensor = in_tensors_.at(kWeightIndex);
  auto filter = new (std::nothrow) nvinfer1::Weights();
  if (filter == nullptr) {
    MS_LOG(ERROR) << "malloc nv weight failed.";
    return RET_ERROR;
  }
  filter->count = filter_tensor->ElementsNum();
  filter->type = nvinfer1::DataType::kFLOAT;
  auto cuda_filter = cuda_runtime_->GetAllocator()->Malloc(filter_tensor->ElementsNum() * sizeof(float));
  if (cuda_filter == nullptr) {
    MS_LOG(ERROR) << "malloc host memory failed.";
    delete filter;
    return RET_ERROR;
  }
  auto dst_data = reinterpret_cast<float *>(cuda_filter);
  auto src_data = reinterpret_cast<float *>(filter_tensor->data_c());
  // OHWI -> GOIHW (GKCRS)
  auto filter_shape = filter_tensor->shape();
  int O = filter_shape[0];
  int H = filter_shape[1];
  int W = filter_shape[2];
  int I = filter_shape[3];
  for (int o = 0; o < O; o++) {
    for (int i = 0; i < I; i++) {
      for (int hw = 0; hw < H * W; hw++) {
        dst_data[(o * I + i) * H * W + hw] = src_data[(o * H * W + hw) * I + i];
      }
    }
  }
  filter->values = cuda_filter;
  weights_.push_back(filter);
  auto bias = new (std::nothrow) nvinfer1::Weights();
  if (bias == nullptr) {
    MS_LOG(ERROR) << "malloc nv weight failed.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < 3) {
    bias->count = 0;
    bias->type = nvinfer1::DataType::kFLOAT;
    bias->values = nullptr;
  } else {
    auto bias_tensor = in_tensors_[2];
    bias->count = bias_tensor->ElementsNum();
    bias->type = nvinfer1::DataType::kFLOAT;
    auto cuda_bias = cuda_runtime_->GetAllocator()->Malloc(bias_tensor->Size());
    if (cuda_bias == nullptr) {
      MS_LOG(ERROR) << "malloc host memory failed.";
      delete bias;
      return RET_ERROR;
    }
    memcpy(cuda_bias, in_tensors_[2]->data_c(), bias_tensor->Size());
    bias->values = cuda_bias;
  }
  weights_.push_back(bias);
  return RET_OK;
}

nvinfer1::ILayer *Conv2DCudaKernel::AddToQueue(nvinfer1::INetworkDefinition *network,
                                               const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) {
  auto cuda_input = tensor_map.find(in_tensors_[0]);
  if (cuda_input == tensor_map.end()) {
    MS_LOG(ERROR) << "Can't find input cuda tensor.";
    return nullptr;
  }
  int co = in_tensors_[1]->shape()[0];
  int h = in_tensors_[1]->shape()[1];
  int w = in_tensors_[1]->shape()[2];
  auto conv_layer =
    network->addConvolution(*(cuda_input->second), co, nvinfer1::DimsHW{h, w}, *weights_[0], *weights_[1]);
  if (conv_layer == nullptr) {
    MS_LOG(ERROR) << "Create convolution layer failed.";
    return nullptr;
  }
  conv_layer->setStride(nvinfer1::DimsHW{param_->stride_h_, param_->stride_w_});
  conv_layer->setDilation(nvinfer1::DimsHW{param_->dilation_h_, param_->dilation_w_});
  conv_layer->setPrePadding(nvinfer1::Dims2{param_->pad_u_, param_->pad_l_});
  conv_layer->setPostPadding(nvinfer1::Dims2{param_->pad_d_, param_->pad_r_});
  if (Type() == PrimitiveType_Conv2D) {
    conv_layer->setNbGroups(param_->group_);
  } else if (Type() == PrimitiveType_DepthwiseConv2D) {
    conv_layer->setNbGroups(co);
  }
  output_layer_ = conv_layer;
  layers_.push_back(conv_layer);
  if (param_->act_type_ == ActType_Relu) {
    auto act_layer = network->addActivation(*(output_layer_->getOutput(0)), nvinfer1::ActivationType::kRELU);
    output_layer_ = act_layer;
    layers_.push_back(act_layer);
  } else if (param_->act_type_ == ActType_Relu6) {
    auto act_layer = network->addActivation(*(output_layer_->getOutput(0)), nvinfer1::ActivationType::kCLIP);
    act_layer->setAlpha(0.f);
    act_layer->setBeta(6.f);
    output_layer_ = act_layer;
    layers_.push_back(act_layer);
  }
  SetLayerName();
  return output_layer_;
}

REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Conv2D, CudaKernelCreator<Conv2DCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Conv2D, CudaKernelCreator<Conv2DCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_DepthwiseConv2D, CudaKernelCreator<Conv2DCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_DepthwiseConv2D, CudaKernelCreator<Conv2DCudaKernel>)
}  // namespace mindspore::kernel
