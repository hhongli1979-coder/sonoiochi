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

#include "src/delegate/tensorrt/op/convolution_tensorrt.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"
#include "NvInfer.h"
#include "nnacl/pack.h"

namespace mindspore::lite {
int ConvolutionTensorRT::Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
          const std::vector<tensor::MSTensor *> &out_tensors) {
  // TODO
  return RET_OK;
}
int ConvolutionTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
              const std::vector<tensor::MSTensor *> &out_tensors) {
  auto conv_op = primitive->value_as_Conv2DFusion();
  if (conv_op == nullptr) {
    MS_LOG(ERROR) << "convert failed";
    return RET_ERROR;
  }
  if (in_tensors.size() < 2 || out_tensors.size() != 1) {
    MS_LOG(ERROR) << "invalid tensor size of conv";
    return RET_ERROR;
  }
  return RET_OK;
}
int ConvolutionTensorRT::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_Conv2DFusion) {
    MS_LOG(ERROR) << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << "network is invalid";
    return RET_ERROR;
  }
  // Conv2DFusion
  const schema::Conv2DFusion *conv_prim = this->GetPrimitive()->value_as_Conv2DFusion();
  if (conv_prim == nullptr) {
    MS_LOG(ERROR) << "op action convert failed";
    return RET_ERROR;
  }
  // transpose: NHWC->NCHW
  // TODO many input, no?
  nvinfer1::IShuffleLayer *transpose_layer_in = NHWC2NCHW(network, *tensorrt_in_tensors_[0]);
  if (transpose_layer_in == nullptr) {
    MS_LOG(ERROR) << "op action convert failed";
    return RET_ERROR;
  }
  this->SetLayer(transpose_layer_in);

  // conv
  int nbOutputMaps = conv_prim->out_channel();
  if (nbOutputMaps <= 0) {
    MS_LOG(ERROR) << "out_channel is invalid";
    return RET_ERROR;
  }

  nvinfer1::Dims *kernelSize = new nvinfer1::Dims;
  auto kernel_size = conv_prim->kernel_size();
  if (kernel_size == nullptr) {
    MS_LOG(ERROR) << "kernel_size is null";
    return RET_ERROR;
  }
  kernelSize->nbDims = (int)kernel_size->size();
  for (int i = 0; i < kernelSize->nbDims; i++) {
    kernelSize->d[i] = kernel_size->Get(i);
  }

  // transpose weight
  tensor::MSTensor *weight_tensor = in_tensors[1];
  nvinfer1::Weights *kernelWeights = new (std::nothrow) nvinfer1::Weights();
  if (kernelWeights == nullptr) {
    MS_LOG(ERROR) << "Weights create failed for kernel";
    return RET_ERROR;
  }
  kernelWeights->count = weight_tensor->ElementsNum();
  kernelWeights->type = nvinfer1::DataType::kFLOAT;  // TensorRTUtils::DataTypeConverter(weight_tensor->data_type());
  // TODO need memcpy to cuda?
  // TODO type size? tmp use float
  std::vector<int> weight_shape = weight_tensor->shape();
  float *src_val = reinterpret_cast<float *>(weight_tensor->data());
  // TODO free
  auto nchw_data = reinterpret_cast<float *>(malloc(weight_tensor->ElementsNum() * sizeof(float)));
  if (nchw_data == nullptr) {
    MS_LOG(ERROR) << "Malloc buffer failed.";
    return RET_ERROR;
  }
  PackNHWCToNCHWFp32(src_val, nchw_data, weight_shape[0], weight_shape[1] * weight_shape[2], weight_shape[3], 0, 0);
  kernelWeights->values = nchw_data;

  // transpose bias
  nvinfer1::Weights *biasWeights = new (std::nothrow) nvinfer1::Weights();
  if (biasWeights == nullptr) {
    MS_LOG(ERROR) << "Weights create failed";
    return RET_ERROR;
  }
  if (in_tensors.size() >= 3) {
    tensor::MSTensor *bias_tensor = in_tensors[2];
    biasWeights->type = DataTypeConverter(bias_tensor->data_type());
    biasWeights->values = bias_tensor->data();
    biasWeights->count = bias_tensor->ElementsNum();
  } else {
    biasWeights->type = nvinfer1::DataType::kFLOAT;
    biasWeights->count = 0;
    biasWeights->values = nullptr;
  }

  nvinfer1::IConvolutionLayer *conv_layer_ = network->addConvolutionNd(*transpose_layer_in->getOutput(0), nbOutputMaps,
                                                                       *kernelSize, *kernelWeights, *biasWeights);

  if (conv_layer_ == nullptr) {
    MS_LOG(ERROR) << "ConvolutionLayer failed";
    return RET_ERROR;
  }

  // add params
  SetAttributes(conv_prim, conv_layer_);
  this->SetLayer(conv_layer_);

  nvinfer1::ILayer *activation_layer_ = nullptr;
  if (conv_prim->activation_type() == schema::ActivationType::ActivationType_NO_ACTIVATION) {
    activation_layer_ = conv_layer_;
  } else if (conv_prim->activation_type() == schema::ActivationType::ActivationType_RELU) {
    activation_layer_ = network->addActivation(*conv_layer_->getOutput(0), nvinfer1::ActivationType::kRELU);
    if (activation_layer_ == nullptr) {
      MS_LOG(ERROR) << "addActivation for conv failed";
      return RET_ERROR;
    }
    this->SetLayer(activation_layer_);
  } else if (conv_prim->activation_type() == schema::ActivationType::ActivationType_RELU6) {
    auto activation = network->addActivation(*conv_layer_->getOutput(0), nvinfer1::ActivationType::kCLIP);
    if (activation == nullptr) {
      MS_LOG(ERROR) << "addActivation for conv failed";
      return RET_ERROR;
    }
    activation->setAlpha(0);
    activation->setBeta(6);
    activation_layer_ = activation;
    this->SetLayer(activation_layer_);
  } else {
    MS_LOG(DEBUG) << "Unsupported op action type for conv TensorRT: " << conv_prim->activation_type();
    return RET_ERROR;
  }

  // transpose: NCHW->NHWC
  nvinfer1::IShuffleLayer *transpose_layer_out = NCHW2NHWC(network, *activation_layer_->getOutput(0));
  if (transpose_layer_out == nullptr) {
    MS_LOG(ERROR) << "op action convert failed";
    return RET_ERROR;
  }
  this->SetLayer(transpose_layer_out);

  this->AddInnerOutTensors(transpose_layer_out->getOutput(0));
  return RET_OK;
}

void ConvolutionTensorRT::SetAttributes(const schema::Conv2DFusion *conv_prim,
                                        nvinfer1::IConvolutionLayer *conv_layer_) {
  auto stride = conv_prim->stride();
  if (stride != nullptr) {
    auto stride_val = std::vector<int64_t>(stride->begin(), stride->end());
    nvinfer1::Dims *dims = DimsConverter(stride_val);
    if (dims != nullptr) {
      conv_layer_->setStrideNd(*dims);
    }
  }

  auto dilation = conv_prim->dilation();
  if (dilation != nullptr) {
    auto dilation_val = std::vector<int64_t>(dilation->begin(), dilation->end());
    nvinfer1::Dims *dims = DimsConverter(dilation_val);
    if (dims != nullptr) {
      conv_layer_->setDilationNd(*dims);
    }
  }

  int nbGroups = conv_prim->group();
  if (nbGroups > 0) {
    conv_layer_->setNbGroups(nbGroups);
  }

  schema::PadMode pad_mode = conv_prim->pad_mode();
  if (pad_mode == schema::PadMode::PadMode_SAME) {
    conv_layer_->setPaddingMode(nvinfer1::PaddingMode::kSAME_UPPER);
  } else {
    auto padding = conv_prim->pad_list();
    if (padding != nullptr) {
      auto padding_val = std::vector<int64_t>(padding->begin(), padding->end());
      nvinfer1::Dims *dims = new (std::nothrow) nvinfer1::Dims();
      if (dims == nullptr) {
        MS_LOG(ERROR) << "DimsConverter create Dims failed";
      }
      if (padding_val.size() == 4) {
        dims->nbDims = 2;
        dims->d[0] = padding_val[0];
        dims->d[1] = padding_val[2];
      }
      if (dims != nullptr) {
        conv_layer_->setPaddingNd(*dims);
      }
    }
  }
}
nvinfer1::Dims *ConvolutionTensorRT::DimsConverter(std::vector<int64_t> vetcor) {
  nvinfer1::Dims *dims = new (std::nothrow) nvinfer1::Dims();
  if (dims == nullptr) {
    MS_LOG(ERROR) << "DimsConverter create Dims failed";
    return nullptr;
  }
  if (!vetcor.empty() && vetcor.size() >= 1) {
    dims->nbDims = vetcor.size();
    for (int i = 0; i < dims->nbDims; i++) {
      dims->d[i] = vetcor[i];
    }
  }
  return dims;
}
}  // namespace mindspore::lite
