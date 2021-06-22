/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "src/delegate/tensorrt/op/tensorrt_convolution.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"
#include "nnacl/pack.h"

namespace mindspore::lite {

int ConvolutionTensorRTOp::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_Conv2DFusion) {
    MS_LOG(ERROR) << op_tag << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << op_tag << "network is invalid";
    return RET_ERROR;
  }
  // Conv2DFusion
  const schema::Conv2DFusion *ms_op = this->GetPrimitive()->value_as_Conv2DFusion();
  if (ms_op == nullptr) {
    MS_LOG(ERROR) << op_tag << "op action convert failed";
    return RET_ERROR;
  }
  // transpose: NHWC->NCHW
  // TODO many input, no?
  nvinfer1::IShuffleLayer *transpose_layer_in = NHWC2NCHW(network, *tensorrt_in_tensors_[0]);
  if (transpose_layer_in == nullptr) {
    MS_LOG(ERROR) << op_tag << "op action convert failed";
    return RET_ERROR;
  }
  this->SetLayer(transpose_layer_in);

  // conv
  int nbOutputMaps = ms_op->out_channel();
  if (nbOutputMaps <= 0) {
    MS_LOG(ERROR) << op_tag << "out_channel is invalid";
    return RET_ERROR;
  }

  nvinfer1::Dims *kernelSize = new nvinfer1::Dims;
  auto kernel_size = ms_op->kernel_size();
  if (kernel_size == nullptr) {
    MS_LOG(ERROR) << op_tag << "kernel_size is null";
    return RET_ERROR;
  }
  kernelSize->nbDims = (int)kernel_size->size();
  for (int i = 0; i < kernelSize->nbDims; i++) {
    kernelSize->d[i] = kernel_size->Get(i);
  }

  // transpose weight
  tensor::MSTensor *weight_tensor = in_tensors[1];
  nvinfer1::Weights *kernelWeights = new (std::nothrow)nvinfer1::Weights();
    if (kernelWeights == nullptr) {
    MS_LOG(ERROR) <<  op_tag << "Weights create failed for kernel";
    return RET_ERROR;
  }
  kernelWeights->count = weight_tensor->ElementsNum();
  kernelWeights->type = nvinfer1::DataType::kFLOAT;//TensorRTUtils::DataTypeConverter(weight_tensor->data_type());
  // TODO type size? tmp use float
  std::cout << op_tag << "liuxu kernelWeights->type: " << (int)kernelWeights->type << std::endl;
  // IHWO -> GOIHW
  std::vector<int> weight_shape = weight_tensor->shape();
  float *src_val = reinterpret_cast<float *>(weight_tensor->data());
  // TODO free
  auto nchw_data = reinterpret_cast<float *>(malloc(weight_tensor->ElementsNum() * sizeof(float)));
  if (nchw_data == nullptr) {
    MS_LOG(ERROR) << "malloc buffer failed.";
  }
  PackNHWCToNCHWFp32(src_val, nchw_data, weight_shape[0], weight_shape[1] * weight_shape[2], weight_shape[3], 0, 0);
  kernelWeights->values = nchw_data;

  // transpose bias
  nvinfer1::Weights *biasWeights = new (std::nothrow)nvinfer1::Weights();
  if (biasWeights == nullptr) {
    MS_LOG(ERROR) <<  op_tag << "Weights create failed";
    return RET_ERROR;
  }
  if (in_tensors.size() >= 3 ) {
    tensor::MSTensor *bias_tensor = in_tensors[2];
    biasWeights->type = lite::DataTypeConverter(bias_tensor->data_type());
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
    MS_LOG(ERROR) << op_tag << "ConvolutionLayer failed";
    return RET_ERROR;
  }

  // add params
  SetAttributes(ms_op, conv_layer_);
  this->SetLayer(conv_layer_);

  // TODO activation
  nvinfer1::ILayer *activation_layer_ = nullptr;
  if (ms_op->activation_type() != schema::ActivationType::ActivationType_NO_ACTIVATION) {
    nvinfer1::ActivationType action = ActivationTypeConverter(ms_op->activation_type());
    nvinfer1::IActivationLayer *activation_layer_ = network->addActivation(*conv_layer_->getOutput(0), action);
    if (activation_layer_ == nullptr) {
      MS_LOG(ERROR) << op_tag << "addActivation for conv failed";
      return RET_ERROR;
    }
    this->SetLayer(activation_layer_);
  } else {
    activation_layer_ = conv_layer_;
  }

  // transpose: NCHW->NHWC
  // TODO many output
  nvinfer1::IShuffleLayer *transpose_layer_out = NCHW2NHWC(network, *activation_layer_->getOutput(0));
  if (transpose_layer_out == nullptr) {
    MS_LOG(ERROR) << op_tag << "op action convert failed";
    return RET_ERROR;
  }
  this->SetLayer(transpose_layer_out);

  this->AddInnerOutTensors(transpose_layer_out->getOutput(0));
  return RET_OK;
}

void ConvolutionTensorRTOp::SetAttributes(const schema::Conv2DFusion *ms_op, nvinfer1::IConvolutionLayer *conv_layer_) {
  auto stride = ms_op->stride();
  if (stride != nullptr) {
    auto stride_val = std::vector<int64_t>(stride->begin(), stride->end());
    nvinfer1::Dims *dims = DimsConverter(stride_val);
    if (dims != nullptr) {
      conv_layer_->setStrideNd(*dims);
    }
  }

  auto padding = ms_op->pad_list();
  if (padding != nullptr) {
    auto padding_val = std::vector<int64_t>(padding->begin(), padding->end());
    nvinfer1::Dims *dims = DimsConverter(padding_val);
    if (dims != nullptr) {
      conv_layer_->setPaddingNd(*dims);
    }
  }

  int nbGroups = ms_op->group();
  if (nbGroups > 0) {
    conv_layer_->setNbGroups(nbGroups);
  }

  auto dilation = ms_op->dilation();
  if (dilation != nullptr) {
    auto dilation_val = std::vector<int64_t>(dilation->begin(), dilation->end());
    nvinfer1::Dims *dims = DimsConverter(dilation_val);
    if (dims != nullptr) {
      conv_layer_->setDilationNd(*dims);
    }
  }
  schema::PadMode pad_mode = ms_op->pad_mode();
  // TODO other mode
  if (pad_mode == schema::PadMode::PadMode_SAME) {
    // TODO ??    kSAME_UPPER = 2,          //!< Use SAME padding with prePadding <= postPadding.
    conv_layer_->setPaddingMode(nvinfer1::PaddingMode::kSAME_UPPER);
  }
}
}  // namespace mindspore::lite
