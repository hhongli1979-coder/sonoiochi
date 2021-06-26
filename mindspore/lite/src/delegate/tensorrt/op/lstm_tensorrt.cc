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

#include "src/delegate/tensorrt/op/lstm_tensorrt.h"

namespace mindspore::lite {

void ColMajor2RowMajor(const float *src, float *dst, int row, int col) {
  for (int r = 0; r < row; r++) {
    for (int c = 0; c < col; c++) {
      dst[r * col + c] = src[c * row + r];
    }
  }
}

int LstmTensorRTOp::AddInnerOp(nvinfer1::INetworkDefinition *network) {
  if (this->type() != schema::PrimitiveType_LSTM) {
    MS_LOG(ERROR) << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << "network is invalid";
    return RET_ERROR;
  }
  const schema::LSTM *lstm_prim = this->GetPrimitive()->value_as_LSTM();
  if (lstm_prim == nullptr) {
    MS_LOG(ERROR) << "get lstm primitive failed";
    return RET_ERROR;
  }

  int seq_len = in_tensors_[0]->shape()[0];
  // TODO check bidirectional and layercount
  nvinfer1::IRNNv2Layer *lstm_layer =
    network->addRNNv2(*tensorrt_in_tensors_[0], 1, lstm_prim->hidden_size(), seq_len, nvinfer1::RNNOperation::kLSTM);
  if (lstm_layer == nullptr) {
    MS_LOG(ERROR) << "LstmLayer failed";
    return RET_ERROR;
  }
  auto bidirectional = lstm_prim->bidirectional();
  bidirectional == true ? lstm_layer->setDirection(nvinfer1::RNNDirection::kBIDIRECTION)
                        : lstm_layer->setDirection(nvinfer1::RNNDirection::kUNIDIRECTION);
  if (tensorrt_in_tensors_.size() >= 5) {
    lstm_layer->setHiddenState(*tensorrt_in_tensors_[4]);
  }
  if (tensorrt_in_tensors_.size() >= 6) {
    lstm_layer->setCellState(*tensorrt_in_tensors_[5]);
  }

  // lite lstm weight order: input, output, forget, cell
  std::vector<nvinfer1::RNNGateType> gate_order({
    nvinfer1::RNNGateType::kINPUT,
    nvinfer1::RNNGateType::kOUTPUT,
    nvinfer1::RNNGateType::kFORGET,
    nvinfer1::RNNGateType::kCELL,
  });

  // input weight, origin shape: (1 or 2, 4 * hidden_size, input_size)
  auto input_weight_tensor = in_tensors_[1];
  auto input_weight_date = reinterpret_cast<float *>(input_weight_tensor->data());
  auto input_size = input_weight_tensor->shape()[2];
  auto hidden_size = input_weight_tensor->shape()[1] / 4;
  auto weight_num = bidirectional ? 8 : 4;
  std::vector<nvinfer1::Weights *> input_weights;
  for (int i = 0; i < weight_num; i++) {
    auto weight = new (std::nothrow) nvinfer1::Weights();
    if (weight == nullptr) {
      MS_LOG(ERROR) << "create weight failed for lstm";
      return RET_ERROR;
    }
    weight->count = hidden_size * input_size;
    weight->type = nvinfer1::DataType::kFLOAT;
    auto weight_data = reinterpret_cast<float *>(malloc(hidden_size * input_size * sizeof(float)));
    if (weight_data == nullptr) {
      MS_LOG(ERROR) << "Malloc buffer failed.";
      return RET_ERROR;
    }
    ColMajor2RowMajor(weight_data, input_weight_date + hidden_size * input_size * i, input_size, hidden_size);
    weight->values = weight_data;
    input_weights.push_back(weight);
  }

  // state weight, origin shape: (1 or 2, 4 * hidden_size, hidden_size)
  auto state_weight_tensor = in_tensors_[2];
  auto state_weight_date = reinterpret_cast<float *>(state_weight_tensor->data());
  std::vector<nvinfer1::Weights *> state_weights;
  for (int i = 0; i < weight_num; i++) {
    auto weight = new (std::nothrow) nvinfer1::Weights();
    if (weight == nullptr) {
      MS_LOG(ERROR) << "create weight failed for lstm";
      return RET_ERROR;
    }
    weight->count = hidden_size * hidden_size;
    weight->type = nvinfer1::DataType::kFLOAT;
    auto weight_data = reinterpret_cast<float *>(malloc(hidden_size * hidden_size * sizeof(float)));
    if (weight_data == nullptr) {
      MS_LOG(ERROR) << "Malloc buffer failed.";
      return RET_ERROR;
    }
    ColMajor2RowMajor(weight_data, state_weight_date + hidden_size * hidden_size * i, hidden_size, hidden_size);
    weight->values = weight_data;
    state_weights.push_back(weight);
  }

  // bias, origin shape: (1 or 2, 8 * hidden_size)
  auto bias_tensor = in_tensors_[3];
  auto bias_data = reinterpret_cast<float *>(bias_tensor->data());
  auto bias_num = bidirectional ? 16 : 8;
  std::vector<nvinfer1::Weights *> bias_weights;
  for (int i = 0; i < bias_num; i++) {
    auto weight = new (std::nothrow) nvinfer1::Weights();
    if (weight == nullptr) {
      MS_LOG(ERROR) << "create weight failed for lstm";
      return RET_ERROR;
    }
    weight->count = hidden_size;
    weight->type = nvinfer1::DataType::kFLOAT;
    weight->values = bias_data + hidden_size;
    bias_weights.push_back(weight);
  }

  for (int i = 0; i < 4; i++) {
    lstm_layer->setWeightsForGate(0, gate_order[i], true, *(input_weights[i]));
    lstm_layer->setWeightsForGate(0, gate_order[i], false, *(state_weights[i]));
    lstm_layer->setBiasForGate(0, gate_order[i], true, *(bias_weights[i]));
    lstm_layer->setBiasForGate(0, gate_order[i], false, *(bias_weights[i + 4]));
  }
  // TODO, not sure bidirectional means layercount 2, not find set backward weight function
  if (bidirectional) {
    for (int i = 0; i < 4; i++) {
      lstm_layer->setWeightsForGate(1, gate_order[i], true, *(input_weights[i + 4]));
      lstm_layer->setWeightsForGate(1, gate_order[i], false, *(state_weights[i + 4]));
      lstm_layer->setBiasForGate(1, gate_order[i], true, *(bias_weights[i + 8]));
      lstm_layer->setBiasForGate(1, gate_order[i], false, *(bias_weights[i + 12]));
    }
  }

  this->SetLayer(lstm_layer);

  this->AddInnerOutTensors(lstm_layer->getOutput(0));
  if (out_tensors_.size() == 3) {
    this->AddInnerOutTensors(lstm_layer->getOutput(1));
    this->AddInnerOutTensors(lstm_layer->getOutput(2));
  }
  return RET_OK;
}
}  // namespace mindspore::lite
