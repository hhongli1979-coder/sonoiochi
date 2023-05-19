/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/pytorch/pytorch_lstm_parser.h"
#include <memory>
#include "ops/lstm.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr PytorchLstmParser::Parse(const torch::jit::Node *torch_node, std::vector<size_t> *input_indices) {
  MS_ASSERT(torch_node != nullptr && input_indices != nullptr);
  auto prim = std::make_unique<ops::LSTM>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  // TODO: get corresponding inputs for attributes
//  auto bidirectional = PytorchNodeParser::GetValueFromConstNode<bool>(torch_node->input(SECOND_INPUT));
  prim->set_bidirectional(false);
//  auto dropout = PytorchNodeParser::GetValueFromConstNode<float>(torch_node->input(THIRD_INPUT));
  prim->set_dropout(0);
//  auto has_bias = PytorchNodeParser::GetValueFromConstNode<bool>(torch_node->input(FOURTH_INPUT));
  prim->set_has_bias(true);
//  auto num_layers = PytorchNodeParser::GetValueFromConstNode<int64_t>(torch_node->input(FIFTH_INPUT));
  prim->set_num_layers(1);

  // ignore train and batch first attributes
//  auto train = PytorchNodeParser::GetValueFromConstNode<bool>(torch_node->input(SIXTH_INPUT));
//  auto batch_first = PytorchNodeParser::GetValueFromConstNode<bool>(torch_node->input(FIRST_INPUT));

  prim->set_hidden_size(1024);
  // TODO: set project size
//  prim->set_project_size(256);

  // necessary ?
  input_indices->push_back(FIRST_INPUT);
  input_indices->push_back(SECOND_INPUT);
  input_indices->push_back(THIRD_INPUT);

  return prim->GetPrim();
}

PytorchNodeRegistrar g_pytorchLstmParser("lstm", new PytorchLstmParser());
}  // namespace lite
}  // namespace mindspore
