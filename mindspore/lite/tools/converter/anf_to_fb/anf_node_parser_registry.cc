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

#include "anf_node_parser_registry.h"
#include "anf_biasadd_parser.h"
#include "anf_biasgrad_parser.h"
#include "anf_conv_parser.h"
#include "anf_matmul_parser.h"
#include "anf_pool_parser.h"
#include "anf_activation_parser.h"
#include "anf_flatten_parser.h"
#include "anf_reshape_parser.h"
#include "anf_softmax_cross_entropy_parser.h"
namespace mindspore {
namespace lite {
AnfNodeParserRegistry *AnfNodeParserRegistry::GetInstance() {
  static AnfNodeParserRegistry instance;
  instance.SetNodeParser("BiasAdd", new AnfBiasAddParser());
  instance.SetNodeParser("Conv2D", new AnfConvParser());
  instance.SetNodeParser("MatMul", new AnfMatmulParser());
  instance.SetNodeParser("MaxPool", new AnfPoolParser());
  instance.SetNodeParser("ReLU", new AnfActivationParser());
  instance.SetNodeParser("Flatten", new AnfFlattenParser());
  instance.SetNodeParser("Reshape", new AnfReshapeParser());
  instance.SetNodeParser("BiasGrad", new AnfBiasGradParser());
  instance.SetNodeParser("SoftmaxCrossEntropyParserWithLogits", new AnfSoftmaxCrossEntropyParser());

  return &instance;
}
AnfNodeParser *AnfNodeParserRegistry::GetNodeParser(const std::string &name) {
  if (parsers.find(name) == parsers.end()) {
    return nullptr;
  }
  return parsers[name];
}
void AnfNodeParserRegistry::SetNodeParser(const std::string &name, AnfNodeParser *parser) { parsers[name] = parser; }

}  // namespace lite
}  // namespace mindspore
