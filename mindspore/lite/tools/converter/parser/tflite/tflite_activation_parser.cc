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

#include "tools/converter/parser/tflite/tflite_activation_parser.h"
#include <memory>
#include <vector>
#include "tools/converter/parser/tflite/tflite_util.h"
#include "c_ops/relu.h"
#include "c_ops/relu6.h"
#include "c_ops/leaky_relu.h"
#include "c_ops/fusion/prelu_fusion.h"
#include "c_ops/tanh.h"

namespace mindspore {
namespace lite {
lite::PrimitiveC *TfliteActivationParser::ParseLitePrimitive(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                             const std::unique_ptr<tflite::ModelT> &tflite_model) {
  std::unique_ptr<schema::ActivationT> attr = std::make_unique<schema::ActivationT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  auto tflite_op_type = (tflite_model->operator_codes.at(tflite_op->opcode_index))->builtin_code;
  if (tflite_op_type == tflite::BuiltinOperator_HARD_SWISH || tflite_op_type == tflite::BuiltinOperator_LOGISTIC) {
    auto primitive = std::make_unique<schema::PrimitiveT>();
    primitive->value.type = schema::PrimitiveType_Activation;
    primitive->value.value = attr.release();
    return PrimitiveC::Create(primitive.release());
  } else {
    MS_LOG(ERROR) << "wrong activation type";
    return nullptr;
  }
}
mindspore::PrimitiveC *TfliteReluParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                               const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::ReLU();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new ReLU failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteRelu6Parser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Relu6();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Relu6 failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteLeakyReluParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                    const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::LeakyRelu();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new LeakyRelu failed";
    return nullptr;
  }

  MS_ASSERT(tflite_op != nullptr);
  const auto &tflite_attr = tflite_op->builtin_options.AsLeakyReluOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get LeakyRelu attr failed";
    return nullptr;
  }
  prim->set_negative_slope(tflite_attr->alpha);

  return prim;
}

mindspore::PrimitiveC *TflitePReLUParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::PReLUFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new PReLUFusion failed";
    return nullptr;
  }

  prim->set_channel_shared(true);
  // prim->set_slope()?

  return prim;
}

mindspore::PrimitiveC *TfliteTanhParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                               const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Tanh();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Tanh failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteHardSwishParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                    const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_LOG(ERROR) << "msPrimitiveC Reduce has not implemented";
  return nullptr;
}

mindspore::PrimitiveC *TfliteLogisticParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                   const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_LOG(ERROR) << "msPrimitiveC Reduce has not implemented";
  return nullptr;
}

TfliteNodeRegister g_TfliteReluParser(tflite::BuiltinOperator_RELU, new TfliteReluParser());
TfliteNodeRegister g_TfliteRelu6Parser(tflite::BuiltinOperator_RELU6, new TfliteRelu6Parser());
TfliteNodeRegister g_TfliteLeakyReluParser(tflite::BuiltinOperator_LEAKY_RELU, new TfliteLeakyReluParser());
TfliteNodeRegister g_TfliteTanhParser(tflite::BuiltinOperator_TANH, new TfliteTanhParser());

TfliteNodeRegister g_TfliteSwishParser(tflite::BuiltinOperator_HARD_SWISH, new TfliteActivationParser());
TfliteNodeRegister g_tfliteLogisticParser(tflite::BuiltinOperator_LOGISTIC, new TfliteActivationParser());
// TfliteNodeRegister g_TfliteSwishParser(tflite::BuiltinOperator_HARD_SWISH, new TfliteHardSwishParser());
// TfliteNodeRegister g_tfliteLogisticParser(tflite::BuiltinOperator_LOGISTIC, new TfliteLogisticParser());
}  // namespace lite
}  // namespace mindspore
