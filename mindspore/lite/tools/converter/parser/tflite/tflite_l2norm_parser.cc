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
 * distributed under the License is distributed on an AS
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tools/converter/parser/tflite/tflite_l2norm_parser.h"
#include <vector>
#include <memory>
#include "c_ops/fusion/l2_normalize_fusion.h"

namespace mindspore {
namespace lite {
PrimitiveC *TfliteL2NormParser::ParseLitePrimitive(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                   const std::unique_ptr<tflite::ModelT> &tflite_model) {
  std::unique_ptr<schema::L2NormT> attr = std::make_unique<schema::L2NormT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }
  const auto &tflite_attr = tflite_op->builtin_options.AsL2NormOptions();
  attr->axis = {-1};
  attr->epsilon = 1e-6f;
  attr->activationType = GetActivationFunctionType(tflite_attr->fused_activation_function);

  auto primitive = std::make_unique<schema::PrimitiveT>();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is null";
    return nullptr;
  }
  primitive->value.type = schema::PrimitiveType_L2Norm;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

mindspore::PrimitiveC *TfliteL2NormParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                 const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto primitive_c = new (std::nothrow) mindspore::L2NormalizeFusion();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new L2NormalizeFusion failed";
    return nullptr;
  }

  const auto &tflite_attr = tflite_op->builtin_options.AsL2NormOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get L2Norm attr failed";
    return nullptr;
  }
  primitive_c->set_activation_type(GetActivationFunctionTypeMS(tflite_attr->fused_activation_function));

  primitive_c->set_axis(-1);
  primitive_c->set_epsilon(1e-6);

  return primitive_c;
}

TfliteNodeRegister g_tfliteL2NormParser(tflite::BuiltinOperator_L2_NORMALIZATION, new TfliteL2NormParser());
}  // namespace lite
}  // namespace mindspore
