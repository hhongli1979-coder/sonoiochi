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

#include "tools/converter/parser/tflite/tflite_concat_parser.h"
#include <vector>
#include <memory>
#include "c_ops/concat.h"

namespace mindspore {
namespace lite {
PrimitiveC *TfliteConcatParser::ParseLitePrimitive(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                   const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto primitive = std::make_unique<schema::PrimitiveT>();
  std::unique_ptr<schema::ConcatT> attr = std::make_unique<schema::ConcatT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  const auto &tfliteAttr = tflite_op->builtin_options.AsConcatenationOptions();
  if (tfliteAttr == nullptr) {
    MS_LOG(ERROR) << "get op concat attr failed";
    return nullptr;
  }
  attr->axis = tfliteAttr->axis;
  primitive->value.type = schema::PrimitiveType_Concat;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

mindspore::PrimitiveC *TfliteConcatParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                 const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_ASSERT(tflite_op != nullptr);

  auto primitive_c = new (std::nothrow) mindspore::Concat();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Concat failed";
    return nullptr;
  }

  // parse axis
  const auto &tflite_attr = tflite_op->builtin_options.AsConcatenationOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get op concat attr failed";
    return nullptr;
  }
  primitive_c->set_axis(tflite_attr->axis);

  return primitive_c;
}

TfliteNodeRegister g_tfliteConcatParser(tflite::BuiltinOperator_CONCATENATION, new TfliteConcatParser());
}  // namespace lite
}  // namespace mindspore
