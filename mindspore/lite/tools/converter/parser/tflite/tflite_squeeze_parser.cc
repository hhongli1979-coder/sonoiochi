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

#include "tools/converter/parser/tflite/tflite_squeeze_parser.h"
#include <vector>
#include <memory>
#include <algorithm>
#include "c_ops/squeeze.h"

namespace mindspore {
namespace lite {
PrimitiveC *TfliteSqueezeParser::ParseLitePrimitive(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                    const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto primitive = std::make_unique<schema::PrimitiveT>();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is null";
    return nullptr;
  }

  std::unique_ptr<schema::SqueezeT> attr = std::make_unique<schema::SqueezeT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  const auto &tflite_attr = tflite_op->builtin_options.AsSqueezeOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get op squeeze attr failed";
    return nullptr;
  }
  attr->axis = tflite_attr->squeeze_dims;

  primitive->value.type = schema::PrimitiveType_Squeeze;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

mindspore::PrimitiveC *TfliteSqueezeParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                  const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_ASSERT(tflite_op != nullptr);

  auto primitive_c = new (std::nothrow) mindspore::Squeeze();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Squeeze failed";
    return nullptr;
  }

  const auto &tflite_attr = tflite_op->builtin_options.AsSqueezeOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get op squeeze attr failed";
    return nullptr;
  }

  std::vector<int64_t> dims_vector;
  (void)std::transform(tflite_attr->squeeze_dims.begin(), tflite_attr->squeeze_dims.end(),
                       std::back_inserter(dims_vector),
                       [](const int32_t &value) { return static_cast<int64_t>(value); });
  primitive_c->set_axis(dims_vector);

  return primitive_c;
}

TfliteNodeRegister g_tfliteSqueezeParser(tflite::BuiltinOperator_SQUEEZE, new TfliteSqueezeParser());
}  // namespace lite
}  // namespace mindspore
