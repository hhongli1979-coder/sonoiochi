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

#include "tools/converter/parser/tflite/tflite_transpose_parser.h"
#include <vector>
#include <memory>
#include "c_ops/transpose.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *TfliteTransposeParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                    const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Transpose();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Transpose failed";
    return nullptr;
  }

<<<<<<< HEAD
  std::unique_ptr<schema::TransposeT> attr = std::make_unique<schema::TransposeT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  if (GetTfliteData(tflite_op->inputs[1], tflite_subgraph->tensors, tflite_model->buffers, attr->perm)) {
    MS_LOG(ERROR) << "get transpose -> perm failed";
    return nullptr;
  }

  primitive->value.type = schema::PrimitiveType_Transpose;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
=======
  return prim;
>>>>>>> 25a9002ca... IR unify| commits merge to one
}

TfliteNodeRegister g_tfliteTransposeParser(tflite::BuiltinOperator_TRANSPOSE, new TfliteTransposeParser());
}  // namespace lite
}  // namespace mindspore
