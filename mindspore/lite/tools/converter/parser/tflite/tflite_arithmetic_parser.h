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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_TFLITE_ARITHMETIC_PARSER_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_TFLITE_ARITHMETIC_PARSER_H

#include <memory>
#include <vector>
#include <map>
#include "tools/converter/parser/tflite/tflite_node_parser.h"
#include "tools/converter/parser/tflite/tflite_node_parser_registry.h"

namespace mindspore {
namespace lite {
class TfliteAddParser : public TfliteNodeParser {
 public:
  TfliteAddParser() : TfliteNodeParser("Add") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteSubParser : public TfliteNodeParser {
 public:
  TfliteSubParser() : TfliteNodeParser("Sub") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteMulParser : public TfliteNodeParser {
 public:
  TfliteMulParser() : TfliteNodeParser("Mul") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteDivParser : public TfliteNodeParser {
 public:
  TfliteDivParser() : TfliteNodeParser("Div") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteFloorDivParser : public TfliteNodeParser {
 public:
  TfliteFloorDivParser() : TfliteNodeParser("FloorDiv") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteFloorModParser : public TfliteNodeParser {
 public:
  TfliteFloorModParser() : TfliteNodeParser("FloorMod") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TflitePowerParser : public TfliteNodeParser {
 public:
  TflitePowerParser() : TfliteNodeParser("Power") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteSquaredDifferenceParser : public TfliteNodeParser {
 public:
  TfliteSquaredDifferenceParser() : TfliteNodeParser("SquaredDifference") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteMaximumParser : public TfliteNodeParser {
 public:
  TfliteMaximumParser() : TfliteNodeParser("Maximum") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteMinimumParser : public TfliteNodeParser {
 public:
  TfliteMinimumParser() : TfliteNodeParser("Minimum") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteAbsParser : public TfliteNodeParser {
 public:
  TfliteAbsParser() : TfliteNodeParser("Abs") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteExpParser : public TfliteNodeParser {
 public:
  TfliteExpParser() : TfliteNodeParser("Exp") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteSqrtParser : public TfliteNodeParser {
 public:
  TfliteSqrtParser() : TfliteNodeParser("Sqrt") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteRsqrtParser : public TfliteNodeParser {
 public:
  TfliteRsqrtParser() : TfliteNodeParser("Rsqrt") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteSquareParser : public TfliteNodeParser {
 public:
  TfliteSquareParser() : TfliteNodeParser("Square") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteSinParser : public TfliteNodeParser {
 public:
  TfliteSinParser() : TfliteNodeParser("Sin") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteCosParser : public TfliteNodeParser {
 public:
  TfliteCosParser() : TfliteNodeParser("Cos") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteLogParser : public TfliteNodeParser {
 public:
  TfliteLogParser() : TfliteNodeParser("Log") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteRoundParser : public TfliteNodeParser {
 public:
  TfliteRoundParser() : TfliteNodeParser("Round") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteCeilParser : public TfliteNodeParser {
 public:
  TfliteCeilParser() : TfliteNodeParser("Ceil") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteFloorParser : public TfliteNodeParser {
 public:
  TfliteFloorParser() : TfliteNodeParser("Floor") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteNegParser : public TfliteNodeParser {
 public:
  TfliteNegParser() : TfliteNodeParser("Neg") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteEqualParser : public TfliteNodeParser {
 public:
  TfliteEqualParser() : TfliteNodeParser("Equal") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteNotEqualParser : public TfliteNodeParser {
 public:
  TfliteNotEqualParser() : TfliteNodeParser("NotEqual") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteGreaterParser : public TfliteNodeParser {
 public:
  TfliteGreaterParser() : TfliteNodeParser("Greater") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteGreaterEqualParser : public TfliteNodeParser {
 public:
  TfliteGreaterEqualParser() : TfliteNodeParser("GreaterEqual") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteLessParser : public TfliteNodeParser {
 public:
  TfliteLessParser() : TfliteNodeParser("Less") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

class TfliteLessEqualParser : public TfliteNodeParser {
 public:
  TfliteLessEqualParser() : TfliteNodeParser("LessEqual") {}

  mindspore::PrimitiveC *Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                               const std::unique_ptr<tflite::ModelT> &tflite_model) override;
};

}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_TFLITE_ARITHMETIC_PARSER_H
