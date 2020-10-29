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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_ONNX_ARITHMETIC_OPREATION_PARSER_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_ONNX_ARITHMETIC_OPREATION_PARSER_H

#include <string>
#include "tools/converter/parser/onnx/onnx_node_parser.h"
#include "tools/converter/parser/onnx/onnx_node_parser_registry.h"

namespace mindspore {
namespace lite {
class OnnxAddParser : public OnnxNodeParser {
 public:
  OnnxAddParser() : OnnxNodeParser(op_name) {}
  ~OnnxAddParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Add";
};

class OnnxSubParser : public OnnxNodeParser {
 public:
  OnnxSubParser() : OnnxNodeParser(op_name) {}
  ~OnnxSubParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Sub";
};

class OnnxMulParser : public OnnxNodeParser {
 public:
  OnnxMulParser() : OnnxNodeParser(op_name) {}
  ~OnnxMulParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Mul";
};

class OnnxDivParser : public OnnxNodeParser {
 public:
  OnnxDivParser() : OnnxNodeParser(op_name) {}
  ~OnnxDivParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Div";
};

class OnnxMeanParser : public OnnxNodeParser {
 public:
  OnnxMeanParser() : OnnxNodeParser(op_name) {}
  ~OnnxMeanParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Mean";
};

class OnnxPowParser : public OnnxNodeParser {
 public:
  OnnxPowParser() : OnnxNodeParser(op_name) {}
  ~OnnxPowParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Power";
};

class OnnxEqualParser : public OnnxNodeParser {
 public:
  OnnxEqualParser() : OnnxNodeParser(op_name) {}
  ~OnnxEqualParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Equal";
};

class OnnxLessParser : public OnnxNodeParser {
 public:
  OnnxLessParser() : OnnxNodeParser(op_name) {}
  ~OnnxLessParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Less";
};

class OnnxGreaterParser : public OnnxNodeParser {
 public:
  OnnxGreaterParser() : OnnxNodeParser(op_name) {}
  ~OnnxGreaterParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Greater";
};

class OnnxMinParser : public OnnxNodeParser {
 public:
  OnnxMinParser() : OnnxNodeParser(op_name) {}
  ~OnnxMinParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Min";
};

class OnnxEltwiseParser : public OnnxNodeParser {
 public:
  OnnxEltwiseParser() : OnnxNodeParser(op_name) {}
  ~OnnxEltwiseParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Eltwise";
};

class OnnxFloorParser : public OnnxNodeParser {
 public:
  OnnxFloorParser() : OnnxNodeParser(op_name) {}
  ~OnnxFloorParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Floor";
};

class OnnxAbsParser : public OnnxNodeParser {
 public:
  OnnxAbsParser() : OnnxNodeParser(op_name) {}
  ~OnnxAbsParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Abs";
};

class OnnxNegParser : public OnnxNodeParser {
 public:
  OnnxNegParser() : OnnxNodeParser(op_name) {}
  ~OnnxNegParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Neg";
};

class OnnxExpParser : public OnnxNodeParser {
 public:
  OnnxExpParser() : OnnxNodeParser(op_name) {}
  ~OnnxExpParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Exp";
};

class OnnxCosParser : public OnnxNodeParser {
 public:
  OnnxCosParser() : OnnxNodeParser(op_name) {}
  ~OnnxCosParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Cos";
};

class OnnxSinParser : public OnnxNodeParser {
 public:
  OnnxSinParser() : OnnxNodeParser(op_name) {}
  ~OnnxSinParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Sin";
};

class OnnxSqrtParser : public OnnxNodeParser {
 public:
  OnnxSqrtParser() : OnnxNodeParser(op_name) {}
  ~OnnxSqrtParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Sqrt";
};

class OnnxCeilParser : public OnnxNodeParser {
 public:
  OnnxCeilParser() : OnnxNodeParser(op_name) {}
  ~OnnxCeilParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Ceil";
};

class OnnxLogParser : public OnnxNodeParser {
 public:
  OnnxLogParser() : OnnxNodeParser(op_name) {}
  ~OnnxLogParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Log";
};

class OnnxTanParser : public OnnxNodeParser {
 public:
  OnnxTanParser() : OnnxNodeParser(op_name) {}
  ~OnnxTanParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Tan";
};

class OnnxAtanParser : public OnnxNodeParser {
 public:
  OnnxAtanParser() : OnnxNodeParser(op_name) {}
  ~OnnxAtanParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Atan";
};

class OnnxAsinParser : public OnnxNodeParser {
 public:
  OnnxAsinParser() : OnnxNodeParser(op_name) {}
  ~OnnxAsinParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Asin";
};

class OnnxTanhParser : public OnnxNodeParser {
 public:
  OnnxTanhParser() : OnnxNodeParser(op_name) {}
  ~OnnxTanhParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Tanh";
};

class OnnxSignParser : public OnnxNodeParser {
 public:
  OnnxSignParser() : OnnxNodeParser(op_name) {}
  ~OnnxSignParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Sign";
};

class OnnxAndParser : public OnnxNodeParser {
 public:
  OnnxAndParser() : OnnxNodeParser(op_name) {}
  ~OnnxAndParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "And";
};

class OnnxOrParser : public OnnxNodeParser {
 public:
  OnnxOrParser() : OnnxNodeParser(op_name) {}
  ~OnnxOrParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Or";
};

class OnnxNotParser : public OnnxNodeParser {
 public:
  OnnxNotParser() : OnnxNodeParser(op_name) {}
  ~OnnxNotParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Not";
};

class OnnxRoundParser : public OnnxNodeParser {
 public:
  OnnxRoundParser() : OnnxNodeParser(op_name) {}
  ~OnnxRoundParser() override = default;
  STATUS Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node, schema::CNodeT *op) override;

 private:
  const std::string op_name = "Round";
};
}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_ONNX_ARITHMETIC_OPREATION_PARSER_H
