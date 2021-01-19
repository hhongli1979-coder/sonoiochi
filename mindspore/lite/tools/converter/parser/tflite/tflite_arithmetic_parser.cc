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

#include "tools/converter/parser/tflite/tflite_arithmetic_parser.h"
#include <vector>
#include <memory>
#include "c_ops/abs.h"
#include "c_ops/cos.h"
#include "c_ops/fusion/add_fusion.h"
#include "c_ops/fusion/mul_fusion.h"
#include "c_ops/fusion/div_fusion.h"
#include "c_ops/fusion/sub_fusion.h"
#include "c_ops/fusion/exp_fusion.h"
#include "c_ops/fusion/pow_fusion.h"
#include "c_ops/squared_difference.h"
#include "c_ops/square.h"
#include "c_ops/sqrt.h"
#include "c_ops/rsqrt.h"
#include "c_ops/sin.h"
#include "c_ops/log.h"
#include "c_ops/round.h"
#include "c_ops/neg.h"
#include "c_ops/maximum.h"
#include "c_ops/minimum.h"
#include "c_ops/floor.h"
#include "c_ops/floor_div.h"
#include "c_ops/floor_mod.h"
#include "c_ops/ceil.h"
#include "c_ops/equal.h"
#include "c_ops/greater.h"
#include "c_ops/greater_equal.h"
#include "c_ops/less.h"
#include "c_ops/less_equal.h"
#include "c_ops/not_equal.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *TfliteAddParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::AddFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new AddFusion failed";
    return nullptr;
  }

  MS_ASSERT(tflite_op != nullptr);
  const auto &tflite_attr = tflite_op->builtin_options.AsAddOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get AddFusion attr failed";
    return nullptr;
  }
  prim->set_activation_type(GetActivationFunctionType(tflite_attr->fused_activation_function));

  return prim;
}

mindspore::PrimitiveC *TfliteMulParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::MulFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new MulFusion failed";
    return nullptr;
  }

  MS_ASSERT(tflite_op != nullptr);
  const auto &tflite_attr = tflite_op->builtin_options.AsMulOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get MulFusion attr failed";
    return nullptr;
  }
  prim->set_activation_type(GetActivationFunctionType(tflite_attr->fused_activation_function));

  return prim;
}

mindspore::PrimitiveC *TfliteDivParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::DivFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new DivFusion failed";
    return nullptr;
  }

  MS_ASSERT(tflite_op != nullptr);
  const auto &tflite_attr = tflite_op->builtin_options.AsDivOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get DivFusion attr failed";
    return nullptr;
  }
  prim->set_activation_type(GetActivationFunctionType(tflite_attr->fused_activation_function));

  return prim;
}

mindspore::PrimitiveC *TfliteSubParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::SubFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new SubFusion failed";
    return nullptr;
  }

  MS_ASSERT(tflite_op != nullptr);
  const auto &tflite_attr = tflite_op->builtin_options.AsSubOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get SubFusion attr failed";
    return nullptr;
  }
  prim->set_activation_type(GetActivationFunctionType(tflite_attr->fused_activation_function));

  return prim;
}

mindspore::PrimitiveC *TfliteFloorDivParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                   const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::FloorDiv();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new FloorDiv failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteFloorModParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                   const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::FloorMod();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new FloorMod failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TflitePowParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::PowFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Pow failed";
    return nullptr;
  }

  prim->set_power(1.0);
  prim->set_scale(1.0);
  prim->set_shift(0.0);

  return prim;
}

mindspore::PrimitiveC *TfliteSquaredDifferenceParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                            const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::SquaredDifference();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new SquaredDifference failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteMaximumParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                  const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Maximum();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Maximum failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteMinimumParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                  const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Minimum();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Minimum failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteAbsParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Abs();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Abs failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteCosParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Cos();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Cos failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteFloorParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Floor();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Floor failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteExpParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::ExpFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new ExpFusion failed";
    return nullptr;
  }

  prim->set_base(-1.0);
  prim->set_scale(1.0);
  prim->set_shift(0.0);

  return prim;
}

mindspore::PrimitiveC *TfliteCeilParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                               const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Ceil();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Ceil failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteLogParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Log();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Log failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteRoundParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Round();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Round failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteSqrtParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                               const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Sqrt();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Sqrt failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteRsqrtParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Rsqrt();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Rsqrt failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteSquareParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                 const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Square();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Square failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteSinParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Sin();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Sin failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteNegParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                              const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Neg();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Neg failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteEqualParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Equal();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Equal failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteNotEqualParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                   const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::NotEqual();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new NotEqual failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteGreaterParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                  const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Greater();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Greater failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteGreaterEqualParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                       const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::GreaterEqual();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new GreaterEqual failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteLessParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                               const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::Less();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new Less failed";
    return nullptr;
  }

  return prim;
}

mindspore::PrimitiveC *TfliteLessEqualParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                    const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::LessEqual();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new LessEqual failed";
    return nullptr;
  }

  return prim;
}

TfliteNodeRegister g_tfliteAddParser(tflite::BuiltinOperator_ADD, new TfliteAddParser());
TfliteNodeRegister g_tfliteSubParser(tflite::BuiltinOperator_SUB, new TfliteSubParser());
TfliteNodeRegister g_TfliteMulParser(tflite::BuiltinOperator_MUL, new TfliteMulParser());
TfliteNodeRegister g_TfliteDivParser(tflite::BuiltinOperator_DIV, new TfliteDivParser());
TfliteNodeRegister g_tfliteFloorDivParser(tflite::BuiltinOperator_FLOOR_DIV, new TfliteFloorDivParser());
TfliteNodeRegister g_tfliteFloorModParser(tflite::BuiltinOperator_FLOOR_MOD, new TfliteFloorModParser());
TfliteNodeRegister g_TflitePowParser(tflite::BuiltinOperator_POW, new TflitePowParser());
TfliteNodeRegister g_tfliteSquaredDifferenceParser(tflite::BuiltinOperator_SQUARED_DIFFERENCE,
                                                   new TfliteSquaredDifferenceParser());
TfliteNodeRegister g_TfliteMaximumParser(tflite::BuiltinOperator_MAXIMUM, new TfliteMaximumParser());
TfliteNodeRegister g_TfliteMinimumParser(tflite::BuiltinOperator_MINIMUM, new TfliteMinimumParser());
TfliteNodeRegister g_TfliteAbsParser(tflite::BuiltinOperator_ABS, new TfliteAbsParser());
TfliteNodeRegister g_TfliteExpParser(tflite::BuiltinOperator_EXP, new TfliteExpParser());
TfliteNodeRegister g_TfliteSqrtParser(tflite::BuiltinOperator_SQRT, new TfliteSqrtParser());
TfliteNodeRegister g_tfliteRsqrtParser(tflite::BuiltinOperator_RSQRT, new TfliteRsqrtParser());
TfliteNodeRegister g_TfliteSquareParser(tflite::BuiltinOperator_SQUARE, new TfliteSquareParser());
TfliteNodeRegister g_TfliteSinParser(tflite::BuiltinOperator_SIN, new TfliteSinParser());
TfliteNodeRegister g_TfliteCosParser(tflite::BuiltinOperator_COS, new TfliteCosParser());
TfliteNodeRegister g_TfliteLogParser(tflite::BuiltinOperator_LOG, new TfliteLogParser());
TfliteNodeRegister g_tfliteRoundParser(tflite::BuiltinOperator_ROUND, new TfliteRoundParser());
TfliteNodeRegister g_TfliteCeilParser(tflite::BuiltinOperator_CEIL, new TfliteCeilParser());
TfliteNodeRegister g_tfliteFloorParser(tflite::BuiltinOperator_FLOOR, new TfliteFloorParser());
TfliteNodeRegister g_tfliteNegParser(tflite::BuiltinOperator_NEG, new TfliteNegParser());
TfliteNodeRegister g_tfliteEqualParser(tflite::BuiltinOperator_EQUAL, new TfliteEqualParser());
TfliteNodeRegister g_tfliteNotEqualParser(tflite::BuiltinOperator_NOT_EQUAL, new TfliteNotEqualParser());
TfliteNodeRegister g_tfliteGreaterEParser(tflite::BuiltinOperator_GREATER, new TfliteGreaterParser());
TfliteNodeRegister g_tfliteGreaterEqualParser(tflite::BuiltinOperator_GREATER_EQUAL, new TfliteGreaterEqualParser());
TfliteNodeRegister g_tfliteLessParser(tflite::BuiltinOperator_LESS, new TfliteLessParser());
TfliteNodeRegister g_tfliteLessEqualParser(tflite::BuiltinOperator_LESS_EQUAL, new TfliteLessEqualParser());
}  // namespace lite
}  // namespace mindspore
