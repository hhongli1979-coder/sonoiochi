/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "transform/graph_ir/custom_operator.h"

namespace ge {

CustomOperator::CustomOperator(const string &name, const string &type) { Operator(name, type); }

void CustomOperator::CustomInputRegister(const string &name) { Operator::InputRegister(name); }

void CustomOperator::CustomOptionalInputRegister(const string &name) { Operator::OptionalInputRegister(name); }

void CustomOperator::CustomOutputRegister(const string &name) { Operator::OutputRegister(name); }

void CustomOperator::CustomRequiredAttrRegister(const string &name) { Operator::RequiredAttrRegister(name); }

void CustomOperator::CustomInferFuncRegister(const std::function<graphStatus(Operator &)> &func) {
  Operator::InferFuncRegister(func);
}
}  // namespace ge
