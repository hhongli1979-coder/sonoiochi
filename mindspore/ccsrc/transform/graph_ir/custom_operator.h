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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_CUSTOM_OPERATOR_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_CUSTOM_OPERATOR_H_

#include <string>
#include "ge/ge_api.h"
#include "include/backend/visible.h"

namespace ge {
class BACKEND_EXPORT CustomOperator : public Operator {
 public:
  CustomOperator(const string &name, const string &type);
  ~CustomOperator() override{};

  void CustomInputRegister(const string &name);
  void CustomOptionalInputRegister(const string &name);
  void CustomOutputRegister(const string &name);
  void CustomRequiredAttrRegister(const string &name);
  void CustomInferFuncRegister(const std::function<graphStatus(Operator &)> &func);
};
}  // namespace ge
#endif
