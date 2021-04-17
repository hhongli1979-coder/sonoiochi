/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_CHECKER_OP_CHECKER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_CHECKER_OP_CHECKER_H_

#include <string>
#include <utility>
#include <vector>
#include "schema/inner/model_generated.h"
#include "ir/anf.h"
#include "src/common/log_adapter.h"
#include "include/errorcode.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore {
namespace lite {
class OpChecker {
 public:
  explicit OpChecker(std::string node_name) : name(std::move(node_name)) {}
  virtual ~OpChecker() = default;
  virtual bool Check(CNodePtr op) = 0;

  STATUS GetAnfNodeShape(const AnfNodePtr &node, std::vector<int64_t> &shape);
  // for sample model
  //  std::map<std::string, std::vector<int64_t>> node_output_shape = {{"conv1", {1, 96, 111, 111}},  // NCHW
  //                                                                   {"relu1", {1, 96, 111, 111}},
  //                                                                   {"pool1", {1, 96, 55, 55}},
  //                                                                   {"conv2", {1, 1, 55, 55}}};

  // for lenet model
  std::map<std::string, std::vector<int64_t>> node_output_shape = {
    {"conv1", {1, 20, 24, 24}}, {"pool1", {1, 20, 12, 12}}, {"conv2", {1, 50, 8, 8}}, {"pool2", {1, 50, 4, 4}},
    {"ip1", {1, 500}},          {"relu1", {1, 500}},        {"ip2", {1, 10}},         {"prob", {1, 10}}};

 protected:
  const std::string name;
};

class OpCheckerRegistry {
 public:
  OpCheckerRegistry() = default;
  ~OpCheckerRegistry();

  static OpCheckerRegistry *GetInstance();

  OpChecker *GetOpChecker(const std::string &type);

  std::unordered_map<std::string, OpChecker *> checkers;
};

class OpCheckerRegistrar {
 public:
  OpCheckerRegistrar(const std::string &type, OpChecker *parser) {
    OpCheckerRegistry::GetInstance()->checkers[type] = parser;
  }
  ~OpCheckerRegistrar() = default;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_CHECKER_OP_CHECKER_H_
