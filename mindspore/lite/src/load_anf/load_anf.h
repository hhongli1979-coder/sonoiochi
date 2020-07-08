/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#ifndef MINDSPORE_CCSRC_IR_MINNIE_BUILD_GRAPH_H_
#define MINDSPORE_CCSRC_IR_MINNIE_BUILD_GRAPH_H_

#include "ir/func_graph.h"
#include "ir/anf.h"
#include "include/model.h"
#include "ir/base.h"
#include "mindspore/lite/schema/anf_ir_generated.h"

namespace mindspore::lite {
class AnfImporter {
 public:
  explicit AnfImporter(Model *model) : model(model) {};

  virtual ~AnfImporter() = default;

  int Import();

 private:
  void ConverterIndex(const flatbuffers::Vector<unsigned int> *src_index, std::vector<unsigned int> *dst_index);
  void ConverterTensor(const schema::Tensor *tensor, ParameterPtr param);
  AnfNodePtr GetNode(int tensor_id);
  void AddNode(int tensor_id, AnfNodePtr node);

 private:
  std::unordered_map<int, AnfNodePtr> nodes_;
  Model *model;
};
}  // namespace mindspore::lite

#endif  // MINDSPORE_CCSRC_IR_MINNIE_BUILD_GRAPH_H_
