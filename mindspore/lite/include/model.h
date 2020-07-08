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

#ifndef MINDSPORE_LITE_INCLUDE_MODEL_H
#define MINDSPORE_LITE_INCLUDE_MODEL_H

#include "mindspore/lite/schema/anf_ir_generated.h"
#include "ir/func_graph.h"
#include "src/ops/ops.h"

namespace mindspore::lite {
#ifdef SUPPORT_TRAIN
//class FuncGraph;
class Model : public FuncGraph {
#else
class Model {
#endif
 public:
  static Model *Import(const char *model_buf, size_t size);
  Model() = default;
  explicit Model(const schema::MetaGraph *graph) : meta_graph(graph) {}
  virtual ~Model() = default;
  const lite::Primitive *GetOp(const std::string &name) const;
  const schema::MetaGraph *GetMetaGraph() const;

 protected:
  int BuildOps();

 protected:
  const schema::MetaGraph *meta_graph = nullptr;
  std::map<std::string, lite::Primitive *> ops;
};
}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_INCLUDE_MODEL_H
