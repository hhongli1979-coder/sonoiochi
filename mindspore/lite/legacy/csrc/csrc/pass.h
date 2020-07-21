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

#ifndef MS_PASS_H
#define MS_PASS_H
#include "cinclude/errorcode.h"
#include "csrc/graph.h"
#include "schema_c/inner/ms_generated.h"

namespace mindspore {
namespace predict_c {
class GraphPass {
 public:
  GraphPass() = default;

  virtual ~GraphPass() = default;

  virtual int Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx) = 0;
};

class PassManager {
 public:
  PassManager() = default;

  virtual ~PassManager();

  void AddPass(GraphPass *graphPass);

  int Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx);

 private:
  Vector<GraphPass *> graphPasses;
};
}  // namespace predict_c
}  // namespace mindspore

#endif
