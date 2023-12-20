/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_LOCAL_LIVENESS_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_LOCAL_LIVENESS_H

#include <algorithm>
#include <memory>
#include <vector>
#include "pipeline/jit/pi/utils/bitmap.h"
#include "pipeline/jit/pi/pydef.h"

namespace mindspore {
namespace jit {
namespace graph {

class Instr;
class Block;
class CFG;
class Graph;

class Liveness {
 public:
  explicit Liveness(Graph *g) : graph_(g), cfg_(g->GetCFG().get()) {}

  void Init();
  BitMap CollectAlive(int start_bci);

  void BuildRW(InstrNode *instr, BitMap *read, BitMap *write);

 private:
  void Propagate(Block *cur, std::vector<Block *> *list);
  const Graph *const graph_;
  CFG *cfg_;
  std::vector<BitMap> read_;
  std::vector<BitMap> write_;
  std::vector<BitMap> alive_;
  std::vector<BitMap> alive_effect_;
};

}  //  namespace graph
}  //  namespace jit
}  //  namespace mindspore

#endif  //  MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_LOCAL_LIVENESS_H
