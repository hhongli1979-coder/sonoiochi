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

#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_SIDE_EFFECT_H_
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_SIDE_EFFECT_H_

#include <set>
#include <map>
#include <string>
#include <vector>
#include <unordered_map>
#include "pipeline/jit/pi/graph_capture/node.h"

namespace mindspore {
namespace pijit {

class SideEffect {
 public:
  void setVariableMaps(ValueNode *originNode, ValueNode *MutatedNode) {
    VariableMutationMaps.insert({originNode, MutatedNode});
  }
  void setGlobalMaps(std::string *moduleName, ValueNode *MutatedNode) {
    GlobalMutationMaps.insert({moduleName, MutatedNode});
  }

  int getStopBci() { return StopBci; }
  void setStopBci(int bci) { StopBci = bci; }

  std::map<ValueNode *, ValueNode *> GetSideEffectInstrs() { return VariableMutationMaps; }
  void SetSideEffectInstrs(std::map<ValueNode *, ValueNode *> instrs) { VariableMutationMaps = instrs; }
  void SetLocalList(ValueNode *LocalMapNode);
  std::unordered_map<ValueNode *, int> &GetLocalMaps();
  void SetLocalMaps(ValueNode *LocalMapNode, int LocalMapArg);
  void ReprocessVariableMutationMaps();
  std::map<ValueNode *, ValueNode *> GetVariableMutationMaps() { return VariableMutationMaps; }

 private:
  std::map<ValueNode *, ValueNode *> VariableMutationMaps;
  static std::map<std::string *, ValueNode *> GlobalMutationMaps;
  std::unordered_map<ValueNode *, int> LocalInputMaps;
  int StopBci;
};

}  // namespace pijit
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_SIDE_EFFECT_H_
