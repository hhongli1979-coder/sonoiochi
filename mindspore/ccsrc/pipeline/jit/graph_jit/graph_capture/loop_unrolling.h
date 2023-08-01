#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_LOOP_UNROLLING_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_LOOP_UNROLLING_H

#include <Python.h>
#include <opcode.h>
#include <queue>
#include <set>
#include <memory>
#include "cfg.h"
#include "loop.h"
#include "pipeline/jit/graph_jit/utils/allocator.h"
#include "pipeline/jit/graph_jit/utils/utils.h"

namespace mindspore {
namespace jit {
namespace graph {

class Graph;
class LoopUnrolling {
 public:
  static bool IsloopUnorlling(LoopUnrollingReason res) { return res == kCanForItemUnroll || res == kCanWhileUnroll; }

  explicit LoopUnrolling(Graph &graph) : graph_(graph) {}
  virtual ~LoopUnrolling() = default;

  LoopUnrollingReason ExecuteLoopUnroll(Block *header);
  bool IsCFGChanged() const { return is_cfg_changed_; }
  std::string DumpLoopUnrolling();

 private:
  void Run();
  LoopUnrollingReason AnalyzeForItem();
  bool AddLoopGurad(ValueNode &value);
  LoopUnrollingReason CheckLoopUnrollingSideeffect();
  std::map<int, Block *> CopyBB();
  void CopyAndInsertBB();
  void RemoveBackedge();
  void AddLoopUnrollingInstr(Block *bb, int count);
  void FixupInstr();

  Graph &graph_;
  LoopInfo *loop_ = nullptr;
  LoopUnrollingReason res_ = kCanNotUnroll;
  int unrolling_count_ = 0;
  int loop_op_ = -1;
  int loop_arg_ = -1;
  Instr *iter_instr_ = nullptr;
  ValueNode *loop_value_ = nullptr;
  bool is_cfg_changed_ = false;
};
}  // namespace graph
}  // namespace jit
}  // namespace mindspore
#endif