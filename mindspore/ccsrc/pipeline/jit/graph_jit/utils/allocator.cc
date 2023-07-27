#include "allocator.h"
#include "pipeline/jit/graph_jit/graph_capture/cfg.h"
#include "pipeline/jit/graph_jit/graph_capture/loop.h"

namespace mindspore {
namespace jit {
namespace graph {
Allocator::~Allocator() {
  for (Instr *i : instr_pool_) {
    delete i;
  }
  instr_pool_.clear();
  for (AbstractNode *i : node_pool_) {
    delete i;
  }
  node_pool_.clear();
  for (LoopInfo *i : loop_pool_) {
    delete i;
  }
  loop_pool_.clear();
}

InstrNode *Allocator::NewInstrNode(int op, int arg) { return NewNode<InstrNode>(op, arg); }

ValueNode *Allocator::NewValueNode(AObject *a, int b, int c, std::vector<ValueNode *> d) {
  return NewNode<ValueNode>(a, b, c, d);
}
}  // namespace graph
}  // namespace jit
}  // namespace mindspore
