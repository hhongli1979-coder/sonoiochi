#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_ALLOCATOR_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_ALLOCATOR_H

#include "pipeline/jit/graph_jit/graph_capture/node.h"
namespace mindspore {
namespace jit {
namespace graph {

class Instr;
class LoopInfo;
class Allocator {
 public:
  Allocator() = default;
  ~Allocator();

  const std::vector<Instr *> &instr_pool() const { return instr_pool_; }
  const std::vector<AbstractNode *> &node_pool() const { return node_pool_; }

  InstrNode *NewInstrNode(int op, int arg);
  ValueNode *NewValueNode(AObject *a, int b, int c, std::vector<ValueNode *> d);

  template <class T, typename... Args>
  T *NewNode(Args &&...args) {
    T *v = new T(std::forward<Args>(args)...);
    AddNodePool(v);
    return v;
  }

  template <class T, typename... Args>
  T *NewInstr(Args &&...args) {
    T *v = new T(std::forward<Args>(args)...);
    AddInstrPool(v);
    return v;
  }

  template <class T, typename... Args>
  T *NewLoopInfo(Args &&...args) {
    T *v = new T(std::forward<Args>(args)...);
    AddLoopPool(v);
    return v;
  }

 private:
  void AddInstrPool(Instr *v) { instr_pool_.push_back(v); };
  void AddNodePool(AbstractNode *v) { node_pool_.push_back(v); };
  void AddLoopPool(LoopInfo *v) { loop_pool_.push_back(v); };

  std::vector<Instr *> instr_pool_;
  std::vector<AbstractNode *> node_pool_;
  std::vector<LoopInfo *> loop_pool_;
};
}  // namespace graph
}  // namespace jit
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_ALLOCATOR_H
