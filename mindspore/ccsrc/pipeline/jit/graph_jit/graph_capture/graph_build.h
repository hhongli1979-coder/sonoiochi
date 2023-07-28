#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_BUILD_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_BUILD_H

#include "graph.h"

namespace mindspore {
namespace jit {
namespace graph {

class GraphBuilder {
 public:
  static const char *ID___self__;
  static const char *ID___globals__;
  static const char *ID___call__;
  static const char *ID_construct;

  GraphBuilder(const PyFrameObject *f);
  GraphBuilder(GraphBuilder *r, GraphBuilder *p, PyCodeObject *co, PyObject *globals, FrameStates &frame)
      : root_(r), parent_(p), graph_(NewGraph(co, globals)), frame_(frame), current_block_(nullptr) {}
  ~GraphBuilder() {
    for (auto i : graph_pool_) {
      delete i;
    }
    graph_pool_.clear();
  }

  /**
   * return false if should break graph
   */
  StopTraceReason buildGraph(int depth = 0);
  void Reset();

  void CollectInlineInfo(CallNode *node, int depth);
  Graph *getGraph() const { return graph_; }
  void DumpDFG();

  // NOTE: nn.Cell will return 'construct'
  static py::object FindPyFunc(AObject *vobj);
  static py::object GetFuncInfo(ValueNode *func_node);

  static bool HandleCallClass(CallNode *call_node);

 private:
  GraphBuilder *root_;
  GraphBuilder *parent_;
  Graph *graph_;
  FrameStates frame_;
  Block *current_block_;
  int cur_bci_;

  // return false if has unsupport bytecode
  bool bytecode_do(const Instr &instr);

  void ResetBci(int i) { cur_bci_ = i; };
  bool PruneBranch(const Instr &);

  // new return node
  void DoReturn(ValueNode *);

  // UNPACK_SEQUENCE, UNPACK_EX
  bool DoUnpack(ValueNode *iter, int cnt, int cnt_after);

  // generat value node for UNPACK_SEQUENCE, UNPACK_EX
  void GenIndexItemGeneral(ValueNode *iterable, int i, int j);

  // create and update condition node
  void CreateAndSetConditionNode(ValueNode *cond);

  // return true if inline
  StopTraceReason buildSubGraph(CallNode *call_node, int depth = 0);
  bool handlePosParam(PyCodeObject *co, std::vector<ValueNode *> &params, AbstractNodeList &extra_oper,
                      FrameStates &frame, bool hidden_self, PyObject *defs);
  bool unpack_param(std::vector<ValueNode *> &params, AbstractNodeList &extra_oper, bool has_dict);
  bool handleKWParam(PyCodeObject *co, std::vector<ValueNode *> &params, AbstractNodeList &extra_oper,
                     FrameStates &frame);
  bool handleFuncParam(CallNode *call_node, PyFunctionObject *func_info, FrameStates &frame);

  // return true if not inline
  bool WhiteListFuncCheckAndInfer(CallNode *, py::object f);

  // return true if function is recusion call
  bool RecusionCheck(PyCodeObject *);

  // create merge node
  ValueNode *merge(ValueNode *a, ValueNode *b, Block *tar_block);
  void mergeFrameState(Block *tar_block);

  // frame operation
  ValueNode *&seek(int p) { return frame_.Peek(p); }
  void push(ValueNode *v) { frame_.Push(v); }
  ValueNode *pop() { return frame_.Pop(); }
  void popn(int n) { frame_.Popn(n); }
  ValueNode *getLocal(int i) { return frame_.Local(i); };
  void setLocal(int i, ValueNode *n) { frame_.SetLocal(i, n); }
  ValueNode *loadDeref(int i) { return frame_.Closure(i)->getValue(); }
  void storeDeref(int i, ValueNode *n) { frame_.Closure(i)->setValue(n); }

  // pointers
  std::vector<Graph *> graph_pool_;
  ValueNode *NewValueNode(AObject *o, int op, int arg, std::vector<ValueNode *> p);
  ValueNode *NewValueNode(AObject *o, const Instr &, std::vector<ValueNode *> p);
  InstrNode *NewInstrNode(int op, int arg);
  Graph *NewGraph(PyCodeObject *co, PyObject *f_globals);
};

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif
