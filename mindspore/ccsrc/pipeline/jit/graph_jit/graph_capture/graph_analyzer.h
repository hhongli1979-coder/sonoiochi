#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_ANALYZER_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_ANALYZER_H

#include "graph.h"

namespace mindspore {
namespace jit {
namespace graph {

class GraphAnalyzer {
 public:
  // escaped_locals and captured.values do not intersect
  struct CapturedInfo {
    struct {
      std::set<ValueNode *> inputs;                   // graph inputs
      std::set<ValueNode *> values;                   // graph produce value
      std::vector<ValueNode *> order;                 // value produce order
    } captured_locals;
    std::set<ValueNode *> escaped_locals;             // all intepret values
    std::vector<ValueNode *> ordered_escaped_locals;  // value produce order
  };

  GraphAnalyzer(Graph *g) : graph_(g) {}
  auto &GetCaptureInfo() { return info_; }
  const auto &Config() { return graph_->Config(); }
  void Analyze();
  bool HasTensorOperation() const;

 private:
  bool AnalyzeRecusion(Graph *g);
  bool AnalyzeBlock(Block *g);
  bool AnalyzeCall(CallNode *);
  bool TryToCapture(AbstractNode *value);
  bool AddToCaptured(ValueNode *value);
  void AddToEscaped(ValueNode *value);
  bool ProduceInterpretValue(ValueNode *v);
  void CollectInputs();
  void CleanCapturedValue();

  Graph *graph_;
  CapturedInfo info_;
};

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif
