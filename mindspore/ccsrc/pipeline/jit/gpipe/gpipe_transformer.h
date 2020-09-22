#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_GPIPE_GPIPE_TRANSFORMER_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_GPIPE_GPIPE_TRANSFORMER_H_

#include "ir/anf.h"
#include "ir/func_graph.h"
#include "ir/func_graph_cloner.h"
#include "pipeline/jit/resource.h"

namespace mindspore {
namespace pipeline {
class GpipeTransformer {
 public:
  GpipeTransformer(const FuncGraphManagerPtr &manager, const int &stage): manager_(manager), stage_(stage) {}
  void Coloring();
  void BroadCastColoring();
  void CutBorders();

 private:
  void DoBroadCast(const FuncGraphPtr &func);
  bool IsStageBorder(const AnfNodePtr &node);
  FuncGraphManagerPtr manager_;
  std::vector<AnfNodePtr> borders_;
  int stage_;
};
}  // namespace pipeline
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_GPIPE_GPIPE_TRANSFORMER_H_
