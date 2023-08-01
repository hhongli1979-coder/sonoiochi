#ifndef MINDSPORE_JIT_GRAPH_JIT_CONFIG_H
#define MINDSPORE_JIT_GRAPH_JIT_CONFIG_H

#include "pybind11/pybind11.h"
#include <set>

namespace mindspore {
namespace jit {
namespace graph {

namespace py = pybind11;

class GraphJitConfig {
 public:
  enum Options {
    kBoolConf = 0,
    kReplaceNNCellByConstruct,
    kPrintAfterAll,
    kPrintTraceback,
    kPrintBB,
    kPrintCFG,
    kPrintLastFrameIfBreakGraph,
    kInterpretMode,
    kNotInineAnyFunction,
    kDebugGraphBreakAtUnsupportedOperations,
    kEnableGuard,
    kGuardSubRoutine,
    kGuardSpecializeIntFloat,
    kGuardSpecializeTensor,
    kPrintGuard,
    kAutoCleanCache,
    kPruneCase,
    kLoopUnrolling,
    kInferPrimitive,
    kEnableOptimizeForAttrItem,
    kEnableEliminateUnusedOperation,
    /* ------------------------------ */
    kIntConf,
    kMaxInineDepth,
    kMaxPruneCase,
    kMaxLoopUnrolling,
    kInferPrimitiveMask,
    kInferPrimitiveMax,
    /* ------------------------------ */
    kStrListConf,
    kAllowedInlineModules,
    kOptionsCount
  };
  GraphJitConfig(){};
  explicit GraphJitConfig(const py::object &c);
  bool getBoolConfig(Options o) const { return o > kBoolConf && o < kIntConf ? bool_conf[o - kBoolConf] : false; }
  int getIntConfig(Options o) const { return o > kIntConf && o < kStrListConf ? int_conf[o - kIntConf] : 0; }
  const auto *getSetConfig(Options o) const {
    return o > kStrListConf && o < kOptionsCount ? &set_conf[o - kStrListConf] : nullptr;
  }

 private:
  bool bool_conf[kIntConf - kBoolConf];
  int int_conf[kStrListConf - kIntConf];
  std::set<std::string> set_conf[kOptionsCount - kStrListConf];
};

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif
