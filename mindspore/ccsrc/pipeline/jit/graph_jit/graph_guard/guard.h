#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GUARD_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GUARD_H

#include <memory>
#include <vector>
#include <map>
#include <string>
#include <utility>
#include <tuple>
#include <Python.h>
#include "include/common/utils/python_adapter.h"
#include "pipeline/jit/graph_jit/graph_guard/trace.h"
#include "pipeline/jit/graph_jit/graph_guard/guard_utils.h"

namespace mindspore {
namespace jit {
namespace graph {

typedef enum _GuardLevel {
  GDeduce = 0,
  GId,
  GType,
  GAttr,
  GEqual,
} GuardLevel;

class OptGuard {
 public:
  OptGuard();
  OptGuard(std::map<std::string, bool> &config);
  virtual ~OptGuard() = default;
  /// \brief check whether the variables guarded have been modified
  /// \param[in] frame python frame
  /// \param[in] print guard
  /// \param[out] the variables have been modified
  virtual bool Check(PyFrameObject *frame, bool print);
  /// \brief guard the variable which has trace to retrieve
  /// \param[in] frame python frame
  /// \param[in] var to trace the path to retrieve the object
  /// \param[in] tp guard level
  /// \param[in] needSpecialize to check the content of buffer
  /// \param[in] recurseDepth to check the hierachy element access like a.b.c by depth
  /// \param[out] whether to guard successfully
  virtual bool GuardOn(TracePtr var, GuardLevel tp = GuardLevel::GDeduce,
    bool needSpecialize = true, int recurseDepth = 0);
  /// \brief return the description for the guard
  virtual std::string GetDescript();
  virtual void UpdateConfig(std::map<std::string, bool> &config);

 protected:
  std::vector<GuardItemPtr> guardList_;
  std::map<std::string, bool> config_;
};
using OptGuardPtr = std::shared_ptr<OptGuard>;

extern std::string CFG_SPECIALIZE_INT_FLOAT;
extern std::string CFG_SPECIALIZE_TENSOR;

void test_guard();

} // graph
} // jit
} // mindspore

#endif // MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GUARD_H
