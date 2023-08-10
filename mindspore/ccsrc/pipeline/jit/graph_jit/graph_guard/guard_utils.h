#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GUARD_UTILS_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GUARD_UTILS_H

#include <memory>
#include <vector>
#include <map>
#include <string>
#include <utility>
#include <tuple>
#include <Python.h>
#include "include/common/utils/python_adapter.h"
#include "pipeline/jit/graph_jit/graph_guard/trace.h"

namespace mindspore {
namespace jit {
namespace graph {

class GuardItem {
 public:
  GuardItem(TracePtr var);
  virtual ~GuardItem() = default;
  virtual bool Check(PyFrameObject *frame) = 0;
  virtual bool Check(PyObject *obj) = 0;
  virtual std::string ToString() = 0;
 protected:
  TracePtr var_;
};
using GuardItemPtr = std::shared_ptr<GuardItem>;

/// \brief check whether elements are equal
/// \param[in] obj
/// \param[in] needSpecialize to check the content of buffer
/// \param[in] recurseDepth to check the hierachy element access like a.b.c by depth
GuardItemPtr GuardEqual(TracePtr obj, bool needSpecialize = true, int recurseDepth = INT_MAX);
GuardItemPtr GuardType(TracePtr obj);
GuardItemPtr GuardId(TracePtr obj);
GuardItemPtr GuardAttr(TracePtr obj);

} // graph
} // jit
} // mindspore

#endif // MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GUARD_UTILS_H
