#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_INLINE_CHECK_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_INLINE_CHECK_H

#include "node.h"

namespace mindspore {
namespace jit {
namespace graph {

// check the function is special function that mindspore support and not inline,
// the return values or type can be infer
// set key for handler
bool isNoNeedInineAndMinsporeSupportFunc(const py::object &, std::string &key, bool bInferPrimitive);

// infer the return value of special function and generate subgraph, or clear subgraph
// return true if special function has subgraph
bool handleSpecialFunc(std::string &, CallNode *);

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif
