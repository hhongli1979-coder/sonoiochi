#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_INFER_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_INFER_H

#include <memory>
#include <vector>
#include <Python.h>

namespace mindspore {
namespace jit {
namespace graph {

class InferEngine : public std::enable_shared_from_this<InferEngine> {
 public:
  static std::shared_ptr<InferEngine> GetInstance();
  PyObject *InferPrimitive(PyObject *primitive, std::vector<PyObject *> args);
  bool SupportInfer(PyObject *primitive);
  bool Init();
  bool Deinit();

 protected:
  InferEngine();
  bool bInited = false;
};
using InferEnginePtr = std::shared_ptr<InferEngine>;

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_INFER_H