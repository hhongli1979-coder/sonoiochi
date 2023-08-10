#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_EXTERNAL_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_EXTERNAL_H

#include "pybind11/pybind11.h"

namespace py = pybind11;
namespace mindspore {
py::bool_ graph_jit_enable();
py::bool_ graph_jit_disable();
py::bool_ graph_jit_should_compile(const py::object &func, const py::object &tag);
// belowing code is used for debugging code generate, and will be remove soon
py::object test_graph_ir_code_gen(const py::object &func);
}  // namespace mindspore

#endif
