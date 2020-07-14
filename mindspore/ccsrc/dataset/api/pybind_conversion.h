#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/stl_bind.h"
#include "dataset/include/datasets.h"
#include "dataset/include/transforms.h"
#include "dataset/kernels/py_func_op.h"

namespace py = pybind11;

namespace mindspore {
namespace dataset {
#define THROW_IF_ERROR(s)                                      \
  do {                                                         \
    Status rc = std::move(s);                                  \
    if (rc.IsError()) throw std::runtime_error(rc.ToString()); \
  } while (false)
float toFloat(const py::handle &handle);

int toInt(const py::handle &handle);

bool toBool(const py::handle &handle);

std::string toString(const py::handle &handle);

std::set<std::string> toStringSet(const std::optional<py::list> list);

std::map<std::string, int32_t> toStringMap(const std::optional<py::dict> dict);

std::vector<std::string> toStringVector(const std::optional<py::list> list);

std::vector<std::shared_ptr<api::TensorOperation>> toTensorOperations(std::optional<py::list> operations);
}  // namespace dataset
}  // namespace mindspore