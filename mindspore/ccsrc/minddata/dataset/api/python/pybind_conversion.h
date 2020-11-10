#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/stl_bind.h"
#include "minddata/dataset/include/datasets.h"
#include "minddata/dataset/include/samplers.h"
#include "minddata/dataset/include/transforms.h"
#include "minddata/dataset/api/python/pybind_register.h"
#include "minddata/dataset/kernels/py_func_op.h"
#include "minddata/dataset/engine/ir/datasetops/source/csv_node.h"

namespace py = pybind11;

namespace mindspore {
namespace dataset {
float toFloat(const py::handle &handle);

int toInt(const py::handle &handle);

int64_t toInt64(const py::handle &handle);

bool toBool(const py::handle &handle);

std::string toString(const py::handle &handle);

std::set<std::string> toStringSet(const std::optional<py::list> list);

std::map<std::string, int32_t> toStringMap(const std::optional<py::dict> dict);

std::vector<std::string> toStringVector(const std::optional<py::list> list);

std::pair<int64_t, int64_t> toIntPair(const std::optional<py::tuple> tuple);

std::vector<std::shared_ptr<TensorOperation>> toTensorOperations(std::optional<py::list> operations);

std::vector<std::shared_ptr<DatasetNode>> toDatasetNode(std::shared_ptr<DatasetNode> self, py::list datasets);

std::shared_ptr<SamplerObj> toSamplerObj(std::optional<py::handle> py_sampler, bool isMindDataset = false);

ShuffleMode toShuffleMode(const int32_t shuffle);

std::vector<std::shared_ptr<CsvBase>> toCSVBase(py::list csv_bases);

Status ToJson(const py::handle &padded_sample, nlohmann::json *padded_sample_json,
              std::map<std::string, std::string> *sample_bytes);

Status toPadInfo(py::dict value, std::map<std::string, std::pair<TensorShape, std::shared_ptr<Tensor>>> *pad_info);

}  // namespace dataset
}  // namespace mindspore
