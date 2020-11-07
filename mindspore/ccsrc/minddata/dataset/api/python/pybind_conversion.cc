#include "pybind_conversion.h"

namespace mindspore {
namespace dataset {
float toFloat(const py::handle &handle) { return py::reinterpret_borrow<py::float_>(handle); }

int toInt(const py::handle &handle) { return py::reinterpret_borrow<py::int_>(handle); }

bool toBool(const py::handle &handle) { return py::reinterpret_borrow<py::bool_>(handle); }

std::string toString(const py::handle &handle) { return py::reinterpret_borrow<py::str>(handle); }

std::set<std::string> toStringSet(const std::optional<py::list> list) {
  std::set<std::string> set;
  if (list) {
    for (auto l : *list) {
      if (!l.is_none()) {
        (void)set.insert(py::str(l));
      }
    }
  }
  return set;
}

std::map<std::string, int32_t> toStringMap(const std::optional<py::dict> dict) {
  std::map<std::string, int32_t> map;
  if (dict) {
    for (auto p : *dict) {
      (void)map.insert(std::make_pair(toString(p.first), toInt(p.second)));
    }
  }
  return map;
}

std::vector<std::string> toStringVector(const std::optional<py::list> list) {
  std::vector<std::string> vector;
  if (list) {
    for (auto l : *list) {
      if (!l.is_none())
        vector.push_back(py::str(l));
      else
        vector.emplace_back("");
    }
  }
  return vector;
}

std::vector<std::shared_ptr<TensorOperation>> toTensorOperations(std::optional<py::list> operations) {
  std::vector<std::shared_ptr<TensorOperation>> vector;
  if (operations) {
    for (auto op : *operations) {
      std::shared_ptr<TensorOp> tensor_op;
      if (py::isinstance<TensorOp>(op)) {
        tensor_op = op.cast<std::shared_ptr<TensorOp>>();
      } else if (py::isinstance<py::function>(op)) {
        tensor_op = std::make_shared<PyFuncOp>(op.cast<py::function>());
      } else {
        THROW_IF_ERROR(
          []() { RETURN_STATUS_UNEXPECTED("Error: tensor_op is not recognised (not TensorOp and not pyfunc)."); }());
      }
      vector.push_back(std::make_shared<transforms::PreBuiltOperation>(tensor_op));
    }
  }
  return vector;
}

std::vector<std::shared_ptr<DatasetNode>> toDatasetNode(std::shared_ptr<DatasetNode> self, py::list datasets) {
  std::vector<std::shared_ptr<DatasetNode>> vector;
  vector.push_back(self);
  if (datasets) {
    for (auto ds : *datasets) {
      if (py::isinstance<DatasetNode>(ds)) {
        vector.push_back(ds.cast<std::shared_ptr<DatasetNode>>());
      } else {
        THROW_IF_ERROR(
          []() { RETURN_STATUS_UNEXPECTED("Error: datasets is not recognised (not a DatasetNode instance)."); }());
      }
    }
  }
  return vector;
}

std::shared_ptr<SamplerObj> toSamplerObj(std::optional<py::handle> py_sampler) {
  if (py_sampler) {
    auto create = py::reinterpret_borrow<py::object>(py_sampler.value()).attr("create");
    std::shared_ptr<SamplerRT> sampler = create().cast<std::shared_ptr<SamplerRT>>();
    std::shared_ptr<SamplerObj> sampler_obj = std::make_shared<PreBuiltSamplerObj>(std::move(sampler));
    return sampler_obj; 
  } else {
    THROW_IF_ERROR([]() { RETURN_STATUS_UNEXPECTED("Error: sampler input is not SamplerRT."); }());
  }
  return nullptr;
}

ShuffleMode toShuffleMode(const int32_t shuffle) {
  ShuffleMode s;
  if (shuffle == 0) {
    s = ShuffleMode::kFalse;
  } else if (shuffle == 1) {
    s = ShuffleMode::kFiles;
  } else if (shuffle == 2) {
    s = ShuffleMode::kGlobal;
  }
  return s;
}

std::vector<std::shared_ptr<CsvBase>> toCSVBase(py::list csv_bases) {
  std::vector<std::shared_ptr<CsvBase>> vector;
  if (csv_bases) {
    for (auto base : *csv_bases) {
      if (py::isinstance<py::int_>(base)) {
        vector.push_back(std::make_shared<CsvRecord<int>>(CsvType::INT, toInt(base)));
      } else if (py::isinstance<py::float_>(base)) {
        vector.push_back(std::make_shared<CsvRecord<float>>(CsvType::FLOAT, toFloat(base)));
      } else if (py::isinstance<py::str>(base)) {
        vector.push_back(std::make_shared<CsvRecord<std::string>>(CsvType::STRING, toString(base)));
      } else {
        THROW_IF_ERROR([]() { RETURN_STATUS_UNEXPECTED("Error: each default value must be int, float, or string"); }());
      }
    }
  }
  return vector;
}

}  // namespace dataset
}  // namespace mindspore
