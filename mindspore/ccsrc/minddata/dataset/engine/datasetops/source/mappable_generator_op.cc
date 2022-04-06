/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "minddata/dataset/engine/datasetops/source/mappable_generator_op.h"
#include <utility>
#include <vector>
#include <memory>

namespace mindspore {
namespace dataset {
MappableGeneratorOp::MappableGeneratorOp(py::function generator_function, std::vector<std::string> column_names,
                                         std::vector<DataType> column_types, int32_t connector_size,
                                         std::shared_ptr<SamplerRT> sampler, int32_t num_parallel_workers,
                                         std::shared_ptr<PythonMultiprocessingRuntime> python_mp)
    : MappableLeafOp(num_parallel_workers, connector_size, std::move(sampler)),
      generator_function_(std::move(generator_function)),
      column_names_(std::move(column_names)),
      column_types_(std::move(column_types)),
      python_mp_(std::move(python_mp)) {}

Status MappableGeneratorOp::PrepareData() { return Status::OK(); }

Status MappableGeneratorOp::LoadTensorRow(row_id_type row_id, TensorRow *row) {
  {
    py::gil_scoped_acquire gil_acquire;
    if (Py_IsInitialized() == 0) {
      return {StatusCode::kMDPythonInterpreterFailure, "[Internal ERROR] Python Interpreter is finalized."};
    }
    try {
      RETURN_IF_NOT_OK(PyRowToTensorRow(generator_function_(row_id), row));
    } catch (const py::error_already_set &e) {
      return {StatusCode::kMDPyFuncException, e.what()};
    }
  }
  return Status::OK();
}

Status MappableGeneratorOp::PyRowToTensorRow(const py::object &py_data, TensorRow *tensor_row) {
  if (!py::isinstance<py::tuple>(py_data)) {
    return {StatusCode::kMDPyFuncException, __LINE__, __FILE__,
            "Invalid Python function, the 'source' of 'GeneratorDataset' should return a tuple of NumPy arrays, "
            "but got " +
              std::string(py::str(py_data))};
  }
  auto py_row = py_data.cast<py::tuple>();
  // Check if returned number of columns matches with column names
  if (py_row.size() != column_names_.size()) {
    return {StatusCode::kMDPyFuncException, __LINE__, __FILE__,
            "Invalid Python function, the 'source' of 'GeneratorDataset' should return same number of NumPy arrays as "
            "specified in column_names, the size of column_names is:" +
              std::to_string(column_names_.size()) +
              " and number of returned NumPy array is:" + std::to_string(py_row.size())};
  }
  // Iterate over two containers simultaneously for memory copy
  for (int i = 0; i < py_row.size(); ++i) {
    py::object ret_py_ele = py_row[i];
    if (!py::isinstance<py::array>(ret_py_ele)) {
      return {StatusCode::kMDPyFuncException, __LINE__, __FILE__,
              "Invalid python function, 'GeneratorDataset' should return a tuple of NumPy arrays, but got " +
                std::string(py::str(ret_py_ele))};
    }
    std::shared_ptr<Tensor> tensor;
    RETURN_IF_NOT_OK(Tensor::CreateFromNpArray(ret_py_ele.cast<py::array>(), &tensor));
    if ((!column_types_.empty()) && (column_types_[i] != DataType::DE_UNKNOWN) &&
        (column_types_[i] != tensor->type())) {
      return {StatusCode::kMDPyFuncException, __LINE__, __FILE__,
              "Invalid Python function, type of returned data in 'GeneratorDataset' should be same with "
              "specified column_types, but the type of returned data: " +
                std::string(py::str(ret_py_ele)) + ", specified column type: " + column_types_[i].ToString()};
    }
    tensor_row->push_back(tensor);
  }
  return Status(StatusCode::kSuccess, "");
}

Status MappableGeneratorOp::Launch() {
  if (python_mp_ != nullptr) {
    RETURN_UNEXPECTED_IF_NULL(python_mp_);
    MS_LOG(DEBUG) << "Launch Python Multiprocessing for MappableGeneratorOp:" << id();
    python_mp_->launch(id());
  }
  return Status::OK();
}

Status MappableGeneratorOp::AddNewWorkers(int32_t num_new_workers) {
  CHECK_FAIL_RETURN_UNEXPECTED(num_new_workers > 0, "Number of workers added should be greater than 0.");
  RETURN_IF_NOT_OK(ParallelOp::AddNewWorkers(num_new_workers));
  if (python_mp_ != nullptr) {
    RETURN_UNEXPECTED_IF_NULL(python_mp_);
    python_mp_->add_new_workers(num_new_workers);
  }
  return Status::OK();
}

Status MappableGeneratorOp::RemoveWorkers(int32_t num_workers) {
  CHECK_FAIL_RETURN_UNEXPECTED(num_workers > 0, "Number of workers removed should be greater than 0.");
  RETURN_IF_NOT_OK(ParallelOp::RemoveWorkers(num_workers));
  if (python_mp_ != nullptr) {
    RETURN_UNEXPECTED_IF_NULL(python_mp_);
    python_mp_->remove_workers(num_workers);
  }
  return Status::OK();
}

std::vector<int32_t> MappableGeneratorOp::GetMPWorkerPIDs() const {
  if (python_mp_ != nullptr) {
    return python_mp_->get_pids();
  }
  return DatasetOp::GetMPWorkerPIDs();
}

Status MappableGeneratorOp::ComputeColMap() {
  // Setup column names map (base class field)
  if (column_name_id_map_.empty()) {
    for (size_t i = 0; i < column_names_.size(); ++i) {
      column_name_id_map_[column_names_[i]] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

void MappableGeneratorOp::SetPythonMp(std::shared_ptr<PythonMultiprocessingRuntime> python_mp) {
  python_mp_ = std::move(python_mp);
}
}  // namespace dataset
}  // namespace mindspore
