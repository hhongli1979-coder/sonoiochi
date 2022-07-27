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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_MAPPABLE_GENERATOR_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_MAPPABLE_GENERATOR_OP_H_

#include "minddata/dataset/engine/datasetops/source/mappable_leaf_op.h"
#include <string>
#include <vector>
#include <memory>
#include "pybind11/pybind11.h"
#include "minddata/dataset/api/python/python_mp.h"

namespace py = pybind11;

namespace mindspore {
namespace dataset {
#pragma GCC visibility push(hidden)

class MappableGeneratorOp : public MappableLeafOp {
 public:
  MappableGeneratorOp(py::function generator_function, std::vector<std::string> column_names,
                      std::vector<DataType> column_types, int32_t connector_size, std::shared_ptr<SamplerRT> sampler,
                      int32_t num_parallel_workers, std::shared_ptr<PythonMultiprocessingRuntime> python_mp = nullptr);

  ~MappableGeneratorOp() override = default;
  std::string Name() const override { return "MappableGeneratorOp"; }
  bool IsPython() const override { return true; }
  std::vector<int32_t> GetMPWorkerPIDs() const override;

  /// Set the instance of Python multiprocessing which will passed from Python
  /// \param [in]python_mp PythonMultiprocessingRuntime
  void SetPythonMp(std::shared_ptr<PythonMultiprocessingRuntime> python_mp);

 protected:
  Status LoadTensorRow(row_id_type row_id, TensorRow *row) override;
  Status PrepareData() override;
  Status Launch() override;
  Status AddNewWorkers(int32_t num_new_workers) override;
  Status RemoveWorkers(int32_t num_workers) override;

 private:
  py::function generator_function_;
  std::vector<std::string> column_names_;
  std::vector<DataType> column_types_;
  std::shared_ptr<PythonMultiprocessingRuntime> python_mp_;

  Status PyRowToTensorRow(const py::object &py_data, TensorRow *tensor_row);
  Status ComputeColMap() override;
};

#pragma GCC visibility pop
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_MAPPABLE_GENERATOR_OP_H_
