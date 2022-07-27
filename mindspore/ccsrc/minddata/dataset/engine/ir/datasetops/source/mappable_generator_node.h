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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_IR_DATASETOPS_SOURCE_MAPPABLE_GENERATOR_NODE_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_IR_DATASETOPS_SOURCE_MAPPABLE_GENERATOR_NODE_H_

#include <utility>
#include <vector>
#include <memory>
#include <string>
#include "minddata/dataset/engine/ir/datasetops/source/generator_node.h"

namespace mindspore {
namespace dataset {
class MappableGeneratorNode : public GeneratorNode {
 public:
  /// \brief Constructor
  MappableGeneratorNode(py::function generator_function, std::vector<std::string> column_names,
                        std::vector<DataType> column_types, int64_t source_len, std::shared_ptr<SamplerObj> sampler,
                        uint32_t num_parallel_workers,
                        std::shared_ptr<PythonMultiprocessingRuntime> python_mp = nullptr)
      : GeneratorNode(std::move(generator_function), std::move(column_names), std::move(column_types), source_len,
                      std::move(sampler), num_parallel_workers),
        python_mp_(std::move(python_mp)) {}

  /// \brief Constructor
  MappableGeneratorNode(py::function generator_function, std::shared_ptr<SchemaObj> schema, int64_t source_len,
                        std::shared_ptr<SamplerObj> sampler, uint32_t num_parallel_workers,
                        std::shared_ptr<PythonMultiprocessingRuntime> python_mp = nullptr)
      : GeneratorNode(std::move(generator_function), std::move(schema), source_len, std::move(sampler),
                      num_parallel_workers),
        python_mp_(std::move(python_mp)) {}

  /// \brief Destructor
  ~MappableGeneratorNode() override = default;

  /// \brief Node name getter
  /// \return Name of the current node
  std::string Name() const override { return kMappableGeneratorNode; }

  Status Build(std::vector<std::shared_ptr<DatasetOp>> *node_ops) override;

  /// \brief Copy the node to a new object
  /// \return A shared pointer to the new copy
  std::shared_ptr<DatasetNode> Copy() override;

 private:
  std::shared_ptr<PythonMultiprocessingRuntime> python_mp_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_IR_DATASETOPS_SOURCE_MAPPABLE_GENERATOR_NODE_H_
