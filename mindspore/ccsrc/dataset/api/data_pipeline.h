/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef DATASET_API_DATA_PIPELINE_H_
#define DATASET_API_DATA_PIPELINE_H_

#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "dataset/core/client.h" 
#include "dataset/engine/dataset_iterator.h"
#include "dataset/util/status.h"

namespace mindspore {
namespace dataset {

// Abstract class for a data pipeline.
class DataPipeline {
 public:
  // Constructor.
  DataPipeline();

  // Destructor.
  ~DataPipeline();

  // Function to add a Node to the Execution Tree.
  Status AddNodeToTree(const std::shared_ptr<DatasetOp> &dataset_op);

  // Function to add a child and parent relationship.
  Status AddChildToParentNode(const std::shared_ptr<DatasetOp> &child_op,
                              const std::shared_ptr<DatasetOp> &parent_op);

  // Function to assign the node as root.
  Status AssignRootNode(const std::shared_ptr<DatasetOp> &dataset_op);

  // Function to launch the tree execution.
  Status LaunchTreeExec();

  // Function to print the execution tree.
  void PrintTree();

  // Function to get the next row in map format.
  Status GetNextAsMap(TensorMap *row);

private:
  // Execution tree that links the dataset operators.
  std::shared_ptr<ExecutionTree> tree_;

  // Iterator that iterate over the datasets.
  std::unique_ptr<DatasetIterator> iterator_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // DATASET_API_DATA_PIPELINE_H_

