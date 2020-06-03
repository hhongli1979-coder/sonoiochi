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
#include "dataset/api/data_pipeline.h"

#include <set>
#include <map>

#include "common/utils.h"
#include "dataset/engine/datasetops/source/mnist_op.h"
#include "dataset/core/tensor.h"
#include "dataset/engine/dataset_iterator.h"
#include "dataset/util/random.h"
#include "dataset/util/status.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace dataset {

// Constructor.
DataPipeline::DataPipeline() : iterator_(nullptr) {
  try {
    // One time init
    (void)GlobalInit();

    // Instantiate the execution tree
    tree_ = std::make_shared<ExecutionTree>();
  } catch (const std::exception &err) {
    MS_LOG(ERROR) << "Dataset pipeline exception caught on init: " << err.what() << ".";
    return;
  }
}

// Destructor.
DataPipeline::~DataPipeline() {
  // Release tree
  tree_.reset();
}

// Function to add a Node to the Execution Tree.
Status DataPipeline::AddNodeToTree(const std::shared_ptr<DatasetOp> &dataset_op) {
  // Associate current dataset op node with the tree.
  RETURN_IF_NOT_OK(tree_->AssociateNode(dataset_op));
  return Status::OK();
}
// Function to add a child and parent relationship.
Status DataPipeline::AddChildToParentNode(const std::shared_ptr<DatasetOp> &child_op,
                                          const std::shared_ptr<DatasetOp> &parent_op) {
  // Link this relationship.
  // Note parent node takes ownership of the child
  return (parent_op->AddChild(child_op));
}

// Function to assign the node as root.
Status DataPipeline::AssignRootNode(const std::shared_ptr<DatasetOp> &dataset_op) {
  return (tree_->AssignRoot(dataset_op));
}

// Function to launch the tree execution.
Status DataPipeline::LaunchTreeExec() {
  RETURN_IF_NOT_OK(tree_->Prepare());
  RETURN_IF_NOT_OK(tree_->Launch());

  iterator_ = std::make_unique<DatasetIterator>(tree_);
  if (iterator_ == nullptr) RETURN_STATUS_UNEXPECTED("Cannot create an Iterator.");

  return Status::OK();
}

// Function to print the tree.
void DataPipeline::PrintTree() {
  for (auto itr = tree_->begin(); itr != tree_->end(); ++itr) {
    std::stringstream ss;
    ss << *itr;
    MS_LOG(INFO) << "Operator ID is " << itr->id() << ". Details: " << ss.str().c_str() << ".";
  }
}

// Function to get the next row in map format.
Status DataPipeline::GetNextAsMap(TensorMap *row) {
  Status rc = iterator_->GetNextAsMap(row);
  RETURN_IF_NOT_OK(rc);

  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore

