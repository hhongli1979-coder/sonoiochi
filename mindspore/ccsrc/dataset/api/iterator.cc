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
#include "dataset/include/iterator.h"
#include "dataset/core/client.h"

namespace mindspore {
namespace dataset {

// Get the next row from the data pipeline.
void Iterator::GetNextRow(TensorMap *row) {
  Status rc = iterator_->GetNextAsMap(row);
  if (rc.IsError()) {
    MS_LOG(ERROR) << "GetNextRow: Failed to get next row.";
    row->clear();
  }
}

// Shut down the data pipeline.
void Iterator::Stop() {
  // Releasing the iterator_ unique_ptre. This should trigger the destructor of iterator_.
  iterator_.reset();

  // Release ownership of tree_ shared pointer. This will decrement the ref count.
  tree_.reset();
}

// Function to build and launch the execution tree.
Status Iterator::BuildAndLaunchTree(std::vector<std::shared_ptr<DatasetOp>> ops) {
  Status rc;
  // One time init
  rc = GlobalInit();
  RETURN_IF_NOT_OK(rc);

  // Instantiate the execution tree
  tree_ = std::make_shared<ExecutionTree>();

  // Go through the list of DatasetOp and add it to the execution tree.
  for (int i = 0; i < ops.size(); i++) {
    // Add a node to the execution tree.
    RETURN_IF_NOT_OK(tree_->AssociateNode(ops[i]));

    // Link the child to parent relationship.
    if (i > 0) {
      RETURN_IF_NOT_OK(ops[i]->AddChild(ops[i - 1]));
    }

    // This is the root node.
    if (i == ops.size() - 1) {
      RETURN_IF_NOT_OK(tree_->AssignRoot(ops[i]));
    }
  }

  // Launch the execution tree.
  RETURN_IF_NOT_OK(tree_->Prepare());
  RETURN_IF_NOT_OK(tree_->Launch());

  iterator_ = std::make_unique<DatasetIterator>(tree_);
  if (iterator_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("Cannot create an Iterator.");
  }

  return Status::OK();
}


}  // namespace dataset
}  // namespace mindspore
