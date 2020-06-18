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

#ifndef DATASET_INCLUDE_ITERATOR_H_
#define DATASET_INCLUDE_ITERATOR_H_

#include <unordered_map>
#include <memory>
#include <vector>

#include "tensor.h"

namespace mindspore {
namespace dataset {

// Forward declare
class ExecutionTree;
class DatasetIterator;
class DatasetOp;
class Dataset;

using TensorMap = std::unordered_map<std::string, std::shared_ptr<Tensor>>;

// Abstract class for iterating over the dataset.
class Iterator {
 public:

  ///\brief Constructor
  Iterator() = default;

  ///\brief Destructor
  ~Iterator() = default;

  ///\brief Method for building and launching the pipeline.
  ///\param[in] ops - a vector of DatasetOp in the data pipeline.
  ///\return - a Status error code, returns OK if no error encountered.
  Status BuildAndLaunchTree(std::shared_ptr<Dataset> ds);

  ///\brief Function to get the next row from the data pipeline.
  ///\param[out] row - the output tensor row.
  void GetNextRow(TensorMap *row);

  ///\brief Function to shut down the data pipeline.
  void Stop();

 private:

  // Runtime tree.
  // Use shared_ptr instead of unique_ptr because the DatasetIterator constructor takes in a shared_ptr type.
  std::shared_ptr<ExecutionTree> tree_;

  // Runtime iterator
  std::unique_ptr<DatasetIterator> iterator_;

};


}  // namespace dataset
}  // namespace mindspore

#endif  // DATASET_INCLUDE_ITERATOR_H_
