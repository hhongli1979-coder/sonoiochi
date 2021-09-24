/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/opt/post/pandas_pass.h"
#include "minddata/dataset/kernels/ir/data/transforms_ir.h"
#include "minddata/dataset/kernels/data/compose_pandas_op.h"

#include <memory>

#include "minddata/dataset/engine/ir/datasetops/dataset_node.h"
#include "minddata/dataset/engine/ir/datasetops/map_node.h"
#include "minddata/dataset/engine/ir/datasetops/reduce_node.h"

namespace mindspore {
namespace dataset {

PandasPass::PandasPass() {}


Status PandasPass::Visit(std::shared_ptr<MapNode> node, bool *const modified) {
  // Set total repeats and total epochs for the TransferNode
  std::vector<std::shared_ptr<TensorOperation>> ops = node->TensorOperations();
  //Could also add toTensor and fromTensor here?
  //py::function factory = py::module::import("mindspore.dataset.transforms.factory").attr("pandas_factory");
  std::shared_ptr<transforms::PandasOperation> start_op = std::static_pointer_cast<transforms::PandasOperation>(ops.back());
  py::function factory = start_op->GetFactory();
 
 
  std::shared_ptr<transforms::PandasOperation> new_op = std::make_shared<transforms::PandasOperation>(std::string("Get"),std::string(""), factory);
  ops.insert(ops.begin(),new_op);
  new_op = std::make_shared<transforms::PandasOperation>(std::string("Put"),std::string(""), factory);
  ops.push_back(new_op);
  std::vector<std::shared_ptr<TensorOperation>> new_ops;
  new_ops.push_back(std::static_pointer_cast<TensorOperation>(std::make_shared<transforms::ComposePandasOperation>(ops)));
 
  node->setOperations(new_ops);
  return Status::OK();
}

Status PandasPass::Visit(std::shared_ptr<ReduceNode> node, bool *const modified) {
  // Set total repeats and total epochs for the TransferNode
  std::vector<std::shared_ptr<TensorOperation>> ops = node->TensorOperations();
  //Could also add toTensor and fromTensor here?
  //py::function factory = py::module::import("mindspore.dataset.transforms.factory").attr("pandas_factory");
  std::shared_ptr<transforms::PandasOperation> start_op = std::static_pointer_cast<transforms::PandasOperation>(ops.back());
  py::function factory = start_op->GetFactory();


  std::shared_ptr<transforms::PandasOperation> new_op = std::make_shared<transforms::PandasOperation>(std::string("Get"),std::string(""), factory);
  ops.insert(ops.begin(),new_op);
  new_op = std::make_shared<transforms::PandasOperation>(std::string("Put"),std::string(""), factory);
  ops.push_back(new_op);
  std::vector<std::shared_ptr<TensorOperation>> new_ops;
  new_ops.push_back(std::static_pointer_cast<TensorOperation>(std::make_shared<transforms::ComposePandasOperation>(ops)));

  node->setOperations(new_ops);
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
