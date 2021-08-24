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

#include "minddata/dataset/engine/opt/post/repeat_pass.h"

#include <memory>

#include "minddata/dataset/engine/ir/datasetops/cache_lookup_node.h"
#include "minddata/dataset/engine/ir/datasetops/cache_merge_node.h"
#include "minddata/dataset/engine/ir/datasetops/cache_node.h"
#include "minddata/dataset/engine/ir/datasetops/epoch_ctrl_node.h"
#include "minddata/dataset/engine/ir/datasetops/repeat_node.h"
#include "minddata/dataset/engine/ir/datasetops/transfer_node.h"

namespace mindspore {
namespace dataset {

AddObjPass::AddObjPass() {}


Status AddObjPass::Visit(std::shared_ptr<MapNode> node, bool *const modified) {
  // Set total repeats and total epochs for the TransferNode
  std::vector<std::shared_ptr<TensorOperation>> ops = node->Operations()
  ops.PushFront(PandasOperation("Get",""))
  ops.PushBack(PandasOperation("Put",""))
  node->setOperations(ops)
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
