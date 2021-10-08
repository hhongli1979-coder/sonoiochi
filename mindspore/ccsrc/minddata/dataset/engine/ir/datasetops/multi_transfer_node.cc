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

#include "minddata/dataset/engine/ir/datasetops/multi_transfer_node.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/engine/datasetops/multi_device_queue_op.h"
#include "minddata/dataset/engine/opt/pass.h"
#include "minddata/dataset/util/status.h"

#include "utils/ms_context.h"

namespace mindspore {
namespace dataset {

// Constructor for MultiTransferNode
MultiTransferNode::MultiTransferNode(std::shared_ptr<DatasetNode> child, std::vector<std::string> queue_names,
                                     std::vector<std::string> device_types, std::vector<int32_t> device_ids,
                                     bool send_epoch_end, int32_t total_batch)
    : prefetch_size_(16),
      queue_names_(std::move(queue_names)),
      device_types_(std::move(device_types)),
      send_epoch_end_(send_epoch_end),
      total_batch_(total_batch),
      device_ids_(std::move(device_ids)) {
  this->AddChild(child);
}

std::shared_ptr<DatasetNode> MultiTransferNode::Copy() {
  auto node = std::make_shared<MultiTransferNode>(nullptr, queue_names_, device_types_, device_ids_, send_epoch_end_,
                                                  total_batch_);
  return node;
}

void MultiTransferNode::Print(std::ostream &out) const {
  out << Name() + "(prefetch_size:" + std::to_string(prefetch_size_) +
           ",send_epoch_end:" + (send_epoch_end_ ? "true" : "false") + ",total_batch:" + std::to_string(total_batch_) +
           ")";
}

// Validator for MultiTransferNode
Status MultiTransferNode::ValidateParams() {
  RETURN_IF_NOT_OK(DatasetNode::ValidateParams());
  if (total_batch_ < 0) {
    std::string err_msg =
      "MultiTransferNode: Total batches should be >= 0, value given: " + std::to_string(total_batch_);
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }

  if (device_ids_.size() != device_types_.size()) {
    std::string err_msg =
      "MultiTransferNode: The number of provided device_ids and the number of device_types don't match., "
      "numbers: " +
      std::to_string(device_ids_.size()) + " vs " + std::to_string(device_types_.size());
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }

  if (!queue_names_.empty() && device_ids_.size() != queue_names_.size()) {
    std::string err_msg =
      "MultiTransferNode: The number of provided device_ids and the number of queue_names don't match., "
      "numbers: " +
      std::to_string(device_ids_.size()) + " vs " + std::to_string(queue_names_.size());
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }

  // Currently, this op only supports Ascend devices.
  const auto &non_ascend_it = std::find_if(device_types_.begin(), device_types_.end(),
                                           [](const std::string &dev_type) { return dev_type != kAscendDevice; });
  if (non_ascend_it != device_types_.end()) {
    std::string err_msg =
      "MultiTransferNode: This op only supports Ascend as its device type at the moment. The given device type: " +
      *non_ascend_it;
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }

  return Status::OK();
}

// Function to build MultiDeviceQueue
Status MultiTransferNode::Build(std::vector<std::shared_ptr<DatasetOp>> *const node_ops) {
#ifdef ENABLE_MDQ
  if (queue_names_.empty()) {
    // Get uuids for queue names
    for (uint32_t i = 0; i < device_ids_.size(); i++) {
      queue_names_.emplace_back(Services::GetUniqueID());
    }
  }

  // Get device type from ms context
  // Convert device_type_ from string to DeviceType
  std::vector<MultiDeviceQueueOp::DeviceType> types;
  for (const std::string &t : device_types_) {
    MultiDeviceQueueOp::DeviceType type;
    // Currently, this op only supports Ascend devices.
    if (t == kAscendDevice) {
      type = MultiDeviceQueueOp::DeviceType::Ascend;
    } else if (t == kCPUDevice) {
      type = MultiDeviceQueueOp::DeviceType::CPU;
    } else if (t == kGPUDevice) {
      type = MultiDeviceQueueOp::DeviceType::GPU;
    } else {
      std::string err_msg = "Unknown/unsupported device target: " + t;
      MS_LOG(ERROR) << err_msg;
      RETURN_STATUS_UNEXPECTED(err_msg);
    }
    types.emplace_back(type);
  }

  auto op = std::make_shared<MultiDeviceQueueOp>(queue_names_, types, device_ids_, prefetch_size_, send_epoch_end_,
                                                 total_batch_);
  op->SetTotalRepeats(GetTotalRepeats());
  op->SetNumRepeatsPerEpoch(GetNumRepeatsPerEpoch());
  node_ops->push_back(op);
  return Status::OK();
#else
  RETURN_STATUS_UNEXPECTED("Multi Device Queue is not supported in this build of MindSpore.");
#endif
}

// Visitor accepting method for IRNodePass
Status MultiTransferNode::Accept(IRNodePass *const p, bool *const modified) {
  // Downcast shared pointer then call visitor
  return p->Visit(shared_from_base<MultiTransferNode>(), modified);
}

// Visitor accepting method for IRNodePass
Status MultiTransferNode::AcceptAfter(IRNodePass *const p, bool *const modified) {
  // Downcast shared pointer then call visitor
  return p->VisitAfter(shared_from_base<MultiTransferNode>(), modified);
}

Status MultiTransferNode::to_json(nlohmann::json *out_json) {
  nlohmann::json args;
  args["send_epoch_end"] = send_epoch_end_;
  args["total_batch"] = total_batch_;
  *out_json = args;
  return Status::OK();
}
Status MultiTransferNode::GetShardId(int32_t *const shard_id) { return DatasetNode::GetShardId(shard_id); }
Status MultiTransferNode::GetDatasetSize(const std::shared_ptr<DatasetSizeGetter> &size_getter, bool estimate,
                                         int64_t *dataset_size) {
  return DatasetNode::GetDatasetSize(size_getter, estimate, dataset_size);
}
bool MultiTransferNode::IsSizeDefined() { return DatasetNode::IsSizeDefined(); }
}  // namespace dataset
}  // namespace mindspore
