/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_IR_DATASETOPS_SOURCE_MULTI_TRANSFER_NODE_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_IR_DATASETOPS_SOURCE_MULTI_TRANSFER_NODE_H_

#include <memory>
#include <string>
#include <vector>

#include "minddata/dataset/engine/ir/datasetops/dataset_node.h"

namespace mindspore {
namespace dataset {

class MultiTransferNode : public DatasetNode {
 public:
  /// \brief Constructor
  MultiTransferNode(std::shared_ptr<DatasetNode> child, std::vector<std::string> queue_names,
                    std::vector<std::string> device_types, std::vector<int32_t> device_ids, bool send_epoch_end,
                    int32_t total_batch);

  /// \brief Destructor
  ~MultiTransferNode() = default;

  /// \brief Node name getter
  /// \return Name of the current node
  std::string Name() const override { return kMultiTransferNode; }

  /// \brief Print the description
  /// \param out - The output stream to write output to
  void Print(std::ostream &out) const override;

  /// \brief Copy the node to a new object
  /// \return A shared pointer to the new copy
  std::shared_ptr<DatasetNode> Copy() override;

  /// \brief a base class override function to create the required runtime dataset op objects for this class
  /// \param node_ops - A vector containing shared pointer to the Dataset Ops that this object will create
  /// \return Status Status::OK() if build successfully
  Status Build(std::vector<std::shared_ptr<DatasetOp>> *const node_ops) override;

  /// \brief Parameters validation
  /// \return Status Status::OK() if all the parameters are valid
  Status ValidateParams() override;

  /// \brief Base-class override for accepting IRNodePass visitor
  /// \param[in] p The node to visit
  /// \param[out] modified Indicator if the node was modified
  /// \return Status of the node visit
  Status Accept(IRNodePass *const p, bool *const modified) override;

  /// \brief Base-class override for accepting IRNodePass visitor
  /// \param[in] p The node to visit
  /// \param[out] modified Indicator if the node was modified
  /// \return Status of the node visit
  Status AcceptAfter(IRNodePass *const p, bool *const modified) override;

  /// \brief Getter functions
  const std::vector<std::string> &QueueNames() const { return queue_names_; }
  const std::vector<int32_t> &DeviceIds() const { return device_ids_; }
  const std::vector<std::string> &DeviceTypes() const { return device_types_; }
  int32_t PrefetchSize() const { return prefetch_size_; }
  bool SendEpochEnd() const { return send_epoch_end_; }
  int32_t TotalBatch() const { return total_batch_; }

  /// \brief Get the arguments of node
  /// \param[out] out_json JSON string of all attributes
  /// \return Status of the function
  Status to_json(nlohmann::json *out_json) override;
  Status GetShardId(int32_t *const shard_id) override;
  Status GetDatasetSize(const std::shared_ptr<DatasetSizeGetter> &size_getter, bool estimate,
                        int64_t *dataset_size) override;
  bool IsSizeDefined() override;

 private:
  std::vector<std::string> queue_names_;
  std::vector<int32_t> device_ids_;
  std::vector<std::string> device_types_;
  int32_t prefetch_size_;
  bool send_epoch_end_;
  int32_t total_batch_;
};

}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_IR_DATASETOPS_SOURCE_MULTI_TRANSFER_NODE_H_
