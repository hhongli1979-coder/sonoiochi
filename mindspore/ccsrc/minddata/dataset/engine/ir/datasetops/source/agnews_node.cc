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

#include "minddata/dataset/engine/ir/datasetops/source/agnews_node.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/engine/datasetops/source/agnews_op.h"
#include "minddata/dataset/engine/datasetops/source/csv_op.h"
#include "minddata/dataset/util/status.h"
namespace mindspore {
namespace dataset {

// Constructor for AGNEWSNode
AGNEWSNode::AGNEWSNode(const std::string &dataset_dir, int64_t num_samples,
                       ShuffleMode shuffle, const std::string &usage,
                       int32_t num_shards, int32_t shard_id,
                       const std::shared_ptr<DatasetCache> &cache)
    : NonMappableSourceNode(std::move(cache)), dataset_dir_(dataset_dir),
      num_samples_(num_samples), shuffle_(shuffle), num_shards_(num_shards),
      shard_id_(shard_id), usage_(usage),
      agnews_files_list_(WalkAllFiles(usage, dataset_dir)) {
  // Update the num_shards_ in global context. this number is only used for now
  // by auto_num_worker_pass. User discretion is advised. Auto_num_worker_pass
  // is currently an experimental feature which can still work if the
  // num_shards_ isn't 100% correct. The reason behind is for now,
  // PreBuildSampler doesn't offer a way to return num_shards. Once
  // PreBuildSampler is phased out, this can be cleaned up.
  GlobalContext::config_manager()->set_num_shards_for_auto_num_workers(
      num_shards_);
}

std::shared_ptr<DatasetNode> AGNEWSNode::Copy() {
  auto node =
      std::make_shared<AGNEWSNode>(dataset_dir_, num_samples_, shuffle_, usage_,
                                   num_shards_, shard_id_, cache_);
  return node;
}

void AGNEWSNode::Print(std::ostream &out) const {
  out << (Name() + "(cache:" + ((cache_ != nullptr) ? "true" : "false") +
          ",..." + ",num_shards:" + std::to_string(num_shards_) +
          ",shard_id:" + std::to_string(shard_id_) + ")");
}

Status AGNEWSNode::ValidateParams() {
  RETURN_IF_NOT_OK(DatasetNode::ValidateParams());
  RETURN_IF_NOT_OK(ValidateDatasetDirParam("AGNEWSNode", dataset_dir_));
  RETURN_IF_NOT_OK(
      ValidateStringValue("AGNEWSNode", usage_, {"train", "test", "all"}));
  if (num_samples_ < 0) {
    std::string err_msg = "AGNEWSNode: Invalid number of samples: " +
                          std::to_string(num_samples_);
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }
  if (num_shards_ < 1) {
    std::string err_msg =
        "AGNEWSNode: Invalid number of shards: " + std::to_string(num_shards_);
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }
  RETURN_IF_NOT_OK(
      ValidateDatasetShardParams("AGNEWSNode", num_shards_, shard_id_));

  if (!column_names_.empty()) {
    RETURN_IF_NOT_OK(ValidateDatasetColumnParam("AGNEWSNode", "column_names",
                                                column_names_));
  }
  return Status::OK();
}

// Function to build AGNEWSNode
Status
AGNEWSNode::Build(std::vector<std::shared_ptr<DatasetOp>> *const node_ops) {
  bool shuffle_files =
      (shuffle_ == ShuffleMode::kGlobal || shuffle_ == ShuffleMode::kFiles);
  // Sort the dataset files in a lexicographical order
  std::vector<std::string> sorted_dataset_files = agnews_files_list_;
  std::sort(sorted_dataset_files.begin(), sorted_dataset_files.end());

  std::vector<std::shared_ptr<AGNEWSOp::BaseRecord>> column_default;
  column_default.push_back(
      std::make_shared<AGNEWSOp::Record<std::string>>(AGNEWSOp::STRING, ""));
  column_default.push_back(
      std::make_shared<AGNEWSOp::Record<std::string>>(AGNEWSOp::STRING, ""));
  column_default.push_back(
      std::make_shared<AGNEWSOp::Record<std::string>>(AGNEWSOp::STRING, ""));
  std::vector<std::string> column_name = {"col1", "col2", "col3"};

  char field_delim_ = ',';
  std::shared_ptr<AGNEWSOp> agnews_op = std::make_shared<AGNEWSOp>(
      num_workers_, num_samples_, worker_connector_size_, connector_que_size_,
      shuffle_files, num_shards_, shard_id_, field_delim_, column_default,
      column_name, sorted_dataset_files);

  RETURN_IF_NOT_OK(agnews_op->Init());

  if (shuffle_ == ShuffleMode::kGlobal) {
    // Inject ShuffleOp
    std::shared_ptr<DatasetOp> shuffle_op = nullptr;
    int64_t num_rows = 0;

    // First, get the number of rows in the dataset
    RETURN_IF_NOT_OK(
        agnews_op->CountAllFileRows(sorted_dataset_files, &num_rows));

    // Add the shuffle op after this op
    RETURN_IF_NOT_OK(AddShuffleOp(sorted_dataset_files.size(), num_shards_,
                                  num_rows, 0, connector_que_size_,
                                  &shuffle_op));
    shuffle_op->set_total_repeats(GetTotalRepeats());
    shuffle_op->set_num_repeats_per_epoch(GetNumRepeatsPerEpoch());
    node_ops->push_back(shuffle_op);
  }
  agnews_op->set_total_repeats(GetTotalRepeats());
  agnews_op->set_num_repeats_per_epoch(GetNumRepeatsPerEpoch());
  node_ops->push_back(agnews_op);
  return Status::OK();
}

// Get the shard id of node
Status AGNEWSNode::GetShardId(int32_t *shard_id) {
  *shard_id = shard_id_;
  return Status::OK();
}

// Get Dataset size
Status AGNEWSNode::GetDatasetSize(
    const std::shared_ptr<DatasetSizeGetter> &size_getter, bool estimate,
    int64_t *dataset_size) {
  if (dataset_size_ > 0) {
    *dataset_size = dataset_size_;
    return Status::OK();
  }
  bool shuffle_files =
      (shuffle_ == ShuffleMode::kGlobal || shuffle_ == ShuffleMode::kFiles);
  std::vector<std::shared_ptr<AGNEWSOp::BaseRecord>> column_default;
  column_default.push_back(
      std::make_shared<CsvOp::Record<std::string>>(AGNEWSOp::STRING, ""));
  column_default.push_back(
      std::make_shared<CsvOp::Record<std::string>>(AGNEWSOp::STRING, ""));
  column_default.push_back(
      std::make_shared<CsvOp::Record<std::string>>(AGNEWSOp::STRING, ""));

  std::vector<std::string> column_name = {"col1", "col2", "col3"};

  char field_delim_ = ',';
  std::shared_ptr<AGNEWSOp> op = std::make_shared<AGNEWSOp>(
      num_workers_, num_samples_, worker_connector_size_, connector_que_size_,
      shuffle_files, num_shards_, shard_id_, field_delim_, column_default,
      column_name, agnews_files_list_);

  RETURN_IF_NOT_OK(op->Init());

  int64_t num_rows, sample_size;
  RETURN_IF_NOT_OK(op->CountAllFileRows(agnews_files_list_, &num_rows));
  sample_size = num_samples_;
  num_rows = static_cast<int64_t>(ceil(num_rows / (1.0 * num_shards_)));
  *dataset_size = sample_size > 0 ? std::min(num_rows, sample_size) : num_rows;
  dataset_size_ = *dataset_size;
  return Status::OK();
}

Status AGNEWSNode::to_json(nlohmann::json *out_json) {
  nlohmann::json args;
  args["num_parallel_workers"] = num_workers_;
  args["dataset_dir"] = dataset_dir_;
  args["usage"] = usage_;
  args["num_samples"] = num_samples_;
  args["shuffle"] = shuffle_;
  args["num_shards"] = num_shards_;
  args["shard_id"] = shard_id_;
  if (cache_ != nullptr) {
    nlohmann::json cache_args;
    RETURN_IF_NOT_OK(cache_->to_json(&cache_args));
    args["cache"] = cache_args;
  }
  *out_json = args;
  return Status::OK();
}

// Note: The following two functions are common among NonMappableSourceNode and
// should be promoted to its parent class. CSV by itself is a non-mappable
// dataset that does not support sampling. However, if a cache operator is
// injected at some other place higher in the tree, that cache can inherit this
// sampler from the leaf, providing sampling support from the caching layer.
// That is why we setup the sampler for a leaf node that does not use sampling.
Status AGNEWSNode::SetupSamplerForCache(std::shared_ptr<SamplerObj> *sampler) {
  bool shuffle_files =
      (shuffle_ == ShuffleMode::kGlobal || shuffle_ == ShuffleMode::kFiles);
  *sampler = SelectSampler(num_samples_, shuffle_files, num_shards_, shard_id_);
  return Status::OK();
}

// If a cache has been added into the ascendant tree over this AGNEWS node, then
// the cache will be executing a sampler for fetching the data.  As such, any
// options in the AGNEWS node need to be reset to its defaults so that this
// AGNEWS node will produce the full set of data into the cache.
Status AGNEWSNode::MakeSimpleProducer() {
  shard_id_ = 0;
  num_shards_ = 1;
  shuffle_ = ShuffleMode::kFalse;
  num_samples_ = 0;
  return Status::OK();
}
std::vector<std::string>
AGNEWSNode::WalkAllFiles(const std::string &usage,
                         const std::string &dataset_dir) {
  std::vector<std::string> agnews_files_list;
  const std::string train_prefix = "train.csv";
  const std::string test_prefix = "test.csv";

  if (usage == "train") {
    agnews_files_list.push_back(dataset_dir + train_prefix);
  } else if (usage == "test") {
    agnews_files_list.push_back(dataset_dir + test_prefix);
  } else if (usage == "all") {
    agnews_files_list.push_back(dataset_dir + train_prefix);
    agnews_files_list.push_back(dataset_dir + test_prefix);
  }
  return agnews_files_list;
}
}  // namespace dataset
}  // namespace mindspore
