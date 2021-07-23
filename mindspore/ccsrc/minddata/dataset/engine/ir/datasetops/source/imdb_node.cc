/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/ir/datasetops/source/imdb_node.h"

#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/engine/datasetops/source/imdb_op.h"
#include "minddata/dataset/util/status.h"
namespace mindspore {
namespace dataset {

ImdbNode::ImdbNode(std::string dataset_dir, std::string usage,
                   std::shared_ptr<SamplerObj> sampler, bool recursive,
                   std::set<std::string> extensions,
                   std::map<std::string, int32_t> class_indexing,
                   std::shared_ptr<DatasetCache> cache = nullptr)
    : MappableSourceNode(std::move(cache)),
      dataset_dir_(dataset_dir),
      usage_(usage),
      sampler_(sampler),
      recursive_(recursive),
      class_indexing_(class_indexing),
      exts_(extensions) {
  if (usage == "all") {
    usage_list_.push_back("train");
    usage_list_.push_back("test");
  } else {
    usage_list_.push_back(usage);
  }
}

std::shared_ptr<DatasetNode> ImdbNode::Copy() {
  std::shared_ptr<SamplerObj> sampler =
      (sampler_ == nullptr) ? nullptr : sampler_->SamplerCopy();
  auto node =
      std::make_shared<ImdbNode>(dataset_dir_, usage_, sampler, recursive_,
                                 exts_, class_indexing_, cache_);
  return node;
}

void ImdbNode::Print(std::ostream &out) const {
  for (size_t ind = 0; ind < usage_list_.size(); ind++)
    out << (Name() + "(path:" + dataset_dir_ + "/" + usage_list_[ind] +
            ",...)");
}

Status ImdbNode::ValidateParams() {
  RETURN_IF_NOT_OK(DatasetNode::ValidateParams());

  RETURN_IF_NOT_OK(
      ValidateStringValue("ImdbNode", usage_, {"train", "test", "all"}));
  for (size_t ind = 0; ind < usage_list_.size(); ind++)
    RETURN_IF_NOT_OK(ValidateDatasetDirParam(
        "ImdbNode", dataset_dir_ + "/" + usage_list_[ind]));

  RETURN_IF_NOT_OK(ValidateDatasetSampler("ImdbNode", sampler_));

  return Status::OK();
}

Status ImdbNode::Build(
    std::vector<std::shared_ptr<DatasetOp>> *const node_ops) {
  // Do internal Schema generation.
  // This arg is exist in ImdbOp, but not externalized (in Python API).
  std::unique_ptr<DataSchema> schema = std::make_unique<DataSchema>();
  TensorShape scalar = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(ColDescriptor(
      "text", DataType(DataType::DE_UINT8), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(
      schema->AddColumn(ColDescriptor("label", DataType(DataType::DE_INT32),
                                      TensorImpl::kFlexible, 0, &scalar)));
  std::shared_ptr<SamplerRT> sampler_rt = nullptr;
  RETURN_IF_NOT_OK(sampler_->SamplerBuild(&sampler_rt));

  auto op = std::make_shared<ImdbOp>(
      num_workers_, dataset_dir_, usage_, connector_que_size_, recursive_,
      exts_, class_indexing_, std::move(schema), std::move(sampler_rt));
  op->set_total_repeats(GetTotalRepeats());
  op->set_num_repeats_per_epoch(GetNumRepeatsPerEpoch());
  node_ops->push_back(op);

  return Status::OK();
}

// Get the shard id of node
Status ImdbNode::GetShardId(int32_t *shard_id) {
  *shard_id = sampler_->ShardId();

  return Status::OK();
}

// Get Dataset size
Status ImdbNode::GetDatasetSize(
    const std::shared_ptr<DatasetSizeGetter> &size_getter, bool estimate,
    int64_t *dataset_size) {
  if (dataset_size_ > 0) {
    *dataset_size = dataset_size_;
    return Status::OK();
  }
  int64_t sample_size, num_rows = nullptr;
  for (size_t ind = 0; ind < usage_list_.size(); ind++)
    RETURN_IF_NOT_OK(ImdbOp::CountRowsAndClasses(
        dataset_dir_, usage_list_[ind], exts_, &num_rows, nullptr, {}));
  std::shared_ptr<SamplerRT> sampler_rt = nullptr;
  RETURN_IF_NOT_OK(sampler_->SamplerBuild(&sampler_rt));
  sample_size = sampler_rt->CalculateNumSamples(num_rows);
  if (sample_size == -1) {
    RETURN_IF_NOT_OK(size_getter->DryRun(shared_from_this(), &sample_size));
  }
  *dataset_size = sample_size;
  dataset_size_ = *dataset_size;
  return Status::OK();
}

Status ImdbNode::to_json(nlohmann::json *out_json) {
  nlohmann::json args, sampler_args;
  RETURN_IF_NOT_OK(sampler_->to_json(&sampler_args));
  args["sampler"] = sampler_args;
  args["num_parallel_workers"] = num_workers_;
  args["dataset_dir"] = dataset_dir_;
  args["usage"] = usage_;
  args["usage_list_"] = usage_list_;
  args["extensions"] = exts_;
  args["class_indexing"] = class_indexing_;
  if (cache_ != nullptr) {
    nlohmann::json cache_args;
    RETURN_IF_NOT_OK(cache_->to_json(&cache_args));
    args["cache"] = cache_args;
  }
  *out_json = args;
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
