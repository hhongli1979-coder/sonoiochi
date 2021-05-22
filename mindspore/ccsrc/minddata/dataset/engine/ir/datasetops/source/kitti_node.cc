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
 * See the License for the specific language governing          permissions and
 * limitations under the License.
 */

#include "minddata/dataset/engine/ir/datasetops/source/kitti_node.h"

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "minddata/dataset/engine/datasetops/source/kitti_op.h"
#include "minddata/dataset/util/status.h"
namespace mindspore {
namespace dataset {

// Constructor for KITTINode
KITTINode::KITTINode(const std::string &dataset_dir, const std::string &usage, bool decode,
                     std::shared_ptr<SamplerObj> sampler, std::shared_ptr<DatasetCache> cache)
    : MappableSourceNode(std::move(cache)),
      dataset_dir_(dataset_dir),
      usage_(usage),
      decode_(decode),
      sampler_(sampler) {}

std::shared_ptr<DatasetNode> KITTINode::Copy() {
  std::shared_ptr<SamplerObj> sampler = (sampler_ == nullptr) ? nullptr : sampler_->SamplerCopy();
  auto node = std::make_shared<KITTINode>(dataset_dir_, usage_, decode_, sampler, cache_);
  return node;
}

void KITTINode::Print(std::ostream &out) const { out << Name(); }

Status KITTINode::ValidateParams() {
  RETURN_IF_NOT_OK(DatasetNode::ValidateParams());
  Path dir(dataset_dir_);

  RETURN_IF_NOT_OK(ValidateDatasetDirParam("KITTINode", dataset_dir_));

  RETURN_IF_NOT_OK(ValidateDatasetSampler("KITTINode", sampler_));

  if (usage_ != "train" && usage_ != "test" && usage_ != "validation") {
    std::string err_msg =
      "KITTINode: usage is invalid in KITTI dataset,only support \" train \" or \" test \" or \"validation\"";
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }

  Path imagesets_file = dir / "data_object_image_2" / +"training/image_2/000000.png";
  if (!imagesets_file.Exists()) {
    std::string err_msg = "KITTINode: Invalid usage: " + usage_ + ", file does not exist";
    MS_LOG(ERROR) << "KITTINode: Invalid usage: " << usage_ << ", file \"" << imagesets_file << "\" does not exist!";
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }

  return Status::OK();
}

// Function to build KITTINode
Status KITTINode::Build(std::vector<std::shared_ptr<DatasetOp>> *const node_ops) {
  auto schema = std::make_unique<DataSchema>();

  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnImage), DataType(DataType::DE_UINT8), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnLabel), DataType(DataType::DE_UINT64), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnTruncated), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnOccluded), DataType(DataType::DE_UINT64), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnAlpha), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnBbox), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnDimensions), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnLocation), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor(std::string(kColumnRotation_y), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  std::shared_ptr<SamplerRT> sampler_rt = nullptr;
  RETURN_IF_NOT_OK(sampler_->SamplerBuild(&sampler_rt));

  std::shared_ptr<KITTIOp> kitti_op;
  kitti_op = std::make_shared<KITTIOp>(usage_, dataset_dir_, num_workers_, connector_que_size_, decode_,
                                       std::move(schema), std::move(sampler_rt));
  kitti_op->set_total_repeats(GetTotalRepeats());
  kitti_op->set_num_repeats_per_epoch(GetNumRepeatsPerEpoch());
  node_ops->push_back(kitti_op);
  return Status::OK();
}

// Get the shard id of node
Status KITTINode::GetShardId(int32_t *shard_id) {
  *shard_id = sampler_->ShardId();

  return Status::OK();
}

// Get Dataset size
Status KITTINode::GetDatasetSize(const std::shared_ptr<DatasetSizeGetter> &size_getter, bool estimate,
                                 int64_t *dataset_size) {
  if (dataset_size_ > 0) {
    *dataset_size = dataset_size_;
    return Status::OK();
  }
  int64_t num_rows = 0, sample_size;
  RETURN_IF_NOT_OK(KITTIOp::CountTotalRows(dataset_dir_, usage_, &num_rows));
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

Status KITTINode::to_json(nlohmann::json *out_json) {
  nlohmann::json args, sampler_args;
  RETURN_IF_NOT_OK(sampler_->to_json(&sampler_args));
  args["sampler"] = sampler_args;
  args["num_parallel_workers"] = num_workers_;
  args["dataset_dir"] = dataset_dir_;
  args["usage"] = usage_;
  args["decode"] = decode_;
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
