/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/ir/datasetops/source/ucf101_node.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/engine/datasetops/source/ucf101_op.h"
#ifndef ENABLE_ANDROID
#include "minddata/dataset/engine/serdes.h"
#endif
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
UCF101Node::UCF101Node(const std::string &dataset_dir, const std::string &annotation_dir, int32_t frames_per_clip,
                       int32_t step_between_clips, int32_t frame_rate, int32_t fold, const std::string &usage,
                       const std::shared_ptr<SamplerObj> &sampler, const std::shared_ptr<DatasetCache> &cache = nullptr)
    : MappableSourceNode(std::move(cache)),
      dataset_dir_(dataset_dir),
      annotation_dir_(annotation_dir),
      frames_per_clip_(frames_per_clip),
      step_between_clips_(step_between_clips),
      frame_rate_(frame_rate),
      fold_(fold),
      usage_(usage),
      sampler_(sampler) {}

std::shared_ptr<DatasetNode> UCF101Node::Copy() {
  std::shared_ptr<SamplerObj> sampler = (sampler_ == nullptr) ? nullptr : sampler_->SamplerCopy();
  auto node = std::make_shared<UCF101Node>(dataset_dir_, annotation_dir_, frames_per_clip_, step_between_clips_,
                                           frame_rate_, fold_, usage_, sampler, cache_);
  return node;
}

void UCF101Node::Print(std::ostream &out) const { out << Name(); }

Status UCF101Node::ValidateParams() {
  RETURN_IF_NOT_OK(DatasetNode::ValidateParams());
  RETURN_IF_NOT_OK(ValidateDatasetDirParam("UCF101Dataset", dataset_dir_));
  RETURN_IF_NOT_OK(ValidateDatasetDirParam("UCF101Dataset", annotation_dir_));
  RETURN_IF_NOT_OK(ValidateScalar("UCF101Dataset", "frames_per_clip", frames_per_clip_, {0}, true));
  RETURN_IF_NOT_OK(ValidateScalar("UCF101Dataset", "step_between_clips", step_between_clips_, {0}, true));
  RETURN_IF_NOT_OK(ValidateScalar("UCF101Dataset", "frame_rate", frame_rate_, {0}, false));
  RETURN_IF_NOT_OK(ValidateScalar("UCF101Dataset", "fold", fold_, {1, 3}));
  RETURN_IF_NOT_OK(ValidateStringValue("UCF101Dataset", usage_, {"test", "train", "all"}));
  RETURN_IF_NOT_OK(ValidateDatasetSampler("UCF101Dataset", sampler_));
  return Status::OK();
}

Status UCF101Node::Build(std::vector<std::shared_ptr<DatasetOp>> *const node_ops) {
  // Do internal Schema generation.
  auto schema = std::make_unique<DataSchema>();
  RETURN_IF_NOT_OK(schema->AddColumn(ColDescriptor("video", DataType(DataType::DE_UINT8), TensorImpl::kCv, 1)));
  RETURN_IF_NOT_OK(schema->AddColumn(ColDescriptor("audio", DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  TensorShape scalar = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(
    schema->AddColumn(ColDescriptor("label", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar)));
  std::shared_ptr<SamplerRT> sampler_rt = nullptr;
  RETURN_IF_NOT_OK(sampler_->SamplerBuild(&sampler_rt));
  auto op =
    std::make_shared<UCF101Op>(dataset_dir_, annotation_dir_, frames_per_clip_, step_between_clips_, frame_rate_, fold_,
                               usage_, num_workers_, connector_que_size_, std::move(schema), std::move(sampler_rt));
  op->SetTotalRepeats(GetTotalRepeats());
  op->SetNumRepeatsPerEpoch(GetNumRepeatsPerEpoch());
  node_ops->push_back(op);

  return Status::OK();
}

// Get the shard id of node
Status UCF101Node::GetShardId(int32_t *const shard_id) {
  *shard_id = sampler_->ShardId();

  return Status::OK();
}

// Get Dataset size
Status UCF101Node::GetDatasetSize(const std::shared_ptr<DatasetSizeGetter> &size_getter, bool estimate,
                                  int64_t *dataset_size) {
  if (dataset_size_ > 0) {
    *dataset_size = dataset_size_;
    return Status::OK();
  }
  int64_t num_rows = 0, sample_size;
  std::vector<std::shared_ptr<DatasetOp>> ops;
  RETURN_IF_NOT_OK(Build(&ops));
  CHECK_FAIL_RETURN_UNEXPECTED(!ops.empty(), "Unable to build UCF101Op.");
  auto op = std::dynamic_pointer_cast<UCF101Op>(ops.front());
  RETURN_IF_NOT_OK(op->CountTotalRows(&num_rows));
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

Status UCF101Node::to_json(nlohmann::json *out_json) {
  nlohmann::json args, sampler_args;
  RETURN_IF_NOT_OK(sampler_->to_json(&sampler_args));

  args["dataset_dir"] = dataset_dir_;
  args["annotation_dir"] = annotation_dir_;
  args["frames_per_clip"] = frames_per_clip_;
  args["step_between_clips"] = step_between_clips_;
  args["frame_rate"] = frame_rate_;
  args["fold"] = fold_;
  args["usage"] = usage_;
  args["sampler"] = sampler_args;
  args["num_parallel_workers"] = num_workers_;
  if (cache_ != nullptr) {
    nlohmann::json cache_args;
    RETURN_IF_NOT_OK(cache_->to_json(&cache_args));
    args["cache"] = cache_args;
  }
  *out_json = args;
  return Status::OK();
}

#ifndef ENABLE_ANDROID
Status UCF101Node::from_json(nlohmann::json json_obj, std::shared_ptr<DatasetNode> *ds) {
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "dataset_dir", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "annotation_dir", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "frames_per_clip", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "step_between_clips", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "frame_rate", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "fold", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "usage", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "sampler", kUCF101Node));
  RETURN_IF_NOT_OK(ValidateParamInJson(json_obj, "num_parallel_workers", kUCF101Node));

  std::string dataset_dir = json_obj["dataset_dir"];
  std::string annotation_dir = json_obj["annotation_dir"];
  int32_t frames_per_clip = json_obj["frames_per_clip"];
  int32_t step_between_clips = json_obj["step_between_clips"];
  int32_t frame_rate = json_obj["frame_rate"];
  int32_t fold = json_obj["fold"];
  std::string usage = json_obj["usage"];
  std::shared_ptr<SamplerObj> sampler;
  RETURN_IF_NOT_OK(Serdes::ConstructSampler(json_obj["sampler"], &sampler));
  int32_t num_parallel_workers = json_obj["num_parallel_workers"];
  std::shared_ptr<DatasetCache> cache = nullptr;
  RETURN_IF_NOT_OK(DatasetCache::from_json(json_obj, &cache));
  *ds = std::make_shared<UCF101Node>(dataset_dir, annotation_dir, frames_per_clip, step_between_clips, frame_rate, fold,
                                     usage, sampler, cache);
  (*ds)->SetNumWorkers(num_parallel_workers);
  return Status::OK();
}
#endif
}  // namespace dataset
}  // namespace mindspore
