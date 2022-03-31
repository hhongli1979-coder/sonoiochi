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
#include "minddata/dataset/engine/datasetops/source/sampler/random_clip_sampler.h"

#include <limits>
#include <memory>

#include "minddata/dataset/util/random.h"

namespace mindspore {
namespace dataset {
RandomClipSamplerRT::RandomClipSamplerRT(const std::shared_ptr<VideoClips> &video_clips, int64_t num_clips_per_video,
                                           int64_t samples_per_tensor)
    : SamplerRT(video_clips->clips.size() * num_clips_per_video, samples_per_tensor),
      seed_(GetSeed()),
      video_clips_(video_clips),
      num_clips_per_video_(num_clips_per_video),
      next_id_(0) {}

Status RandomClipSamplerRT::GetNextSample(TensorRow *out) {
  RETURN_UNEXPECTED_IF_NULL(out);
  if (next_id_ > num_samples_) {
    RETURN_STATUS_UNEXPECTED(
      "[Internal ERROR] Sampler index must be less than or equal to num_samples (total rows in dataset), but got "
      "next_id: " +
      std::to_string(next_id_) + ", num_samples: " + std::to_string(num_samples_));
  } else if (next_id_ == num_samples_) {
    (*out) = TensorRow(TensorRow::kFlagEOE);
  } else {
    if (HasChildSampler()) {
      RETURN_IF_NOT_OK(child_[0]->GetNextSample(&child_ids_));
    }

    std::shared_ptr<Tensor> sampleIds;
    int64_t last_id = std::min(samples_per_tensor_ + next_id_, num_samples_);
    RETURN_IF_NOT_OK(CreateSamplerTensor(&sampleIds, last_id - next_id_));
    auto id_ptr = sampleIds->begin<int64_t>();

    for (int64_t i = 0; i < (last_id - next_id_); i++) {
      int64_t sampled_id = 0;
      sampled_id = shuffled_ids_[static_cast<size_t>(i + next_id_)];

      if (HasChildSampler()) {
        RETURN_IF_NOT_OK(GetAssociatedChildId(&sampled_id, sampled_id));
      }

      *(id_ptr + static_cast<ptrdiff_t>(i)) = sampled_id;
    }
    next_id_ = last_id;
    (*out) = {sampleIds};
  }
  return Status::OK();
}

Status RandomClipSamplerRT::InitIndexList() {
  next_id_ = 0;
  rnd_.seed(seed_);
  auto clips = video_clips_->clips;
  std::vector<int64_t> idxs;
  int64_t offset = 0;
  for (auto iter_c = clips.cbegin(); iter_c != clips.cend(); iter_c++) {
    int64_t length = (*iter_c)->shape()[0];
    if (length == 0) {
      continue;
    }
    int64_t num_clips_per_video = std::min(num_clips_per_video_, length);
    std::vector<int64_t> sampled;
    for (int64_t n = 0; n < length; n++) {
      int64_t ind = n + offset;
      sampled.push_back(ind);
    }
    std::shuffle(sampled.begin(),sampled.end(),rnd_);
    std::vector<int64_t>::const_iterator start = sampled.begin();
    std::vector<int64_t>::const_iterator end = sampled.begin() + num_clips_per_video;
    std::vector<int64_t> sample_truncated(start, end);

    offset += length;
    idxs.insert(idxs.end(), sample_truncated.begin(), sample_truncated.end());
  }
  shuffled_ids_.assign(idxs.begin(), idxs.end());
  return Status::OK();
}

Status RandomClipSamplerRT::InitSampler() {
  if (is_initialized) {
    return Status::OK();
  }
  // Special value 0 for num_clips_per_video means that the user wants to sample the entire clip of each video.
  // We first set it to max value, then adjust it according to the length of each clip in the later code.
  if (num_clips_per_video_ == 0) {
    num_clips_per_video_ = std::numeric_limits<int64_t>::max();
  }
  CHECK_FAIL_RETURN_UNEXPECTED(
    num_clips_per_video_ > 0 && num_rows_ > 0,
    "Invalid parameter, num_clips_per_video and num_rows must be greater than 0, but got num_clips_per_video: " +
      std::to_string(num_clips_per_video_) + ", num_rows: " + std::to_string(num_rows_));
  RETURN_IF_NOT_OK(InitIndexList());
  num_samples_ = shuffled_ids_.size();
  samples_per_tensor_ = samples_per_tensor_ > num_samples_ ? num_samples_ : samples_per_tensor_;
  is_initialized = true;
  return Status::OK();
}

Status RandomClipSamplerRT::ResetSampler() {
  RETURN_IF_NOT_OK(InitIndexList());
  if (HasChildSampler()) {
    RETURN_IF_NOT_OK(child_[0]->ResetSampler());
  }

  return Status::OK();
}

void RandomClipSamplerRT::SamplerPrint(std::ostream &out, bool show_all) const {
  out << "\nSampler: RandomClipSampler";
  if (show_all) {
    // Call the super class for displaying any common detailed info
    SamplerRT::SamplerPrint(out, show_all);
    // Then add our own info if any
    out << "\nNumber of clips for per video: " << num_clips_per_video_;
  }
}

Status RandomClipSamplerRT::to_json(nlohmann::json *out_json) {
  nlohmann::json args;
  RETURN_IF_NOT_OK(SamplerRT::to_json(&args));
  args["sampler_name"] = "RandomClipSampler";
  args["num_clips_per_video"] = num_clips_per_video_;
  *out_json = args;
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore