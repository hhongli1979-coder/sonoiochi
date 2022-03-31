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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SAMPLER_RANDOM_CLIP_SAMPLER_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SAMPLER_RANDOM_CLIP_SAMPLER_H_

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/engine/datasetops/source/video_clips.h"

namespace mindspore {
namespace dataset {
class RandomClipSamplerRT : public SamplerRT {
 public:
  // Constructor
  // @param std::shared_ptr<VideoClips> &video_clips - Video clips to be sampled
  // @param int64_t num_clips_per_video - The number of clips sampled equally spaced from each video to draw
  // @param int64_t samples_per_tensor - Num of Sampler Ids to fetch via 1 GetNextSample call
  RandomClipSamplerRT(const std::shared_ptr<VideoClips> &video_clips, int64_t num_clips_per_video,
                       int64_t samples_per_tensor = std::numeric_limits<int64_t>::max());

  // Destructor.
  ~RandomClipSamplerRT() = default;

  // Op calls this to get next Sample that contains all the sampleIds
  // @param TensorRow *out - TensorRow to be returned to StorageOp
  // @return Status The status code returned
  Status GetNextSample(TensorRow *out) override;

  // To init index list
  Status InitIndexList();

  // Meant to be called by base class or python
  Status InitSampler() override;

  // For next epoch of sampleIds
  // @return Status The status code returned
  Status ResetSampler() override;

  // Printer for debugging purposes
  // @param out - output stream to write to
  // @param show_all - bool to show detailed vs summary
  void SamplerPrint(std::ostream &out, bool show_all) const override;

  /// \brief Get the arguments of node
  /// \param[out] out_json JSON string of all attributes
  /// \return Status of the function
  Status to_json(nlohmann::json *out_json) override;

 private:
  uint32_t seed_;
  std::shared_ptr<VideoClips> video_clips_;
  int64_t num_clips_per_video_;
  std::vector<int64_t> shuffled_ids_;  // only used for NO REPLACEMENT
  int64_t next_id_;
  std::mt19937 rnd_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SAMPLER_RANDOM_CLIP_SAMPLER_H_