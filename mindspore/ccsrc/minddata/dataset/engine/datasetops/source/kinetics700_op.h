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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_KINETICS700_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_KINETICS700_OP_H_

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/engine/data_schema.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/engine/datasetops/source/mappable_leaf_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/engine/datasetops/source/video_clips.h"
#include "minddata/dataset/util/path.h"
#include "minddata/dataset/util/queue.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {
// Forward declares
template <typename T>
class Queue;

using Kinetics700LabelPair = std::pair<std::string, uint32_t>;

class Kinetics700Op : public MappableLeafOp {
 public:
  /// \brief Constructor
  /// \param[in] dataset_dir Dataset directory
  /// \param[in] frames_per_clip The frame number in clip
  /// \param[in] usage Part of dataset of Kinetics700, can be "train", "test", "valid" or "all" data.
  /// \param[in] step_between_clips The frame number between clips
  /// \param[in] frame_rate Resample frame rate
  /// \param[in] extensions File extension
  /// \param[in] num_workers The thread number for load video files
  /// \param[in] queue_size Connector queue size
  /// \param[in] data_schema The schema of the kinetics700 dataset
  /// \param[in] sampler Tells Kinetics700Op what to read
  Kinetics700Op(const std::string &dataset_dir, int32_t frames_per_clip, const std::string &usage,
                int32_t step_between_clips, int32_t frame_rate, const std::set<std::string> &extensions,
                int32_t num_workers, int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
                std::shared_ptr<SamplerRT> sampler);

  /// \brief Destructor
  ~Kinetics700Op() = default;

  /// \brief Method derived from RandomAccess Op, enable Sampler to get all ids for each class
  /// \param[out] cls_ids IDs for this class
  Status GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const override;

  /// \brief A print method typically used for debugging
  /// \param[in] out Out stream.
  /// \param[in] show_all Whether to show all information.
  void Print(std::ostream &out, bool show_all) const override;

  /// \brief Function to count the number of samples in the Kinetics700 dataset
  /// \param[out] count The actual dataset size and numSamples
  Status CountTotalRows(int64_t *count);

  /// \brief Op name getter
  std::string Name() const override { return "Kinetics700Op"; }

  /// \brief DatasetName name getter
  /// \param[in] upper Whether the first letter is capitalized
  virtual std::string DatasetName(bool upper = false) const { return upper ? "Kinetics700" : "kinetics 700"; }

 protected:
  /// \brief Load a tensor row according to a pair
  /// \param[in] row_id Id for this tensor row
  /// \param[out] row video & audio & label read into this tensor row
  Status LoadTensorRow(row_id_type row_id, TensorRow *row) override;

  /// \brief Called first when function is called
  Status PrepareData() override;

  /// \brief Private function for computing the assignment of the column name map
  Status ComputeColMap() override;

  /// \brief Traverse the dataset to generate video files and tag pairs
  Status MakeDataset();

  std::string dataset_dir_;
  std::string usage_;
  std::unique_ptr<DataSchema> data_schema_;
  std::shared_ptr<VideoClips> video_clips_;
  std::vector<Kinetics700LabelPair> samples_;
  std::vector<std::string> classes_;
  std::set<std::string> extensions_;
  int64_t sampler_ind_;
  int32_t frames_per_clip_;
  int32_t step_between_clips_;
  int32_t frame_rate_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_KINETICS700_OP_H_
