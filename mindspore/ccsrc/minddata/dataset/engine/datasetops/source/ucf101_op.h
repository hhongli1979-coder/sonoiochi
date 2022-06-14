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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_UCF101_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_UCF101_OP_H_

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

using UCF101LabelPair = std::pair<std::string, uint32_t>;

class UCF101Op : public MappableLeafOp {
 public:
  /// \brief Constructor
  /// \param[in] dataset_dir Dataset directory
  /// \param[in] annotation_dir Annotation directory
  /// \param[in] frames_per_clip The frame number in clip
  /// \param[in] step_between_clips The frame number between clips
  /// \param[in] frame_rate Resample frame rate
  /// \param[in] fold Fold index
  /// \param[in] usage Usage of data
  /// \param[in] num_workers The thread number for load video files
  /// \param[in] queue_size Connector queue size
  /// \param[in] data_schema The schema of the UCF101 dataset
  /// \param[in] sampler Tells UCF101Op what to read
  UCF101Op(const std::string &dataset_dir, const std::string &annotation_dir, int32_t frames_per_clip,
           int32_t step_between_clips, int32_t frame_rate, int32_t fold, const std::string &usage, int32_t num_workers,
           int32_t queue_size, std::unique_ptr<DataSchema> data_schema, const std::shared_ptr<SamplerRT> &sampler);

  // Destructor.
  ~UCF101Op() = default;

  /// \brief Method derived from RandomAccess Op, enable Sampler to get all ids for each class
  /// \param[out] cls_ids IDs for this class
  Status GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const override;

  /// \brief A print method typically used for debugging
  /// \param[in] out Out stream.
  /// \param[in] show_all Whether to show all information.
  void Print(std::ostream &out, bool show_all) const override;

  // \brief Function to count the number of samples in the UCF101 dataset
  /// \param[out] count The actual dataset size and numSamples
  Status CountTotalRows(int64_t *count);

  /// \brief Op name getter
  std::string Name() const override { return "UCF101Op"; }

  /// \brief Prepare Video Samples name
  /// \param[in] real_data_directory Realpath of data dir
  /// \param[in] real_annotation_directory Realpath of annotation dir
  /// \param[in] annotation_file Name of annotation file
  /// \return Status The status code returned
  Status PrepareVideoSamples(const std::string &real_directory, const std::string &real_annotation_directory,
                             const std::string &annotation_file);

  /// \brief Gets the class indexing
  /// \param[in] real_annotation_directory Realpath of annotation dir
  /// \return Status The status code returned
  Status GetClassIdsReplace(const std::string &real_annotation_directory);

  // DatasetName name getter
  /// \param[in] upper Needs to be capitalized or not
  // \return DatasetName of the current Op
  virtual std::string DatasetName(bool upper = false) const { return upper ? "UCF101" : "ucf101"; }

 protected:
  /// \brief Load a tensor row according to a pair
  /// \param[in] row_id Id for this tensor row
  /// \param[in] row Image and label read into this tensor row
  /// \return Status The status code returned
  Status LoadTensorRow(row_id_type row_id, TensorRow *row) override;

  /// \brief All ucf101 dataset files
  /// \return Status The status code returned
  Status PrepareData() override;

  /// \brief Private function for computing the assignment of the column name map.
  /// \return Status The status code returned
  Status ComputeColMap() override;

  std::string dataset_dir_;
  std::string annotation_dir_;
  int32_t frames_per_clip_;
  int32_t step_between_clips_;
  int32_t frame_rate_;
  int32_t fold_;
  std::string usage_;
  std::unique_ptr<DataSchema> data_schema_;
  std::shared_ptr<VideoClips> video_clips_;
  std::vector<UCF101LabelPair> samples_;
  std::vector<std::string> classes_;
  int64_t sampler_ind_;

  std::vector<std::pair<std::string, std::vector<int32_t>>> label_index_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_UCF101_OP_H_
