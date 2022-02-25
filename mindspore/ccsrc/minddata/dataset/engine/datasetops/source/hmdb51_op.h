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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_HMDB51_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_HMDB51_OP_H_

#include <algorithm>
#include <any>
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
// Forward declares.
template <typename T>
class Queue;

using HMDB51LabelPair = std::pair<std::string, uint32_t>;

class HMDB51Op : public MappableLeafOp {
 public:
  /// \brief Constructor.
  /// \param[in] string dataset_dir - Dataset directory of the HMDB51 Dataset.
  /// \param[in] string annotation_dir - Path to the folder containing the split files.
  /// \param[in] int32_t frames_per_clip - Number of frames in a clip.
  /// \param[in] int32_t step_between_clips - Number of frames between each clip.
  /// \param[in] int32_t frame_rate - Resample frame rate.
  /// \param[in] int32_t fold - Which fold to use. Should be between 1 and 3.
  /// \param[in] string usage - Specify the "train", "test" part or "all" parts of dataset.
  /// \param[in] int32_t num_parallel_workers - Amount of parallel workers used in dataset loading.
  /// \param[in] int32_t queue_size - Connector queue size.
  /// \param[in] unique_ptr<DataSchema> data_schema - Pointer to the schema of the HMDB51 dataset.
  /// \param[in] shared_ptr<SamplerRT> sampler - Pointer to the sampler which tells HMDB51 what to read.
  HMDB51Op(const std::string &dataset_dir, const std::string &annotation_dir, int32_t frames_per_clip,
           int32_t step_between_clips, int32_t frame_rate, int32_t fold, const std::string &usage,
           int32_t num_parallel_workers, int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
           std::shared_ptr<SamplerRT> sampler);

  /// \brief Destructor.
  ~HMDB51Op() = default;

  /// \brief Method derived from RandomAccess Op, enable Sampler to get all ids for each class.
  /// \param[out] map cls_ids - Pointer to key label, val all ids for this class.
  /// \return Status - The status code returned.
  Status GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const override;

  /// \brief A print method typically used for debugging.
  /// \param[in] ostream out - Stream to print.
  /// \param[in] bool show_all - Show all information if true.
  void Print(std::ostream &out, bool show_all) const override;

  /// \brief Function to count the number of samples in the HMDB51 dataset.
  /// \param[out] count - Output arg that will hold the minimum of the actual dataset size and numSamples.
  /// \return Status - The status code returned.
  Status CountTotalRows(int64_t *count);

  /// \brief Op name getter.
  /// \return string - Name of the current Op.
  std::string Name() const override { return "HMDB51Op"; }

  /// \brief DatasetName name getter.
  /// \param[in] upper Weather to return the uppercase name.
  /// \return string - DatasetName of the current Op.
  virtual std::string DatasetName(bool upper = false) const { return upper ? "HMDB51" : "hmdb51"; }

 protected:
  /// \brief Load a tensor row according to a pair.
  /// \param[in] row_id_type row_id - id for this tensor row.
  /// \param[out] TensorRow* row - image & label read into this tensor row.
  /// \return Status - The status code returned.
  Status LoadTensorRow(row_id_type row_id, TensorRow *row) override;

  /// \brief Parse all HMDB51 dataset files.
  /// \return Status - The status code returned.
  Status PrepareData() override;

  /// \brief Private function for computing the assignment of the column name map.
  /// \return Status - The status code returned.
  Status ComputeColMap() override;

  /// \brief Private function to traverse the dataset, then generate video files and tag pairs.
  /// \param[in] set extensions - Video file extensions set.
  /// \return Status - The status code returned.
  Status MakeDataset(const std::set<std::string> &extensions);

  /// \brief Private function to select part of the video files according to input fold and usage.
  /// \param[in] vector video_paths - Directories vector to HMDB51 video files.
  /// \return Status - The status code returned.
  Status SelectFold(const std::vector<std::string> &video_paths);

  /// \brief Private function to trim spaces from front and back of the input HMDB51 annotation string.
  /// \param[in] string line - String to be trimmed.
  /// \return string - Trimmed string.
  std::string Trim(const std::string &line);

  /// \brief Private function to parse one line read from HMDB annotation file.
  /// \param[in] string line - String to be parsed.
  /// \param[out] std::shared_ptr<std::string>* video_filename - pointer to a shared pointer to video filename string.
  /// \param[out] int32_t* tag - pointer to video tag.
  Status ReadLine(const std::string &input_line, std::shared_ptr<std::string> *video_filename, int32_t *tag);

  std::unique_ptr<DataSchema> data_schema_;
  std::vector<HMDB51LabelPair> samples_;
  int64_t sampler_ind_;
  std::shared_ptr<VideoClips> video_clips_;
  std::vector<int64_t> indices_;
  std::vector<std::string> classes_;

  // Store construction parameter for PrepareData.
  const std::string &dataset_dir_;
  const std::string &annotation_dir_;
  int32_t frames_per_clip_;
  int32_t step_between_clips_;
  int32_t frame_rate_;
  int32_t fold_;
  const std::string &usage_;
  int32_t num_parallel_workers_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_HMDB51_OP_H_
