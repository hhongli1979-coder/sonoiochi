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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_COMMON_VOICE_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_COMMON_VOICE_OP_H_

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/engine/data_schema.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/engine/datasetops/source/mappable_leaf_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/util/path.h"
#include "minddata/dataset/util/queue.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {
struct AudioLabelNode {
  std::string client_id;
  std::string path;
  std::string sentence;
  std::string up_votes;
  std::string down_votes;
  std::string age;
  std::string gender;
  std::string accent;
  std::string label_path;
};

class CommonVoiceOp : public MappableLeafOp {
 public:
  /// \brief Constructor.
  /// \param[in] dataset_dir Dir directory of CommonVoice.
  /// \param[in] usage Part of this dataset, can be "train", "test", "dev",
  ///     "invalidated", "validated", "other" or "all".
  /// \param[in] num_workers Number of workers reading audios in parallel.
  /// \param[in] queue_size Connector queue size.
  /// \param[in] data_schema The schema of the CommonVoice dataset.
  /// \param[in] sampler Sampler tells CommonVoiceOp what to read.
  CommonVoiceOp(const std::string &dataset_dir, const std::string &usage, int32_t num_workers, int32_t queue_size,
                std::unique_ptr<DataSchema> data_schema, std::shared_ptr<SamplerRT> sampler);

  /// \brief Destructor.
  ~CommonVoiceOp() = default;

  /// \brief A print method typically used for debugging.
  /// \param[out] out Output stream.
  /// \param[in] show_all Whether to show all information.
  void Print(std::ostream &out, bool show_all) const override;

  /// \brief Function to count the number of samples in the CommonVoice dataset.
  /// \param[in] dir Path to the CommonVoice directory.
  /// \param[in] usage Select the data set section.
  /// \param[out] count Output arg that will hold the minimum of the actual dataset size and numSamples.
  /// \return Status The status code returned.
  static Status CountTotalRows(const std::string &dir, const std::string &usage, int64_t *count);

  /// \brief Op name getter.
  /// \return Name of the current Op.
  std::string Name() const override { return "CommonVoiceOp"; }

 private:
  /// \brief Load a tensor row according to a pair.
  /// \param[in] row_id Id for this tensor row.
  /// \param[in] row Audio & label read into this tensor row.
  /// \return Status The status code returned.
  Status LoadTensorRow(row_id_type row_id, TensorRow *row) override;

  /// \brief Read all label files.
  /// \param[in] label_file_path Path to the label file.
  /// \return Status The status code returned.
  Status GetLabels(const std::string &label_file_path);

  /// \brief Prepare all data in the directory.
  /// \return Status The status code returned.
  Status PrepareData() override;

  /// \brief Private function for computing the assignment of the column name map.
  /// \return Status The status code returned.
  Status ComputeColMap() override;

  std::string usage_;
  std::string dataset_dir_;
  std::string real_path_;
  std::unique_ptr<DataSchema> data_schema_;
  std::vector<AudioLabelNode> audio_label_tuples_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_COMMON_VOICE_OP_H_
