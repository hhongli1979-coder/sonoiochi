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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_VCTK_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_VCTK_OP_H_

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/engine/datasetops/source/mappable_leaf_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/util/path.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
class VCTKOp : public MappableLeafOp {
 public:
  /// \brief Constructor.
  /// \param[in] dataset_dir Directory of VCTK dataset.
  /// \param[in] mic_id The mic_id of this audio, can be 'mic1' or 'mic2'.
  /// \param[in] extensions The extensions of this audio, can be '.flac'.
  /// \param[in] num_parallel_workers Number of workers in parallel.
  /// \param[in] queue_size Connector queue size.
  /// \param[in] data_schema Schema of dataset.
  /// \param[in] sampler Sampler tells VCTKOp what to read.
  VCTKOp(const std::string &dataset_dir, const std::string &mic_id, const std::string &extensions,
         int32_t num_parallel_workers, int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
         std::shared_ptr<SamplerRT> sampler);

  /// \brief Destructor.
  ~VCTKOp() = default;

  /// \brief A print method typically used for debugging.
  /// \param[in] out Out stream.
  /// \param[in] show_all Whether to show all information.
  void Print(std::ostream &out, bool show_all) const override;

  /// \brief Op name getter.
  std::string Name() const override { return "VCTKOp"; }

  /// \brief Initialize VCTKOp related var, calls the function to walk all files.
  /// \return Status The status code returned.
  Status PrepareData() override;

  /// \brief Function to count the number of samples in the VCTK dataset.
  /// \param[in] dataset_dir Directory of VCTK dataset.
  /// \param[in] mic_id The mic_id of this audio.
  /// \param[in] extensions The extensions of audio.
  /// \param[in] num_rows The actual dataset size.
  /// \return Status The status code returned.
  static Status CountTotalRows(const std::string &dataset_dir, const std::string &mic_id, const std::string &extensions,
                               int64_t *num_rows);

 private:
  /// \brief Load a tensor row according to a pair.
  /// \param[in] row_id Id of row need to load.
  /// \param[in] trow Audio & label read into this tensor row.
  /// \return Status The status code returned.
  Status LoadTensorRow(row_id_type row_id, TensorRow *trow) override;

  /// \brief Private function for computing the assignment of the column name map.
  /// \return Status The status code returned.
  Status ComputeColMap() override;

  std::string dataset_dir_;
  std::string mic_id_;
  std::string extensions_;
  std::vector<std::vector<std::string>> id_list_;  // speaker_id, utterance_id, transcript
  std::unique_ptr<DataSchema> data_schema_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_VCTK_OP_H_
