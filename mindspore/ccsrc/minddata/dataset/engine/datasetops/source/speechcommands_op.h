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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SPEECHCOMMANDS_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SPEECHCOMMANDS_OP_H_

#include <memory>
#include <string>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include "minddata/dataset/core/tensor.h"

#include "minddata/dataset/engine/data_schema.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/engine/datasetops/source/mappable_leaf_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/util/services.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {
class SpeechCommandsOp : public MappableLeafOp {
 public:
  struct WavHeader {
    int8_t RIFF[4] = {0};
    int32_t ChunkSize = 0;
    int8_t WAVE[4] = {0};
    int8_t FMT[4] = {0};
    int32_t Subchunk1Size = 0;
    int16_t AudioFormat = 0;
    int16_t NumOfChan = 0;
    int32_t SampleRate = 0;
    int32_t bytesPerSec = 0;
    int16_t blockAlign = 0;
    int16_t bitsPerSample = 0;
    int8_t Subchunk2ID[4] = {0};
    int32_t Subchunk2Size;
    WavHeader() {}
  };

  /// Constructor
  /// @param std::string - dataset_dir - directory of SpeechCommands dataset
  /// @param std::string - usage - directory of SpeechCommands dataset
  /// @param uint32_t - num_workers - Num of workers reading audios in parallel
  /// @param uint32_t - queue_size - connector queue size
  /// @param std::unique_ptr<DataSchema> - data_schema - data schema of ljspeech dataset
  /// @param std::unique_ptr<Sampler> - sampler - sampler tells LJSpeechOp what to read
  SpeechCommandsOp(const std::string &dataset_dir, const std::string &usage, int32_t num_workers, int32_t queue_size,
                   std::unique_ptr<DataSchema> data_schema, std::shared_ptr<SamplerRT> sampler);

  /// Destructor.
  ~SpeechCommandsOp() override = default;

  /// A print method typically used for debugging
  /// @param out
  /// @param show_all
  void Print(std::ostream &out, bool show_all) const override;

  /// Function to count the number of samples in the LJSpeech dataset
  /// @param path path to the LJSPEECH directory
  /// @param num_rows output arg that will hold the actual dataset size
  /// @return Status
  static Status CountTotalRows(const std::string &path, int64_t *num_rows);

  /// Op name getter
  /// @return Name of the current Op
  std::string Name() const override { return "SpeechCommandsOp"; }

 private:
  /// Load a tensor row
  /// @param uint64_t index - index need to load
  /// @param TensorRow row - waveform & sample_rate & label & speaker_id & utterance_id
  /// read into this tensor row
  /// @return Status The status code returned
  Status LoadTensorRow(row_id_type row_id, TensorRow *trow) override;

  /// Called first when function is called
  /// @return Status
  Status LaunchThreadsAndInitOp() override;

  /// Get and return a string vector containing selected filenames by usage
  /// @return Status
  Status WalkAllFiles();

  /// Scan the whole directory and get all the wave filenames
  /// @return Status
  Status PrescanMasterEntry();

  /// Get an audio data from a wav file and store into a vector
  /// @return Status
  Status ReadWaveFile(const std::string &fname, std::vector<float> *waveform_vec, int32_t *sample_rate);

  /// Get detail info of wave filename by regex
  /// @return Status
  Status GetFileInfo(std::string filename, std::string *label, std::string *speaker_id, int32_t *utterance_id);

  Status ComputeColMap() override;

  std::string dataset_dir_;
  std::string usage_;  // can only be "test", "train", "valid" or "all"(default)
  std::unique_ptr<DataSchema> data_schema_;
  std::set<std::string> all_wave_files;
  std::set<std::string> background_files;  // set for all _background_ files
  std::vector<std::string> selected_files_vec;
  int64_t dirname_offset_;
  const std::string kExtension = ".wav";
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_SPEECHCOMMANDS_OP_H_
