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
#include "minddata/dataset/engine/datasetops/source/vctk_op.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "minddata/dataset/audio/kernels/audio_utils.h"
#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/file_utils.h"

namespace mindspore {
namespace dataset {
VCTKOp::VCTKOp(const std::string &dataset_dir, const std::string &mic_id, const std::string &extensions,
               int32_t num_parallel_workers, int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
               std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_parallel_workers, queue_size, std::move(sampler)),
      dataset_dir_(dataset_dir),
      mic_id_(mic_id),
      extensions_(extensions),
      data_schema_(std::move(data_schema)) {}

Status VCTKOp::LoadTensorRow(row_id_type index, TensorRow *trow) {
  RETURN_UNEXPECTED_IF_NULL(trow);
  std::shared_ptr<Tensor> waveform;
  std::shared_ptr<Tensor> sample_rate_scalar;
  std::shared_ptr<Tensor> transcript_scalar;
  std::shared_ptr<Tensor> utterance_id_scalar;
  std::shared_ptr<Tensor> speaker_id_scalar;

  int32_t sample_rate = 0;
  std::vector<float> waveform_vec;
  std::string speaker_id = id_list_[index][0];
  std::string utterance_id = id_list_[index][1];
  std::string mic_id = mic_id_;
  std::string audio_name = speaker_id + "_" + utterance_id + "_" + mic_id + extensions_;
  std::string txt_name = speaker_id + "_" + utterance_id + ".txt";
  std::string transcript = id_list_[index][2];

  auto real_path = FileUtils::GetRealPath(dataset_dir_.data());
  if (!real_path.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, " << dataset_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, " + dataset_dir_ + " does not exist.");
  }
  Path root_folder(real_path.value());

  Path txt_path = root_folder / "VCTK-Corpus-0.92" / "txt" / speaker_id / txt_name;
  Path speaker_id_path(speaker_id);
  Path flac_file_path = root_folder / "VCTK-Corpus-0.92" / "wav48_silence_trimmed" / speaker_id_path / audio_name;
  RETURN_IF_NOT_OK(ReadFlacFile(flac_file_path.ToString(), &waveform_vec, &sample_rate));

  RETURN_IF_NOT_OK(Tensor::CreateFromVector(waveform_vec, &waveform));
  RETURN_IF_NOT_OK(waveform->ExpandDim(0));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(sample_rate, &sample_rate_scalar));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(transcript, &transcript_scalar));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(speaker_id, &speaker_id_scalar));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(utterance_id, &utterance_id_scalar));

  (*trow) = TensorRow(index, {waveform, sample_rate_scalar, transcript_scalar, speaker_id_scalar, utterance_id_scalar});
  trow->setPath({flac_file_path.ToString(), flac_file_path.ToString(), txt_path.ToString(), txt_path.ToString(),
                 txt_path.ToString()});
  return Status::OK();
}

Status VCTKOp::PrepareData() {
  auto real_path = FileUtils::GetRealPath(dataset_dir_.data());
  if (!real_path.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, " << dataset_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, " + dataset_dir_ + " does not exist.");
  }
  Path root_folder(real_path.value());

  std::string speaker_id;
  const std::string kExtension = ".txt";

  Path speaker_txt_dir = root_folder / "VCTK-Corpus-0.92" / "txt";
  std::shared_ptr<Path::DirIterator> dir_itr = Path::DirIterator::OpenDirectory(&speaker_txt_dir);
  if (!dir_itr) {
    RETURN_STATUS_UNEXPECTED("Invalid path, failed to open folder: " + speaker_txt_dir.ToString());
  }

  while (dir_itr->HasNext()) {
    Path sub_dir = dir_itr->Next();
    speaker_id = sub_dir.Basename();
    if (speaker_id == "p280" && mic_id_ == "mic2") {
      continue;
    }
    std::shared_ptr<Path::DirIterator> dir_itr_txt = Path::DirIterator::OpenDirectory(&sub_dir);
    if (!dir_itr_txt) {
      RETURN_STATUS_UNEXPECTED("Invalid path, failed to open folder: " + sub_dir.ToString());
    }
    while (dir_itr_txt->HasNext()) {
      Path utterance_file = dir_itr_txt->Next();
      std::string utterance_id;
      if (utterance_file.Extension() == kExtension) {
        std::string utterance_file_basename = utterance_file.Basename();
        int32_t posi = utterance_file_basename.find_last_of("_");
        int32_t posj = utterance_file_basename.find_last_of(".");
        utterance_id = utterance_file_basename.substr(posi + 1, posj - posi - 1);
        std::string audio_name = speaker_id + "_" + utterance_id + "_" + mic_id_ + extensions_;
        Path speaker_id_path(speaker_id);
        Path audio_dir = root_folder / "VCTK-Corpus-0.92" / "wav48_silence_trimmed" / speaker_id_path / audio_name;
        if (speaker_id == "p362" && !audio_dir.Exists()) {
          continue;
        }
        std::string transcript;
        std::ifstream infile(utterance_file.ToString());
        if (!infile) {
          RETURN_STATUS_UNEXPECTED("Invalid file, failed to open file: " + utterance_file.ToString());
        }
        getline(infile, transcript);
        id_list_.push_back({speaker_id, utterance_id, transcript});
      }
    }
  }
  std::sort(id_list_.begin(), id_list_.end());
  num_rows_ = id_list_.size();
  CHECK_FAIL_RETURN_UNEXPECTED(
    num_rows_ > 0,
    "Invalid data, no valid data matching the dataset API VCTKDataset. Please check file path or dataset API.");
  return Status::OK();
}

void VCTKOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info.
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op.
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info.
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows: " << num_rows_ << "\nVCTKOp directory: " << dataset_dir_;
  }
}

Status VCTKOp::CountTotalRows(const std::string &dataset_dir, const std::string &mic_id, const std::string &extensions,
                              int64_t *num_rows) {
  // the logic of counting the number of samples is copied from PrepareData()
  RETURN_UNEXPECTED_IF_NULL(num_rows);
  *num_rows = 0;
  const int64_t num_samples = 0;
  const int64_t start_index = 0;
  auto new_sampler = std::make_shared<SequentialSamplerRT>(start_index, num_samples);

  // build a new unique schema object
  auto new_schema = std::make_unique<DataSchema>();
  RETURN_IF_NOT_OK(
    new_schema->AddColumn(ColDescriptor("waveform", DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  TensorShape sample_rate_scalar = TensorShape::CreateScalar();
  TensorShape transcript_scalar = TensorShape::CreateScalar();
  TensorShape speaker_id_scalar = TensorShape::CreateScalar();
  TensorShape utterance_id_scalar = TensorShape::CreateScalar();

  RETURN_IF_NOT_OK(new_schema->AddColumn(
    ColDescriptor("sample_rate", DataType(DataType::DE_INT32), TensorImpl::kFlexible, 0, &sample_rate_scalar)));
  RETURN_IF_NOT_OK(new_schema->AddColumn(
    ColDescriptor("transcript", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &transcript_scalar)));
  RETURN_IF_NOT_OK(new_schema->AddColumn(
    ColDescriptor("speaker_id", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &speaker_id_scalar)));
  RETURN_IF_NOT_OK(new_schema->AddColumn(
    ColDescriptor("utterance_id", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &utterance_id_scalar)));

  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  int32_t num_workers = cfg->num_parallel_workers();
  int32_t op_connect_size = cfg->op_connector_size();
  std::shared_ptr<VCTKOp> op = std::make_shared<VCTKOp>(dataset_dir, mic_id, extensions, num_workers, op_connect_size,
                                                        std::move(new_schema), std::move(new_sampler));
  RETURN_IF_NOT_OK(op->PrepareData());
  *num_rows = static_cast<int64_t>(op->id_list_.size());
  return Status::OK();
}

Status VCTKOp::ComputeColMap() {
  if (column_name_id_map_.empty()) {
    for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->Column(i).Name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
