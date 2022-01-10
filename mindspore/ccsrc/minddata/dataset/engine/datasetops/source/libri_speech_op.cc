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
#include "minddata/dataset/engine/datasetops/source/libri_speech_op.h"

#include <fstream>
#include <iomanip>
#include <set>

#include "minddata/dataset/audio/kernels/audio_utils.h"
#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/file_utils.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace dataset {
const std::vector<std::string> usage_list = {"dev-clean",       "dev-other",       "test-clean",     "test-other",
                                             "train-clean-100", "train-clean-360", "train-other-500"};

LibriSpeechOp::LibriSpeechOp(const std::string &dataset_dir, const std::string &usage, int32_t num_workers,
                             int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
                             std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
      dataset_dir_(dataset_dir),
      usage_(usage),
      data_schema_(std::move(data_schema)) {}

Status LibriSpeechOp::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  RETURN_UNEXPECTED_IF_NULL(trow);
  FlacLabelNode audio_tuple = audio_label_tuples_[row_id];
  std::shared_ptr<Tensor> waveform, rate, utterance, speaker_id, chapter_id, utterance_id;
  int32_t sample_rate = 0;
  std::vector<float> waveform_vec;
  Path dir(real_path_);
  std::string audio_file_suffix = ".flac";
  std::string file_name = audio_tuple.serial_number + audio_file_suffix;
  Path flac_file_path = dir / audio_tuple.usage / std::to_string(audio_tuple.speaker_id) /
                        std::to_string(audio_tuple.chapter_id) / file_name;
  RETURN_IF_NOT_OK(ReadFlacFile(flac_file_path.ToString(), &waveform_vec, &sample_rate));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(waveform_vec, &waveform));
  RETURN_IF_NOT_OK(waveform->ExpandDim(0));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(static_cast<uint32_t>(sample_rate), &rate));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.utterance, &utterance));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.speaker_id, &speaker_id));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.chapter_id, &chapter_id));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.utterance_id, &utterance_id));
  (*trow) = TensorRow(row_id, {std::move(waveform), std::move(rate), std::move(utterance), std::move(speaker_id),
                               std::move(chapter_id), std::move(utterance_id)});
  std::string label_path = audio_tuple.label_path;
  trow->setPath({flac_file_path.ToString(), flac_file_path.ToString(), label_path, label_path, label_path, label_path});
  return Status::OK();
}

void LibriSpeechOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    ParallelOp::Print(out, show_all);
    out << "\n";
  } else {
    ParallelOp::Print(out, show_all);
    out << "\nNumber of rows: " << num_rows_ << "\nLibriSpeech directory: " << dataset_dir_ << "\n\n";
  }
}

Status LibriSpeechOp::CountTotalRows(const std::string &dir, const std::string &usage, int64_t *count) {
  RETURN_UNEXPECTED_IF_NULL(count);
  *count = 0;
  const int64_t num_samples = 0;
  const int64_t start_index = 0;
  auto sampler = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
  auto schema = std::make_unique<DataSchema>();

  RETURN_IF_NOT_OK(schema->AddColumn(ColDescriptor("waveform", DataType(DataType::DE_FLOAT32), TensorImpl::kCv, 1)));
  TensorShape scalar_rate = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("sample_rate", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar_rate)));
  TensorShape scalar_utterance = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("utterance", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_utterance)));
  TensorShape scalar_speaker_id = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("speaker_id", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar_speaker_id)));
  TensorShape scalar_chapter_id = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("chapter_id", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar_chapter_id)));
  TensorShape scalar_utterance_id = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("utterance_id", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar_utterance_id)));

  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  int32_t num_workers = cfg->num_parallel_workers();
  int32_t op_connect_size = cfg->op_connector_size();
  auto op =
    std::make_shared<LibriSpeechOp>(dir, usage, num_workers, op_connect_size, std::move(schema), std::move(sampler));
  RETURN_IF_NOT_OK(op->PrepareData());
  *count = op->audio_label_tuples_.size();
  return Status::OK();
}

Status LibriSpeechOp::ComputeColMap() {
  if (column_name_id_map_.empty()) {
    for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->Column(i).Name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

Status LibriSpeechOp::GetPaths(Path *dir) {
  RETURN_UNEXPECTED_IF_NULL(dir);
  auto iter = Path::DirIterator::OpenDirectory(dir);
  if (iter == nullptr) {
    MS_LOG(WARNING) << "Invalid file path, unable to open directory: " << dir->ToString() << ".";
  } else {
    while (iter->HasNext()) {
      Path sub_dir = iter->Next();
      if (sub_dir.IsDirectory()) {
        RETURN_IF_NOT_OK(GetPaths(&sub_dir));
      } else {
        Path file_path = sub_dir;
        std::string ext = file_path.Extension();
        std::string expect_label_file_ext = ".txt";
        if (ext == expect_label_file_ext) {
          label_files_.push_back(sub_dir.ToString());
          return Status::OK();
        }
      }
    }
  }
  return Status::OK();
}

Status LibriSpeechOp::GetLabels() {
  std::string label_file_body = "";
  const uint32_t base = 10;
  const uint32_t ascii_zero = 48;
  for (std::string label_file : label_files_) {
    std::ifstream label_reader(label_file);
    while (getline(label_reader, label_file_body)) {
      size_t joint_inx[3] = {0};
      size_t joint_num = 0;
      size_t joint_exact = 2;
      size_t sentence_start = 0;
      for (size_t i = 0; i < label_file_body.size() && joint_num <= joint_exact; i++) {
        if (label_file_body[i] == '-') {
          joint_inx[joint_num++] = i;
        } else if (label_file_body[i] == ' ') {
          sentence_start = i + 1;
          break;
        }
      }
      if (joint_num != joint_exact || sentence_start == 0) {
        label_reader.close();
        RETURN_STATUS_UNEXPECTED("Invalid file, the file may not be a LibriSpeech dataset file: " + label_file);
      }
      uint32_t speaker_id = 0;
      uint32_t chapter_id = 0;
      uint32_t utterance_id = 0;
      for (size_t i = 0; i < joint_inx[0]; i++) {
        speaker_id = speaker_id * base + label_file_body[i] - ascii_zero;
      }
      for (size_t i = joint_inx[0] + 1; i < joint_inx[1]; i++) {
        chapter_id = chapter_id * base + label_file_body[i] - ascii_zero;
      }
      for (size_t i = joint_inx[1] + 1; i < sentence_start - 1; i++) {
        utterance_id = utterance_id * base + label_file_body[i] - ascii_zero;
      }
      audio_label_tuples_.push_back({cur_usage_, label_file_body.substr(0, sentence_start - 1),
                                     label_file_body.substr(sentence_start), speaker_id, chapter_id, utterance_id,
                                     label_file});
    }
    label_reader.close();
  }
  label_files_.clear();
  return Status::OK();
}

Status LibriSpeechOp::PrepareData() {
  auto realpath = FileUtils::GetRealPath(dataset_dir_.data());
  if (!realpath.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, LibriSpeech dataset dir: " << dataset_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, LibriSpeech dataset dir: " + dataset_dir_ + " does not exist.");
  }
  real_path_ = realpath.value();
  Path dir(real_path_);
  if (usage_ != "all") {
    Path full_dir = dir / usage_;
    cur_usage_ = usage_;
    RETURN_IF_NOT_OK(GetPaths(&full_dir));
    RETURN_IF_NOT_OK(GetLabels());
  } else {
    for (std::string usage_iter : usage_list) {
      cur_usage_ = usage_iter;
      Path full_dir = dir / cur_usage_;
      RETURN_IF_NOT_OK(GetPaths(&full_dir));
      RETURN_IF_NOT_OK(GetLabels());
    }
  }
  num_rows_ = audio_label_tuples_.size();
  CHECK_FAIL_RETURN_UNEXPECTED(num_rows_ > 0,
                               "Invalid data, no valid data matching the dataset API LibriSpeechDataset. "
                               "Please check dataset API or file path: " +
                                 dataset_dir_ + ".");
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
