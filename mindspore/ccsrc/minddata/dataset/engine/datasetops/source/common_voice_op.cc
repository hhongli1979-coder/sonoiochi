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
#include "minddata/dataset/engine/datasetops/source/common_voice_op.h"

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
const std::vector<std::string> usage_list = {"train", "test", "dev", "invalidated", "validated", "other"};

CommonVoiceOp::CommonVoiceOp(const std::string &dataset_dir, const std::string &usage, int32_t num_workers,
                             int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
                             std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
      dataset_dir_(dataset_dir),
      usage_(usage),
      data_schema_(std::move(data_schema)) {}

Status CommonVoiceOp::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  RETURN_UNEXPECTED_IF_NULL(trow);
  const std::string audio_folder = "clips";
  AudioLabelNode audio_tuple = audio_label_tuples_[row_id];
  std::shared_ptr<Tensor> waveform, rate, dic_client_id, dic_path, dic_sentence, dic_up_votes, dic_down_votes, dic_age,
    dic_gender, dic_accent;
  Path dir(real_path_);
  Path full_dir = dir / audio_folder / audio_tuple.path;
  int32_t sample_rate = 0;
  std::vector<float> waveform_vec;
  RETURN_IF_NOT_OK(ReadAudioFile(full_dir.ToString(), &waveform_vec, &sample_rate));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(waveform_vec, &waveform));
  RETURN_IF_NOT_OK(waveform->ExpandDim(0));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(static_cast<uint32_t>(sample_rate), &rate));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.client_id, &dic_client_id));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.path, &dic_path));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.sentence, &dic_sentence));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.up_votes, &dic_up_votes));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.down_votes, &dic_down_votes));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.age, &dic_age));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.gender, &dic_gender));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(audio_tuple.accent, &dic_accent));
  (*trow) = TensorRow(row_id, {std::move(waveform), std::move(rate), std::move(dic_client_id), std::move(dic_path),
                               std::move(dic_sentence), std::move(dic_up_votes), std::move(dic_down_votes),
                               std::move(dic_age), std::move(dic_gender), std::move(dic_accent)});
  std::string label_path = audio_tuple.label_path;
  trow->setPath({full_dir.ToString(), full_dir.ToString(), label_path, label_path, label_path, label_path, label_path,
                 label_path, label_path, label_path});
  return Status::OK();
}

void CommonVoiceOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    ParallelOp::Print(out, show_all);
    out << "\n";
  } else {
    ParallelOp::Print(out, show_all);
    out << "\nNumber of rows: " << num_rows_ << "\nCommonVoice directory: " << dataset_dir_ << "\n\n";
  }
}

Status CommonVoiceOp::CountTotalRows(const std::string &dir, const std::string &usage, int64_t *count) {
  RETURN_UNEXPECTED_IF_NULL(count);
  *count = 0;
  const int64_t num_samples = 0;
  const int64_t start_index = 0;
  auto sampler = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
  auto schema = std::make_unique<DataSchema>();
  RETURN_IF_NOT_OK(
    schema->AddColumn(ColDescriptor("waveform", DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  TensorShape scalar_rate = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("sample_rate", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar_rate)));
  TensorShape scalar_client_id = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("client_id", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_client_id)));
  TensorShape scalar_path = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(
    schema->AddColumn(ColDescriptor("path", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_path)));
  TensorShape scalar_sentence = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("sentence", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_sentence)));
  TensorShape scalar_up_votes = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("up_votes", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_up_votes)));
  TensorShape scalar_down_votes = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("down_votes", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_down_votes)));
  TensorShape scalar_age = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(
    schema->AddColumn(ColDescriptor("age", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_age)));
  TensorShape scalar_gender = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("gender", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_gender)));
  TensorShape scalar_accent = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(schema->AddColumn(
    ColDescriptor("accent", DataType(DataType::DE_STRING), TensorImpl::kFlexible, 0, &scalar_accent)));
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  int32_t num_workers = cfg->num_parallel_workers();
  int32_t op_connect_size = cfg->op_connector_size();
  auto op =
    std::make_shared<CommonVoiceOp>(dir, usage, num_workers, op_connect_size, std::move(schema), std::move(sampler));
  RETURN_IF_NOT_OK(op->PrepareData());
  *count = op->audio_label_tuples_.size();
  return Status::OK();
}

Status CommonVoiceOp::ComputeColMap() {
  if (column_name_id_map_.empty()) {
    for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->Column(i).Name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

Status CommonVoiceOp::GetLabels(const std::string &label_file_path) {
  std::string client_id = "";
  std::string path = "";
  std::string sentence = "";
  std::string up_votes = "";
  std::string down_votes = "";
  std::string age = "";
  std::string gender = "";
  std::string accent = "";
  std::string temp = "";
  std::ifstream label_reader(label_file_path);
  CHECK_FAIL_RETURN_UNEXPECTED(label_reader.is_open(), "Invalid file, failed to open label file: " + label_file_path +
                                                         ", make sure file not damaged or permission denied.");
  getline(label_reader, temp);
  while (getline(label_reader, client_id, '\t')) {
    getline(label_reader, path, '\t');
    getline(label_reader, sentence, '\t');
    getline(label_reader, up_votes, '\t');
    getline(label_reader, down_votes, '\t');
    getline(label_reader, age, '\t');
    getline(label_reader, gender, '\t');
    getline(label_reader, accent, '\t');
    getline(label_reader, temp, '\t');
    getline(label_reader, temp);
    audio_label_tuples_.push_back(
      {client_id, path, sentence, up_votes, down_votes, age, gender, accent, label_file_path});
  }
  label_reader.close();
  return Status::OK();
}

Status CommonVoiceOp::PrepareData() {
  auto realpath = FileUtils::GetRealPath(dataset_dir_.data());
  if (!realpath.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, CommonVoice dataset dir: " << dataset_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, CommonVoice dataset dir: " + dataset_dir_ + " does not exist.");
  }
  real_path_ = realpath.value();
  Path dir(real_path_);
  const std::string ext = ".tsv";
  if (usage_ != "all") {
    Path full_dir = dir / (usage_ + ext);
    CHECK_FAIL_RETURN_UNEXPECTED(full_dir.Exists() && !full_dir.IsDirectory(),
                                 "Invalid file, failed to find label file: " + full_dir.ToString());
    RETURN_IF_NOT_OK(GetLabels(full_dir.ToString()));
  } else {
    for (std::string usage_iter : usage_list) {
      Path full_dir = dir / (usage_iter + ext);
      if (!full_dir.Exists() || full_dir.IsDirectory()) {
        MS_LOG(WARNING) << "Invalid file, failed to find label file : " + full_dir.ToString();
        continue;
      }
      RETURN_IF_NOT_OK(GetLabels(full_dir.ToString()));
    }
  }
  num_rows_ = audio_label_tuples_.size();
  CHECK_FAIL_RETURN_UNEXPECTED(num_rows_ > 0,
                               "Invalid data, no valid data matching the dataset API CommonVoiceDataset. "
                               "Please check dataset API or file path: " +
                                 dataset_dir_ + ".");
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
