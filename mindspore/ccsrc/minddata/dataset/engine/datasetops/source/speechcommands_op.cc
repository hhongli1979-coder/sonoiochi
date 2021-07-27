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
#include "minddata/dataset/engine/datasetops/source/speechcommands_op.h"

#include <set>
#include <regex>
#include <fstream>
#include <iomanip>
#include <utility>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/db_connector.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/ms_utils.h"
namespace mindspore {
namespace dataset {

SpeechCommandsOp::SpeechCommandsOp(const std::string &dataset_dir, const std::string &usage, int32_t num_workers,
                                   int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
                                   std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
      dataset_dir_(dataset_dir),
      usage_(usage),
      data_schema_(std::move(data_schema)) {
  io_block_queues_.Init(num_workers_, queue_size);
}

Status SpeechCommandsOp::LaunchThreadsAndInitOp() {
  if (tree_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("Pipeline init failed, Execution tree not set.");
  }
  RETURN_IF_NOT_OK(this->WalkAllFiles());
  RETURN_IF_NOT_OK(io_block_queues_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(wait_for_workers_post_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(tree_->LaunchWorkers(
    num_workers_, std::bind(&SpeechCommandsOp::WorkerEntry, this, std::placeholders::_1), "", id()));
  RETURN_IF_NOT_OK(this->InitSampler());
  TaskManager::FindMe()->Post();
  return Status::OK();
}

Status SpeechCommandsOp::WalkAllFiles() {
  std::set<std::string> selected_files;
  std::string name_content;
  std::set<std::string> loaded_names;
  std::string file_list;
  if (usage_ == "all" || usage_ == "") {
    RETURN_IF_NOT_OK(PrescanMasterEntry());
    selected_files = all_wave_files;

  } else if (usage_ == "test" || usage_ == "valid") {
    file_list = (usage_ == "test" ? "//testing_list.txt" : "//validation_list.txt");
    std::ifstream filenames(dataset_dir_ + file_list);
    while (getline(filenames, name_content)) {
      loaded_names.insert(name_content);
    }
    selected_files = loaded_names;
  } else if (usage_ == "train") {
    RETURN_IF_NOT_OK(PrescanMasterEntry());
    std::ifstream test_ls(dataset_dir_ + "//testing_list.txt");
    while (getline(test_ls, name_content)) {
      loaded_names.insert(name_content);
    }
    std::ifstream vali_ls(dataset_dir_ + "//validation_list.txt");
    while (getline(vali_ls, name_content)) {
      loaded_names.insert(name_content);
    }
    std::set<std::string> dif_file;
    set_difference(all_wave_files.begin(), all_wave_files.end(), loaded_names.begin(), loaded_names.end(),
                   inserter(dif_file, dif_file.begin()));
    set_difference(dif_file.begin(), dif_file.end(), background_files.begin(), background_files.end(),
                   inserter(selected_files, selected_files.begin()));
  } else {
    MS_LOG(ERROR) << "Invalid usage: 'test', 'train', 'valid' and 'all' are wanted.";
  }
  selected_files_vec.assign(selected_files.begin(), selected_files.end());
  for (int i = 0; i < selected_files_vec.size(); i++) {
  }
  num_rows_ = selected_files_vec.size();
  return Status::OK();
}

Status SpeechCommandsOp::PrescanMasterEntry() {
  Path dir(dataset_dir_);
  if (dir.Exists() == false || dir.IsDirectory() == false) {
    RETURN_STATUS_UNEXPECTED("Invalid parameter, failed to open speech commands: " + dataset_dir_);
  }
  dirname_offset_ = dataset_dir_.length() + 1;
  std::shared_ptr<Path::DirIterator> dir_itr = Path::DirIterator::OpenDirectory(&dir);
  RETURN_UNEXPECTED_IF_NULL(dir_itr);
  std::vector<std::string> folder_names;
  while (dir_itr->hasNext()) {
    Path sub_dir = dir_itr->next();
    if (sub_dir.IsDirectory()) {
      folder_names.emplace_back(sub_dir.toString().substr(dirname_offset_));
    }
  }
  CHECK_FAIL_RETURN_UNEXPECTED(!folder_names.empty(), "c11Invalid file, failed to open directory: " + dir.toString());
  for (int i = 0; i < folder_names.size(); i++) {
    Path folder_path(dir / folder_names[i]);
    if (folder_path.IsDirectory()) {
      auto folder_it = Path::DirIterator::OpenDirectory(&folder_path);
      while (folder_it->hasNext()) {
        Path file = folder_it->next();
        if (file.Extension() == kExtension) {
          if (folder_names[i] != "_background_noise_") {
            all_wave_files.insert(file.toString().substr(dirname_offset_));
          } else {
            all_wave_files.insert(file.toString().substr(dirname_offset_));
            background_files.insert(file.toString().substr(dirname_offset_));
          }
        }
      }
    } else {
      RETURN_STATUS_UNEXPECTED("Invalid file, failed to open directory: " + folder_path.toString());
    }
  }
  CHECK_FAIL_RETURN_UNEXPECTED(!all_wave_files.empty(),
                               "Invalid file, no .wav files found under " + dataset_dir_);
  return Status::OK();
}

Status SpeechCommandsOp::ReadWaveFile(const std::string &fname, std::vector<float> *waveform_vec, int32_t *sample_rate) {
  double max_short_value = 32767.0;
  Path file_path(dataset_dir_ + fname);
  CHECK_FAIL_RETURN_UNEXPECTED(file_path.Exists() && !file_path.IsDirectory(),
                               "Invalid file, failed to find metadata file:" + file_path.toString());
  std::ifstream in(file_path.toString(), std::ios::in | std::ios::binary);
  CHECK_FAIL_RETURN_UNEXPECTED(in.is_open(), "Invalid file, failed to open metadata file:" + file_path.toString() +
                                               ", make sure file not damaged or permission denied.");
  WavHeader *header = new WavHeader();
  in.read(reinterpret_cast<char *>(header), sizeof(WavHeader));
  *sample_rate = header->SampleRate;
  char *data = reinterpret_cast<char *>(malloc(header->Subchunk2Size));
  in.read(data, header->Subchunk2Size);
  int numSamples = header->Subchunk2Size / (header->bitsPerSample / 8);
  waveform_vec->resize(numSamples);
  for (int i = 0; i < numSamples; i++) {
    char bl = data[2 * i];
    char bh = data[2 * i + 1];
    (*waveform_vec)[i] = ((int16_t)(((bh & 0x00ff) << 8) | (bl & 0x00ff)) / max_short_value);
  }
  return Status::OK();
}

Status SpeechCommandsOp::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  int32_t num_items = selected_files_vec.size();
  CHECK_FAIL_RETURN_UNEXPECTED(row_id >= 0 && row_id < num_items, "The input index is out of range.");
  std::string fname = selected_files_vec[row_id];
  std::shared_ptr<Tensor> waveform;
  std::shared_ptr<Tensor> sample_rate_scalar;
  std::shared_ptr<Tensor> label_scalar;
  std::shared_ptr<Tensor> speaker_id_scalar;
  std::shared_ptr<Tensor> utterance_id_scalar;
  std::string label, speaker_id;
  int32_t utterance_id;
  int32_t sample_rate;
  std::vector<float> waveform_vec;
  RETURN_IF_NOT_OK(ReadWaveFile(fname, &waveform_vec, &sample_rate));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(waveform_vec, &waveform));
  RETURN_IF_NOT_OK(waveform->ExpandDim(0));
  RETURN_IF_NOT_OK(GetFileInfo(fname, &label, &speaker_id, &utterance_id));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(sample_rate, &sample_rate_scalar));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(label, &label_scalar));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(speaker_id, &speaker_id_scalar));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(utterance_id, &utterance_id_scalar));
  (*trow) = TensorRow(row_id, {waveform, sample_rate_scalar, label_scalar, speaker_id_scalar, utterance_id_scalar});
  Path root_folder(dataset_dir_);
  Path wav_file_path(root_folder / fname);
  trow->setPath({wav_file_path.toString(), wav_file_path.toString(), wav_file_path.toString(), wav_file_path.toString(),
                 wav_file_path.toString()});
  return Status::OK();
}

void SpeechCommandsOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying and common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show and custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows:" << num_rows_ << "\nSpeechCommands directory: " << dataset_dir_ << "\n\n";
  }
}

Status SpeechCommandsOp::ComputeColMap() {
  if (column_name_id_map_.empty()) {
    for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->column(i).name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

Status SpeechCommandsOp::GetFileInfo(std::string filename, std::string *label, std::string *speaker_id,
                                     int32_t *utterance_id) {
  std::regex pattern1 = std::regex("(_background_noise_)/(.*)\\.wav");
  std::regex pattern2 = std::regex("(.*)/(.*)_nohash_(\\d+)\\.wav");
  std::smatch result;
  std::string::size_type flag = filename.find("_background_noise_");
  if (flag != std::string::npos) {
    regex_match(filename, result, pattern1);
  } else {
    regex_match(filename, result, pattern2);
  }
  CHECK_FAIL_RETURN_UNEXPECTED(!(result[0] == "" || result[1] == ""),
                               "Invalid file name, failed to get file info:" + filename);
  *label = result[1];
  *speaker_id = result[2];
  std::string utt_id = result[3];
  *utterance_id = atoi(utt_id.c_str());
  return Status::OK();
}

Status SpeechCommandsOp::CountTotalRows(const std::string &path, int64_t *num_rows) {
  Path dir(path);
  if (dir.Exists() == false || dir.IsDirectory() == false) {
    RETURN_STATUS_UNEXPECTED("Invalid parameter, failed to open speech commands: " + path);
  }
  int32_t dirname_offset_ = path.length() + 1;
  int32_t row_cnt = 0;
  std::shared_ptr<Path::DirIterator> dir_itr = Path::DirIterator::OpenDirectory(&dir);
  RETURN_UNEXPECTED_IF_NULL(dir_itr);
  std::vector<std::string> folder_names;
  while (dir_itr->hasNext()) {
    Path sub_dir = dir_itr->next();
    if (sub_dir.IsDirectory()) {
      folder_names.emplace_back(sub_dir.toString().substr(dirname_offset_));
    }
  }
  CHECK_FAIL_RETURN_UNEXPECTED(!folder_names.empty(), "Invalid file, failed to open directory: " + dir.toString());
  for (int i = 0; i < folder_names.size(); i++) {
    Path folder_path(dir / folder_names[i]);
    if (folder_path.IsDirectory()) {
      auto folder_it = Path::DirIterator::OpenDirectory(&folder_path);
      while (folder_it->hasNext()) {
        Path file = folder_it->next();
        if (file.Extension() == ".wav") {
          ++row_cnt;
        }
      }
    }
  }
  (*num_rows) = row_cnt;
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore

