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
#include "minddata/dataset/engine/datasetops/source/ucf101_op.h"

#include <fstream>
#include <iostream>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/file_utils.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace dataset {
const int32_t kAudioSamplesDefault = 0;
const int32_t kAudioChannelsDefault = 0;
const int32_t kNumWorkerDefault = 1;
const std::set<std::string> KExtensionsDefault = {".avi"};
const std::map<std::string, std::any> kPrecomputedMetadataDefault = {};
const int32_t kVideoWidthDefault = 0;
const int32_t kVideoHeightDefault = 0;
const int32_t kVideoMinDimensionDefault = 0;
const int32_t kVideoMaxDimensionDefault = 0;
const int32_t kHeadTest = 4;

UCF101Op::UCF101Op(const std::string &dataset_dir, const std::string &annotation_dir, int32_t frames_per_clip,
                   int32_t step_between_clips, int32_t frame_rate, int32_t fold, const std::string &usage,
                   int32_t num_workers, int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
                   const std::shared_ptr<SamplerRT> &sampler)
    : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
      dataset_dir_(dataset_dir),
      annotation_dir_(annotation_dir),
      frames_per_clip_(frames_per_clip),
      step_between_clips_(step_between_clips),
      frame_rate_(frame_rate),
      fold_(fold),
      usage_(usage),
      data_schema_(std::move(data_schema)),
      sampler_ind_(0) {}

Status UCF101Op::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  RETURN_UNEXPECTED_IF_NULL(trow);
  std::shared_ptr<Tensor> video, audio, label;
  std::map<std::string, int32_t> info;
  int64_t video_idx = 0;
  RETURN_IF_NOT_OK(video_clips_->GetClip(std::move(row_id), &video, &audio, &info, &video_idx));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(samples_.at(video_idx).second, &label));
  (*trow) = TensorRow(row_id, {std::move(video), std::move(audio), std::move(label)});
  trow->setPath({samples_.at(video_idx).first});
  return Status::OK();
}

void UCF101Op::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows: " << num_rows_ << "\n" << DatasetName(true) << " Directory: " << dataset_dir_ << "\n\n";
  }
}

// Derived from RandomAccessOp
Status UCF101Op::GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const {
  if (cls_ids == nullptr || !cls_ids->empty() || samples_.empty()) {
    if (samples_.empty()) {
      RETURN_STATUS_UNEXPECTED("Invalid data, no video found in " + DatasetName() + " file.");
    } else {
      RETURN_STATUS_UNEXPECTED(
        "[Internal ERROR] Map for containing video-index pair is nullptr or has been set in other place,"
        "it must be empty before using GetClassIds.");
    }
  }
  for (size_t i = 0; i < samples_.size(); ++i) {
    (*cls_ids)[samples_[i].second].push_back(i);
  }
  for (auto &pair : (*cls_ids)) {
    pair.second.shrink_to_fit();
  }
  return Status::OK();
}

Status UCF101Op::PrepareData() {
  auto real_dataset_dir = FileUtils::GetRealPath(dataset_dir_.c_str());
  if (!real_dataset_dir.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, UCF101 Dataset dir: " << dataset_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, UCF101 Dataset dir: " + dataset_dir_ + " does not exist.");
  }

  auto real_annotation_dir = FileUtils::GetRealPath(annotation_dir_.c_str());
  if (!real_annotation_dir.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, UCF101 Dataset annotation dir: " << annotation_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, UCF101 Dataset annotation dir: " + annotation_dir_ +
                             " does not exist.");
  }

  std::string annotation_file;

  if (usage_ == "train" || usage_ == "all") {
    annotation_file = "trainlist0";
    RETURN_IF_NOT_OK(PrepareVideoSamples(*real_dataset_dir, *real_annotation_dir, annotation_file));
  }
  if (usage_ == "test" || usage_ == "all") {
    annotation_file = "testlist0";
    RETURN_IF_NOT_OK(PrepareVideoSamples(*real_dataset_dir, *real_annotation_dir, annotation_file));
  }

  std::vector<std::string> video_paths;
  for (auto iter = samples_.begin(); iter != samples_.end(); iter++) {
    video_paths.emplace_back(iter->first);
  }
  video_clips_ = std::make_shared<VideoClips>(video_paths, frames_per_clip_, step_between_clips_, frame_rate_,
                                              kPrecomputedMetadataDefault, kNumWorkerDefault, kVideoWidthDefault,
                                              kVideoHeightDefault, kVideoMinDimensionDefault, kVideoMaxDimensionDefault,
                                              kAudioSamplesDefault, kAudioChannelsDefault);

  RETURN_IF_NOT_OK(video_clips_->NumClips(&num_rows_));

  if (num_rows_ == 0) {
    MS_LOG(WARNING) << "UserWarning: There aren't enough frames in the current video to get a clip for the given "
                           "clip length and frames between clips. The video (and potentially others) will be skipped.";
  }

  return Status::OK();
}

Status UCF101Op::PrepareVideoSamples(const std::string &real_directory, const std::string &real_annotation_directory,
                                     const std::string &annotation_file) {
  Path real_data_directory(real_directory);
  Path real_annotation_path(real_annotation_directory);
  std::string fold = std::to_string(fold_);

  auto dir_it = Path::DirIterator::OpenDirectory(&real_data_directory);
  if (!real_data_directory.Exists() || dir_it == nullptr) {
    RETURN_STATUS_UNEXPECTED("Invalid subdirectory, UCF101 Dataset subdirectory: " + real_data_directory.ToString() +
                             " does not exist or permission denied.");
  }
  while (dir_it->HasNext()) {
    if (dir_it->Next().IsDirectory()) {
      Path class_dir = dir_it->Next();
      std::string class_name = class_dir.ToString();
      std::string p_class_name = class_dir.Basename();
      classes_.emplace_back(class_name);
      auto sub_dir_it = Path::DirIterator::OpenDirectory(&class_dir);
      int32_t sub_file = 0;
      while (sub_dir_it->HasNext()) {
        Path sub_file_dir = sub_dir_it->Next();
        if (sub_file_dir.Extension() == ".avi") {
          sub_file += 1;
        }
      }
      CHECK_FAIL_RETURN_UNEXPECTED(sub_file > 0,
                               "FileNotFoundError: Found no valid file for the classes " + p_class_name +
                               ". Supported extensions are: avi");
    }
  }
  std::sort(classes_.begin(), classes_.end());
  CHECK_FAIL_RETURN_UNEXPECTED(classes_.size() > 0,
                               "FileNotFoundError: Couldn't find any class folder in " + dataset_dir_);

  real_annotation_path = real_annotation_path / (annotation_file + fold + ".txt");
  std::ifstream file_handle(real_annotation_path.ToString());
  if (!file_handle.is_open()) {

    RETURN_STATUS_UNEXPECTED("No such file or directory: " + real_annotation_path.ToString());
  }

  std::string line;
  std::string sep_op = " ";
  int32_t sep_idx;
  while (getline(file_handle, line)) {
    if (line.empty()) {
      continue;
    }
    std::string video_name;
    sep_idx = line.find_first_of(sep_op);
    video_name = line.substr(0, sep_idx);
    if (sep_idx == std::string::npos) {
      video_name.erase(video_name.find_last_not_of(" \r\n\t") + 1, std::string::npos);
    }
    std::string label = line.substr(sep_idx + 1);
    std::pair<std::string, std::string> data_pair(video_name, label);

    if (video_name.empty() || video_name == "") {
      file_handle.close();
      RETURN_STATUS_UNEXPECTED("Invalid data, video name is not found in line: " + line +
                               " of ucf101 annotation file: " + annotation_dir_);
    }

    Path real_data_path = real_data_directory / data_pair.first;

    if (sep_idx == std::string::npos && annotation_file.substr(0, kHeadTest) == "test") {
      label = "0";
    }

    std::string extension = real_data_path.Extension();
    if (real_data_path.Exists() &&
        find(KExtensionsDefault.begin(), KExtensionsDefault.end(), extension) != KExtensionsDefault.end()) {
      int32_t class_sep_idx = real_data_path.ToString().find_last_of("/");
      std::string class_str = real_data_path.ToString().substr(0, class_sep_idx);
      int32_t label = 0;
      for (int i=0; i < classes_.size(); i++) {
        if (classes_[i] == class_str) {
          label = i;
          break;
        }
      }
      samples_.emplace_back(std::pair<std::string, uint32_t>(real_data_path.ToString(), label));
    } else if (find(KExtensionsDefault.begin(), KExtensionsDefault.end(), extension) == KExtensionsDefault.end()) {
      MS_LOG(WARNING) << "UserWarning: There aren't enough frames in the current video to get a clip for the given "
                           "clip length and frames between clips. The video (and potentially others) will be skipped.";
    }
  }
  file_handle.close();
  return Status::OK();
}

Status UCF101Op::GetClassIdsReplace(const std::string &real_annotation_directory) {
  Path real_label_path(real_annotation_directory);
  real_label_path = real_label_path / "classInd.txt";
  std::ifstream label_file_handle(real_label_path.ToString());
  if (!label_file_handle.is_open()) {
    RETURN_STATUS_UNEXPECTED("Invalid file, failed to open ucf101 annotation file: " + annotation_dir_);
  }

  std::string line;
  std::string sep_op = " ";
  int32_t sep_idx;
  std::string label_name;
  std::string label;
  Path real_data_path("");
  while (getline(label_file_handle, line)) {
    if (line.empty()) {
      continue;
    }
    std::vector<int32_t> label_info;
    sep_idx = line.find_first_of(sep_op);
    label = line.substr(0, sep_idx);
    if (label.empty()) {
      label_file_handle.close();
      RETURN_STATUS_UNEXPECTED("Invalid data, label is not found in line: " + line +
                               " of ucf101 annotation file: " + annotation_dir_);
    }
    label_info.push_back(std::stoi(label));

    label_name = line.substr(sep_idx + 1);
    if (label_name.empty()) {
      label_file_handle.close();
      RETURN_STATUS_UNEXPECTED("Invalid data, video name is not found in line: " + line +
                               " of ucf101 annotation file: " + annotation_dir_);
    }

    label_index_.emplace_back(std::make_pair(label_name, label_info));
  }
  label_file_handle.close();
  return Status::OK();
}

Status UCF101Op::CountTotalRows(int64_t *count) {
  RETURN_UNEXPECTED_IF_NULL(count);
  RETURN_IF_NOT_OK(PrepareData());
  RETURN_IF_NOT_OK(video_clips_->NumClips(count));
  return Status::OK();
}

Status UCF101Op::ComputeColMap() {
  // set the column name map (base class field)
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
