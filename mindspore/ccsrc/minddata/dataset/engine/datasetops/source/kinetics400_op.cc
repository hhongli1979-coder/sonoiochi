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
#include "minddata/dataset/engine/datasetops/source/kinetics400_op.h"

#include <fstream>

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
const std::map<std::string, std::any> kPrecomputedMetadataDefault = {};
const int32_t kVideoWidthDefault = 0;
const int32_t kVideoHeightDefault = 0;
const int32_t kVideoMinDimensionDefault = 0;
const int32_t kVideoMaxDimensionDefault = 0;

Kinetics400Op::Kinetics400Op(const std::string &dataset_dir, int32_t frames_per_clip, int32_t step_between_clips,
                             int32_t frame_rate, const std::set<std::string> &extensions, int32_t num_workers,
                             int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
                             std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
      dataset_dir_(dataset_dir),
      frames_per_clip_(frames_per_clip),
      step_between_clips_(step_between_clips),
      frame_rate_(frame_rate),
      extensions_(extensions),
      data_schema_(std::move(data_schema)),
      sampler_ind_(0) {}

Status Kinetics400Op::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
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

void Kinetics400Op::Print(std::ostream &out, bool show_all) const {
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
Status Kinetics400Op::GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const {
  if (cls_ids == nullptr || !cls_ids->empty() || samples_.empty()) {
    if (samples_.empty()) {
      RETURN_STATUS_UNEXPECTED("Invalid data, no video found in " + DatasetName() + " file.");
    } else {
      RETURN_STATUS_UNEXPECTED(
        "[Internal ERROR] Map for containing video-index pair is nullptr or has been set in other place, "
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

Status Kinetics400Op::PrepareData() {
  RETURN_IF_NOT_OK(MakeDataset());
  std::vector<std::string> video_paths;
  for (auto iter = samples_.begin(); iter != samples_.end(); iter++) {
    video_paths.emplace_back(iter->first);
  }
  video_clips_ = std::make_shared<VideoClips>(video_paths, frames_per_clip_, step_between_clips_, frame_rate_,
                                              kPrecomputedMetadataDefault, kNumWorkerDefault, kVideoWidthDefault,
                                              kVideoHeightDefault, kVideoMinDimensionDefault, kVideoMaxDimensionDefault,
                                              kAudioSamplesDefault, kAudioChannelsDefault);
  int64_t num_rows = 0;
  RETURN_IF_NOT_OK(video_clips_->NumClips(&num_rows));
  num_rows_ = num_rows;
  if (num_rows_ == 0) {
    RETURN_STATUS_UNEXPECTED("Invalid data, " + DatasetName(true) +
                             "Dataset API can't read the data file (interface mismatch or no data found). Check " +
                             DatasetName() + " file path: " + dataset_dir_);
  }
  return Status::OK();
}

Status Kinetics400Op::CountTotalRows(int64_t *count) {
  RETURN_UNEXPECTED_IF_NULL(count);
  RETURN_IF_NOT_OK(PrepareData());
  RETURN_IF_NOT_OK(video_clips_->NumClips(count));
  return Status::OK();
}

Status Kinetics400Op::ComputeColMap() {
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

Status Kinetics400Op::MakeDataset() {
  auto real_directory = FileUtils::GetRealPath(dataset_dir_.c_str());
  if (!real_directory.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, Kinetics400 Dataset dir: " << dataset_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, Kinetics400 Dataset dir: " + dataset_dir_ + " does not exist.");
  }
  Path dir(real_directory.value());
  auto dir_it = Path::DirIterator::OpenDirectory(&dir);
  if (!dir.Exists() || dir_it == nullptr) {
    RETURN_STATUS_UNEXPECTED("Invalid subdirectory, Kinetics400 Dataset subdirectory: " + dir.ToString() +
                             " does not exist or permission denied.");
  }
  while (dir_it->HasNext()) {
    if (dir_it->Next().IsDirectory()) {
      Path class_dir = dir_it->Next();
      std::string class_name = class_dir.ToString();
      classes_.emplace_back(class_name);
    }
  }
  CHECK_FAIL_RETURN_UNEXPECTED(classes_.size() > 0,
                               "FileNotFoundError: Couldn't find any class folder in " + dataset_dir_);
  std::string no_file_class;
  std::sort(classes_.begin(), classes_.end());
  for (uint32_t class_index = 0; class_index < classes_.size(); class_index++) {
    Path absolute_class_dir(classes_.at(class_index).c_str());
    auto class_dir_it = Path::DirIterator::OpenDirectory(&absolute_class_dir);
    if (!absolute_class_dir.Exists() || class_dir_it == nullptr) {
      RETURN_STATUS_UNEXPECTED("Invalid subdirectory, Kinetics400 Dataset subdirectory: " +
                               absolute_class_dir.ToString() + " does not exist or permission denied.");
    }
    int32_t sample_count = 0;
    while (class_dir_it->HasNext()) {
      if (extensions_.empty() ||
          std::find(extensions_.begin(), extensions_.end(), class_dir_it->Next().Extension()) != extensions_.end()) {
        samples_.emplace_back(std::pair<std::string, uint32_t>(class_dir_it->Next().ToString(), class_index));
        ++sample_count;
      }
    }
    if (sample_count == 0) {
      no_file_class += absolute_class_dir.Basename();
      no_file_class += ", ";
    }
  }
  if (no_file_class.length() > 0) {
    int extra_char = 2;
    no_file_class = no_file_class.substr(0, no_file_class.length() - extra_char);
    std::string suppoted_file = "";
    for (auto it = extensions_.begin(); it != extensions_.end(); ++it) {
      suppoted_file += it->data();
      suppoted_file += ", ";
    }
    if (suppoted_file.length() > 0) {
      suppoted_file = suppoted_file.substr(0, suppoted_file.length() - extra_char);
    }
    RETURN_STATUS_UNEXPECTED("FileNotFoundError: Found no valid file for the classes " + no_file_class +
                             ". Supported extensions are: " + suppoted_file + ".");
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
