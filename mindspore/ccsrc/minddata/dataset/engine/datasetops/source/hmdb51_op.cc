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
#include "minddata/dataset/engine/datasetops/source/hmdb51_op.h"

#include <fstream>
#include <set>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/file_utils.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace dataset {
HMDB51Op::HMDB51Op(const std::string &dataset_dir, const std::string &annotation_dir, int32_t frames_per_clip,
                   int32_t step_between_clips, int32_t frame_rate, int32_t fold, const std::string &usage,
                   int32_t num_parallel_workers, int32_t queue_size, std::unique_ptr<DataSchema> data_schema,
                   std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_parallel_workers, queue_size, std::move(sampler)),
      dataset_dir_(dataset_dir),
      annotation_dir_(annotation_dir),
      frames_per_clip_(frames_per_clip),
      step_between_clips_(step_between_clips),
      frame_rate_(frame_rate),
      fold_(fold),
      usage_(usage),
      num_parallel_workers_(num_parallel_workers),
      data_schema_(std::move(data_schema)),
      sampler_ind_(0) {}

std::string HMDB51Op::Trim(const std::string &str) {
  std::int64_t strlen = str.size();
  std::int64_t i, j;
  i = 0;
  while (i < strlen && isspace(str[i])) {
    i++;
  }
  j = strlen - 1;
  while (j >= i && isspace(str[j])) {
    j--;
  }
  j++;
  if (i == 0 && j == strlen) {
    return str;
  } else {
    return str.substr(i, j - i);
  }
}

Status HMDB51Op::ReadLine(const std::string &input_line, std::shared_ptr<std::string> *video_filename, int32_t *tag) {
  RETURN_UNEXPECTED_IF_NULL(tag);
  std::string line = Trim(input_line);
  int first_space = line.find(' ');
  if (first_space == -1) {
    first_space = line.find('\t');
  }
  if (first_space == -1) {
    // ERROR case.
    RETURN_STATUS_UNEXPECTED("Invalid line from HMDB51 annotation file: " + input_line +
                             ". Line should in the format of \"<video_filename> <tag_id>\".");
  }
  *video_filename = std::make_shared<std::string>(line.substr(0, first_space));
  std::string tag_str = line.substr(first_space + 1);
  if (tag_str.find(' ') != std::string::npos && tag_str.find(' ') != tag_str.rfind(' ')) {
    RETURN_STATUS_UNEXPECTED("Invalid line from HMDB51 annotation file: " + input_line +
                             ". Line should in the format of \"<video_filename> <tag_id>\".");
  }
  *tag = atoi(tag_str.c_str());
  return Status::OK();
}

Status HMDB51Op::SelectFold(const std::vector<std::string> &video_paths) {
  const int32_t kTrainTag = 1;
  const int32_t kTestTag = 2;

  int32_t target_tag = kTrainTag;
  bool all_data = false;
  if (usage_ == "train") {
    target_tag = kTrainTag;
  } else if (usage_ == "test") {
    target_tag = kTestTag;
  } else if (usage_ == "all") {
    all_data = true;
  } else {
    RETURN_STATUS_UNEXPECTED("Invalid parameter, usage can only be 'train', 'test' or 'all', but got: " + usage_);
  }

  auto real_annotations_dir = FileUtils::GetRealPath(annotation_dir_.c_str());
  if (!real_annotations_dir.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, HMDB51 Dataset annotations dir: " << annotation_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, HMDB51 Dataset annotations dir: " + annotation_dir_ +
                             " does not exist.");
  }
  Path dir(real_annotations_dir.value());
  std::set<std::string> selected_files;

  auto dir_it = Path::DirIterator::OpenDirectory(&dir);
  if (dir_it == nullptr) {
    MS_LOG(ERROR) << "Unable to open HMDB51 Dataset annotations dir: " << real_annotations_dir.value();
    RETURN_STATUS_UNEXPECTED("Unable to open HMDB51 Dataset annotations dir: " + real_annotations_dir.value());
  }
  while (dir_it->HasNext()) {
    Path class_dir = dir_it->Next();
    std::string fname = class_dir.Basename();
    // If matches fold, record indices.
    if (fname.find("test_split" + std::to_string(fold_)) != std::string::npos) {
      std::ifstream fs(class_dir.ToString());
      std::shared_ptr<std::string> video_filename;
      std::string line;
      int32_t tag;
      while (!fs.eof()) {
        getline(fs, line);
        if (line.empty()) {
          continue;
        }
        Status rc = ReadLine(line, &video_filename, &tag);
        if (rc.IsError()) {
          fs.close();
          return rc;
        }
        if ((all_data && (tag == kTrainTag || tag == kTestTag)) || tag == target_tag) {
          selected_files.emplace(*video_filename);
        }
      }
      fs.close();
    }
  }

  int64_t vec_size = video_paths.size();
  for (int64_t index = 0; index < vec_size; index++) {
    Path video_path(video_paths[index]);
    if (selected_files.find(video_path.Basename()) != std::end(selected_files)) {
      indices_.push_back(index);
    }
  }
  return Status::OK();
}

Status HMDB51Op::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  RETURN_UNEXPECTED_IF_NULL(trow);
  // Row_id -> idx
  std::shared_ptr<Tensor> video, audio, label;
  std::map<std::string, int32_t> info;
  int64_t video_idx = 0;
  RETURN_IF_NOT_OK(video_clips_->GetClip(std::move(row_id), &video, &audio, &info, &video_idx));
  // Get the samples_ index to obtain correct label.
  int64_t sample_idx = indices_[video_idx];
  RETURN_IF_NOT_OK(Tensor::CreateScalar(samples_.at(sample_idx).second, &label));
  (*trow) = TensorRow(row_id, {std::move(video), std::move(audio), std::move(label)});

  trow->setPath({samples_.at(sample_idx).first});
  return Status::OK();
}

void HMDB51Op::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info.
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op.
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info.
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff.
    out << "\nNumber of rows: " << num_rows_ << "\n" << DatasetName(true) << " Directory: " << dataset_dir_ << "\n\n";
  }
}

// Derived from RandomAccessOp
Status HMDB51Op::GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const {
  if (cls_ids == nullptr || !cls_ids->empty() || samples_.empty()) {
    if (samples_.empty()) {
      RETURN_STATUS_UNEXPECTED("Invalid data, no video found in " + DatasetName(true) + " file.");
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

Status HMDB51Op::PrepareData() {
  const std::map<std::string, std::any> kPrecomputedMetadataDefault = {};
  std::set<std::string> extensions{".avi"};
  RETURN_IF_NOT_OK(MakeDataset(extensions));
  std::vector<std::string> video_paths;
  for (auto iter = samples_.begin(); iter != samples_.end(); iter++) {
    video_paths.emplace_back(iter->first);
  }
  std::shared_ptr<VideoClips> origin_video_clips =
    std::make_shared<VideoClips>(video_paths, frames_per_clip_, step_between_clips_, frame_rate_,
                                 kPrecomputedMetadataDefault, num_parallel_workers_, 0, 0, 0, 0, 0, 0);
  RETURN_IF_NOT_OK(SelectFold(video_paths));
  RETURN_IF_NOT_OK(origin_video_clips->SubSet(indices_, &video_clips_));
  RETURN_IF_NOT_OK(video_clips_->NumClips(&num_rows_));
  if (num_rows_ == 0) {
    RETURN_STATUS_UNEXPECTED("Invalid data, " + DatasetName(true) +
                             " Dataset API can't read the data file (interface mismatch or no data found). Check " +
                             DatasetName(true) + " file path: " + dataset_dir_);
  }
  return Status::OK();
}

Status HMDB51Op::CountTotalRows(int64_t *count) {
  RETURN_UNEXPECTED_IF_NULL(count);
  RETURN_IF_NOT_OK(PrepareData());
  RETURN_IF_NOT_OK(video_clips_->NumClips(count));
  return Status::OK();
}

Status HMDB51Op::ComputeColMap() {
  // Set the column name map (base class field).
  if (column_name_id_map_.empty()) {
    for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->Column(i).Name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

Status HMDB51Op::MakeDataset(const std::set<std::string> &extensions) {
  auto real_directory = FileUtils::GetRealPath(dataset_dir_.c_str());
  if (!real_directory.has_value()) {
    MS_LOG(ERROR) << "Invalid file path, HMDB51 Dataset video dir: " << dataset_dir_ << " does not exist.";
    RETURN_STATUS_UNEXPECTED("Invalid file path, HMDB51 Dataset video dir: " + dataset_dir_ + " does not exist.");
  }
  Path dir(real_directory.value());
  auto dir_it = Path::DirIterator::OpenDirectory(&dir);
  if (dir_it == nullptr) {
    RETURN_STATUS_UNEXPECTED("Invalid path, HMDB51 Dataset path: " + dir.ToString() +
                             " does not exist or permission denied.");
  }

  // Read class name according to its folder name.
  while (dir_it->HasNext()) {
    Path class_dir = dir_it->Next();
    std::string class_name = class_dir.ToString();
    classes_.emplace_back(class_name);
  }

  // Sort class directory name.
  std::sort(classes_.begin(), classes_.end());

  for (uint32_t class_index = 0; class_index < classes_.size(); class_index++) {
    // Walk class folders.
    Path absolute_class_dir(classes_.at(class_index));
    auto class_dir_it = Path::DirIterator::OpenDirectory(&absolute_class_dir);
    if (class_dir_it == nullptr) {
      RETURN_STATUS_UNEXPECTED("Invalid path, HMDB51 Dataset path: " + absolute_class_dir.ToString() +
                               " does not exist or permission denied.");
    }
    while (class_dir_it->HasNext()) {
      Path video_file = class_dir_it->Next();
      std::string extension = video_file.Extension();
      // Only choose file with correct extension.
      if (find(extensions.begin(), extensions.end(), extension) != extensions.end()) {
        std::string video_name = video_file.ToString();
        // Construct <video_path, class_index> pair and store in samples_.
        samples_.emplace_back(std::pair<std::string, uint32_t>(video_name, class_index));
      }
    }
  }
  if (samples_.size() == 0) {
    RETURN_STATUS_UNEXPECTED("No video found in HMDB51 Dataset, please check video path and annotations: " +
                             real_directory.value());
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
