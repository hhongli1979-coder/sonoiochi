/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/engine/datasetops/source/kitti_op.h"

#include <algorithm>
#include <fstream>
#include <iomanip>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/db_connector.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace dataset {
const char kColumnImage[] = "image";
const char kColumnBbox[] = "bbox";
const char kColumnAlpha[] = "alpha";
const char kColumnDimensions[] = "dimensions";
const char kColumnLocation[] = "location";
const char kColumnOccluded[] = "occluded";
const char kColumnRotation_y[] = "rotation_y";
const char kColumnTruncated[] = "truncated";
const char kColumnLabel[] = "label";
const char kImagesFolder[] = "/data_object_image_2/";
const char kAnnotationsFolder[] = "/data_object_label_2/";
const char kImageExtension[] = ".png";
const char kAnnotationExtension[] = ".txt";

KITTIOp::Builder::Builder() : builder_decode_(false), builder_sampler_(nullptr) {
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  builder_num_workers_ = cfg->num_parallel_workers();
  builder_op_connector_size_ = cfg->op_connector_size();
}

Status KITTIOp::Builder::Build(std::shared_ptr<KITTIOp> *ptr) {
  RETURN_IF_NOT_OK(SanityCheck());
  if (builder_sampler_ == nullptr) {
    const int64_t num_samples = 0;
    const int64_t start_index = 0;
    builder_sampler_ = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
  }
  builder_schema_ = std::make_unique<DataSchema>();
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnImage), DataType(DataType::DE_UINT8), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnLabel), DataType(DataType::DE_INT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnTruncated), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnOccluded), DataType(DataType::DE_UINT64), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnAlpha), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnBbox), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnDimensions), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnLocation), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor(std::string(kColumnRotation_y), DataType(DataType::DE_FLOAT32), TensorImpl::kFlexible, 1)));
  *ptr = std::make_shared<KITTIOp>(builder_usage_, builder_dir_, builder_num_workers_, builder_op_connector_size_,
                                   builder_decode_, std::move(builder_schema_), std::move(builder_sampler_));
  return Status::OK();
}

Status KITTIOp::Builder::SanityCheck() {
  Path dir(builder_dir_);
  std::string err_msg;
  err_msg += dir.IsDirectory() == false
               ? "Invalid parameter, KITTI path is invalid or not set, path: " + builder_dir_ + ".\n"
               : "";
  err_msg += builder_num_workers_ <= 0 ? "Invalid parameter, num_parallel_workers must be greater than 0, but got " +
                                           std::to_string(builder_num_workers_) + ".\n"
                                       : "";
  return err_msg.empty() ? Status::OK() : Status(StatusCode::kMDUnexpectedError, __LINE__, __FILE__, err_msg);
}

KITTIOp::KITTIOp(const std::string &task_mode, const std::string &folder_path, int32_t num_workers, int32_t queue_size,
                 bool decode, std::unique_ptr<DataSchema> data_schema, std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
      decode_(decode),
      usage_(task_mode),
      folder_path_(folder_path),
      data_schema_(std::move(data_schema)) {
  io_block_queues_.Init(num_workers_, queue_size);
}

void KITTIOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows: " << num_rows_ << "\nKITTI Directory: " << folder_path_
        << "\nDecode: " << (decode_ ? "yes" : "no") << "\n\n";
  }
}

Status KITTIOp::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  std::string image_id = image_ids_[row_id];
  std::shared_ptr<Tensor> image;
  TensorRow annotation;
  const std::string kImageFile = folder_path_ + std::string(kImagesFolder) + std::string("training/image_2/") +
                                 image_id + std::string(kImageExtension);
  const std::string kAnnotationFile = folder_path_ + std::string(kAnnotationsFolder) +
                                      std::string("training/label_2/") + image_id + std::string(kAnnotationExtension);
  RETURN_IF_NOT_OK(ReadImageToTensor(kImageFile, data_schema_->column(0), &image));
  RETURN_IF_NOT_OK(ReadAnnotationToTensor(kAnnotationFile, &annotation));
  trow->setId(row_id);
  trow->setPath({kImageFile, kAnnotationFile, kAnnotationFile, kAnnotationFile, kAnnotationFile, kAnnotationFile,
                 kAnnotationFile, kAnnotationFile, kAnnotationFile});
  trow->push_back(std::move(image));
  trow->insert(trow->end(), annotation.begin(), annotation.end());
  return Status::OK();
}

Status KITTIOp::ParseImageIds() {
  if (usage_ == "train") {
    for (int i = 0; i < 6347; i++) {
      std::string format_id;
      std::string id = std::to_string(i);
      for (int i = 0; i < 6 - id.size(); i++) {
        format_id = format_id + std::string("0");
      }
      image_ids_.push_back(format_id + id);
    }
  } else if (usage_ == "validation") {
    for (int i = 6347; i < 6770; i++) {
      std::string format_id;
      std::string id = std::to_string(i);
      for (int i = 0; i < 6 - id.size(); i++) {
        format_id = format_id + std::string("0");
      }
      image_ids_.push_back(format_id + id);
    }
  } else {
    for (int i = 6770; i < 7481; i++) {
      std::string format_id;
      std::string id = std::to_string(i);
      for (int i = 0; i < 6 - id.size(); i++) {
        format_id = format_id + std::string("0");
      }
      image_ids_.push_back(format_id + id);
    }
  }
  image_ids_.shrink_to_fit();
  num_rows_ = image_ids_.size();
  return Status::OK();
}

Status KITTIOp::ParseAnnotationIds() {
  std::vector<std::string> new_image_ids;
  for (auto id : image_ids_) {
    const std::string kAnnotationName =
      folder_path_ + std::string(kAnnotationsFolder) + "training/label_2/" + id + std::string(kAnnotationExtension);
    RETURN_IF_NOT_OK(ParseAnnotationBbox(kAnnotationName));
    if (annotation_map_.find(kAnnotationName) != annotation_map_.end()) {
      new_image_ids.push_back(id);
    }
  }
  if (image_ids_.size() != new_image_ids.size()) {
    image_ids_.clear();
    image_ids_.insert(image_ids_.end(), new_image_ids.begin(), new_image_ids.end());
  }
  uint32_t count = 0;
  for (auto &label : label_index_) {
    label.second = count++;
  }
  num_rows_ = image_ids_.size();
  if (num_rows_ == 0) {
    RETURN_STATUS_UNEXPECTED(
      "Invalid data, no valid data matching the dataset API KITTIDataset. Please check file path or dataset API.");
  }
  return Status::OK();
}

Status KITTIOp::ParseAnnotationBbox(const std::string &path) {
  if (!Path(path).Exists()) {
    RETURN_STATUS_UNEXPECTED("Invalid file, failed to open file: " + path);
  }
  Annotation annotation;
  std::ifstream in_file;
  in_file.open(path);
  if (in_file.fail()) {
    RETURN_STATUS_UNEXPECTED("Invalid file, failed to open file: " + path);
  }
  std::string anno;
  while (getline(in_file, anno)) {
    std::string label_name;
    std::string line_result;
    std::vector<std::string> vector_string;
    float truncated = 0.0, occluded = 0.0, alpha = 0.0, xmin = 0.0, ymin = 0.0, xmax = 0.0, ymax = 0.0,
          dimension_1 = 0.0, dimension_2 = 0.0, dimension_3 = 0.0, location_1 = 0.0, location_2 = 0.0, location_3 = 0.0,
          rotation_y = 0.0;
    std::stringstream line(anno);
    while (line >> line_result) {
      vector_string.push_back(line_result);
    }
    label_name = vector_string[0];
    truncated = std::atof(vector_string[1].c_str());
    occluded = std::atof(vector_string[2].c_str());
    alpha = std::atof(vector_string[3].c_str());
    xmin = std::atof(vector_string[4].c_str());
    ymin = std::atof(vector_string[5].c_str());
    xmax = std::atof(vector_string[6].c_str());
    ymax = std::atof(vector_string[7].c_str());
    dimension_1 = std::atof(vector_string[8].c_str());
    dimension_2 = std::atof(vector_string[9].c_str());
    dimension_3 = std::atof(vector_string[10].c_str());
    location_1 = std::atof(vector_string[11].c_str());
    location_2 = std::atof(vector_string[12].c_str());
    location_3 = std::atof(vector_string[13].c_str());
    rotation_y = std::atof(vector_string[14].c_str());
    if (label_name != "" || (xmin > 0 && ymin > 0 && xmax > xmin && ymax > ymin)) {
      std::vector<float> bbox_list = {truncated,  occluded,   alpha,       xmin,        ymin,
                                      xmax,       ymax,       dimension_1, dimension_2, dimension_3,
                                      location_1, location_2, location_3,  rotation_y};
      annotation.emplace_back(std::make_pair(label_name, bbox_list));
      label_index_[label_name] = 0;
    }
  }
  if (annotation.size() > 0) annotation_map_[path] = annotation;
  return Status::OK();
}

Status KITTIOp::LaunchThreadsAndInitOp() {
  if (tree_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("Pipeline init failed, Execution tree not set.");
  }
  RETURN_IF_NOT_OK(io_block_queues_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(wait_for_workers_post_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(
    tree_->LaunchWorkers(num_workers_, std::bind(&KITTIOp::WorkerEntry, this, std::placeholders::_1), "", id()));
  TaskManager::FindMe()->Post();
  RETURN_IF_NOT_OK(this->ParseImageIds());
  RETURN_IF_NOT_OK(this->ParseAnnotationIds());
  RETURN_IF_NOT_OK(this->InitSampler());
  return Status::OK();
}

Status KITTIOp::ReadImageToTensor(const std::string &path, const ColDescriptor &col, std::shared_ptr<Tensor> *tensor) {
  RETURN_IF_NOT_OK(Tensor::CreateFromFile(path, tensor));
  if (decode_ == true) {
    Status rc = Decode(*tensor, tensor);
    if (rc.IsError()) {
      RETURN_STATUS_UNEXPECTED("Invalid data, failed to decode image: " + path);
    }
  }
  return Status::OK();
}

Status KITTIOp::ReadAnnotationToTensor(const std::string &path, TensorRow *row) {
  Annotation annotation = annotation_map_[path];
  std::shared_ptr<Tensor> bbox, alpha, dimensions, location, occuluded, rotation_y, truncated, label;
  std::vector<float> bbox_data, alpha_data, dimensions_data, location_data, rotation_y_data, truncated_data;
  std::vector<uint64_t> occuluded_data;
  std::vector<int32_t> label_data;
  dsize_t bbox_num = 0;
  for (auto item : annotation) {
    if (label_index_.find(item.first) != label_index_.end()) {
      label_data.push_back(static_cast<int32_t>(label_index_[item.first]));
      CHECK_FAIL_RETURN_UNEXPECTED(
        item.second.size() == 14,
        "Invalid parameter, annotation only support 14 parameters, but got " + std::to_string(item.second.size()));

      std::vector<float> tmp_bbox = {(item.second)[3], (item.second)[4], (item.second)[5], (item.second)[6]};
      std::vector<float> tmp_dimensions = {(item.second)[7], (item.second)[8], (item.second)[9]};
      std::vector<float> tmp_location = {(item.second)[10], (item.second)[11], (item.second)[12]};
      bbox_data.insert(bbox_data.end(), tmp_bbox.begin(), tmp_bbox.end());
      dimensions_data.insert(dimensions_data.end(), tmp_dimensions.begin(), tmp_dimensions.end());
      location_data.insert(location_data.end(), tmp_location.begin(), tmp_location.end());
      alpha_data.push_back(static_cast<float>((item.second)[2]));
      truncated_data.push_back(static_cast<float>((item.second)[0]));
      occuluded_data.push_back(static_cast<uint64_t>(int64_t((item.second)[1])));
      rotation_y_data.push_back(static_cast<float>((item.second)[13]));
      bbox_num++;
    }
  }
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(label_data, TensorShape({bbox_num, 1}), &label));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(truncated_data, TensorShape({bbox_num, 1}), &truncated));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(occuluded_data, TensorShape({bbox_num, 1}), &occuluded));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(alpha_data, TensorShape({bbox_num, 1}), &alpha));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(bbox_data, TensorShape({bbox_num, 4}), &bbox));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(dimensions_data, TensorShape({bbox_num, 3}), &dimensions));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(location_data, TensorShape({bbox_num, 3}), &location));
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(rotation_y_data, TensorShape({bbox_num, 1}), &rotation_y));
  (*row) = TensorRow({std::move(label), std::move(truncated), std::move(occuluded), std::move(alpha), std::move(bbox),
                      std::move(dimensions), std::move(location), std::move(rotation_y)});
  return Status::OK();
}
Status KITTIOp::CountTotalRows(const std::string &dir, const std::string &task_mode, int64_t *count) {
  std::shared_ptr<KITTIOp> op;
  RETURN_IF_NOT_OK(Builder().SetDir(dir).SetUsage(task_mode).Build(&op));
  RETURN_IF_NOT_OK(op->ParseImageIds());
  RETURN_IF_NOT_OK(op->ParseAnnotationIds());
  *count = static_cast<int64_t>(op->image_ids_.size());
  return Status::OK();
}

#ifdef ENABLE_PYTHON
Status KITTIOp::GetClassIndexing(const std::string &dir, const std::string &task_mode,
                                 std::map<std::string, int32_t> *output_class_indexing) {
  std::shared_ptr<KITTIOp> op;
  RETURN_IF_NOT_OK(Builder().SetDir(dir).SetUsage(task_mode).Build(&op));
  RETURN_IF_NOT_OK(op->ParseImageIds());
  RETURN_IF_NOT_OK(op->ParseAnnotationIds());
  for (const auto label : op->label_index_) {
    (*output_class_indexing).insert(std::make_pair(label.first, label.second));
  }

  return Status::OK();
}

#endif

Status KITTIOp::ComputeColMap() {
  // Set the column name map (base class field)
  if (column_name_id_map_.empty()) {
    for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->column(i).name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

Status KITTIOp::GetClassIndexing(std::vector<std::pair<std::string, std::vector<int32_t>>> *output_class_indexing) {
  std::shared_ptr<KITTIOp> op;
  RETURN_IF_NOT_OK(Builder().SetDir(folder_path_).SetUsage(usage_).Build(&op));
  RETURN_IF_NOT_OK(op->ParseImageIds());
  RETURN_IF_NOT_OK(op->ParseAnnotationIds());
  for (const auto label : op->label_index_) {
    (*output_class_indexing).emplace_back(std::make_pair(label.first, std::vector<int32_t>(1, label.second)));
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
