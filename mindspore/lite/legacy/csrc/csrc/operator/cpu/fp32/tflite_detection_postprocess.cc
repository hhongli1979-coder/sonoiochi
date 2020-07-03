/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "tflite_detection_postprocess.h"
#include "csrc/op_registry.h"

using namespace std;
namespace mindspore {
namespace predict_c {
OpTFLiteDetectionPostProcess::OpTFLiteDetectionPostProcess(const Vector<Tensor *> &inputs,
                                                           const Vector<Tensor *> &outputs, const OpDef &opDef,
                                                           const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpTFLiteDetectionPostProcessCreate");
  auto detectionPostProcessParam = opDef.attr_as_DetectionPostProcess();
  g_NUM_ARGS = inputs.size();  // todo(output)
  g_max_detections = detectionPostProcessParam->MaxDetections();
  g_max_classes_per_detection = detectionPostProcessParam->MaxClassesPreDetection();
  g_detections_per_class = detectionPostProcessParam->DetectionsPreClass();
  g_num_classes = detectionPostProcessParam->NumClasses();
  g_nms_score_threshold = detectionPostProcessParam->NmsScoreThreshold();
  g_nms_iou_threshold = detectionPostProcessParam->NmsIouThreshold();
  g_y_scale = detectionPostProcessParam->yScale();
  g_x_scale = detectionPostProcessParam->xScale();
  g_h_scale = detectionPostProcessParam->hScale();
  g_w_scale = detectionPostProcessParam->wScale();
  g_use_regular_nms = detectionPostProcessParam->UseRegularNms();
}

int OpTFLiteDetectionPostProcess::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != KTFLiteDetectionPostProcessInputNum) {
    MS_LOGE("OpTFLiteDetectionPostProcess should has %d inputs, actual : %zu", KTFLiteDetectionPostProcessInputNum,
            inputs.size());
    return RET_ERROR;
  }
  if (outputs.size() != KTFLiteDetectionPostProcessOutputNum) {
    MS_LOGE("OpTFLiteDetectionPostProcess should has %d inputs, actual : %zu", KTFLiteDetectionPostProcessOutputNum,
            inputs.size());
    return RET_ERROR;
  }

  int64_t numDetectedBoxes = g_max_classes_per_detection * g_max_detections;

  outputs[0]->SetDims({1, numDetectedBoxes, 4});
  outputs[0]->SetDataType(DataType_DT_FLOAT);

  outputs[1]->SetDims({1, numDetectedBoxes});
  outputs[1]->SetDataType(DataType_DT_FLOAT);

  outputs[2]->SetDims({1, numDetectedBoxes});
  outputs[2]->SetDataType(DataType_DT_FLOAT);

  outputs[3]->SetDims({1});
  outputs[3]->SetDataType(DataType_DT_FLOAT);
  return RET_OK;
}

int OpTFLiteDetectionPostProcess::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  num_boxes = static_cast<int>(inputs[0]->GetDims()[1]);
  if (num_boxes < 0 || num_boxes >= kNumBoxLimit) {
    return RET_ERROR;
  }

  // Temporary data
  decoded_boxes = unique_ptr<float>(new float[num_boxes * kNumCoordBox]);
  if (!decoded_boxes) {
    return RET_ERROR;
  }
  int g_scores_size = static_cast<int>(inputs[1]->GetDims()[1] * inputs[1]->GetDims()[2]);
  if (g_scores_size <= 0) {
    return RET_ERROR;
  }
  g_scores = unique_ptr<float>(new float[g_scores_size]);
  if (!g_scores) {
    return RET_ERROR;
  }
  int alloc_n;
  if (num_boxes < 0) {
    return RET_ERROR;
  } else if (num_boxes > kNumBoxLimit) {
    alloc_n = kNumBoxLimit;
  } else {
    alloc_n = num_boxes;
  }
  active_candidate = unique_ptr<uint8_t>(new uint8_t[alloc_n]);
  if (!active_candidate) {
    return RET_ERROR;
  }
  return RET_OK;
}

void OpTFLiteDetectionPostProcess::SelectDetectionsAboveScoreThreshold(const Vector<float> &values,
                                                                       const float threshold,
                                                                       Vector<float> *keep_values,
                                                                       Vector<int> *keep_indices) {
  for (size_t i = 0; i < values.size(); i++) {
    if (values[i] >= threshold) {
      keep_values->emplace_back(values[i]);
      keep_indices->emplace_back(i);
    }
  }
}

void OpTFLiteDetectionPostProcess::DecreasingPartialArgSort(const float *values, int num_values, int num_to_sort,
                                                            int *indices) {
  for (int i = 0; i < num_values; i++) {
    *indices++ = i;
  }
  indices -= num_values;
  std::partial_sort(indices, indices + num_to_sort, indices + num_values,
                    [&values](const int i, const int j) { return values[i] > values[j]; });
}

float OpTFLiteDetectionPostProcess::ComputeIntersectionOverUnion(const int i, const int j) {
  auto &box_i = reinterpret_cast<const BoxCornerEncoding *>(decoded_boxes.get())[i];
  auto &box_j = reinterpret_cast<const BoxCornerEncoding *>(decoded_boxes.get())[j];

  const float area_i = (box_i.ymax - box_i.ymin) * (box_i.xmax - box_i.xmin);
  const float area_j = (box_j.ymax - box_j.ymin) * (box_j.xmax - box_j.xmin);
  if (area_i <= 0 || area_j <= 0) {
    return 0.0;
  }
  const float intersection_ymin = std::max<float>(box_i.ymin, box_j.ymin);
  const float intersection_xmin = std::max<float>(box_i.xmin, box_j.xmin);
  const float intersection_ymax = std::min<float>(box_i.ymax, box_j.ymax);
  const float intersection_xmax = std::min<float>(box_i.xmax, box_j.xmax);
  const float intersection_area = std::max<float>(intersection_ymax - intersection_ymin, 0.0) *
                                  std::max<float>(intersection_xmax - intersection_xmin, 0.0);
  return intersection_area / (area_i + area_j - intersection_area);
}

void OpTFLiteDetectionPostProcess::NonMaxSuppressionSingleClass(const Vector<float> &scores,
                                                                Vector<int> *const selected, int _max_detections) {
  // Maximum detections should be positive.
  // nms_iou_threshold should be positive and should be less than 1.
  // threshold scores
  Vector<int> keep_indices;
  // with temporaries, esp for Vector<float>
  Vector<float> keep_scores;
  SelectDetectionsAboveScoreThreshold(scores, g_nms_score_threshold, &keep_scores, &keep_indices);

  int num_scores_kept = static_cast<int>(keep_scores.size());
  Vector<int> sorted_indices;
  sorted_indices.resize(static_cast<size_t>(num_scores_kept));
  DecreasingPartialArgSort(keep_scores.data(), num_scores_kept, num_scores_kept, sorted_indices.data());
  const int num_boxes_kept = num_scores_kept;

  const int output_size = std::min(num_boxes_kept, g_max_detections);

  selected->clear();

  int num_active_candidate = num_boxes_kept;
  uint8_t *active_box_candidate = active_candidate.get();
  for (int row = 0; row < num_boxes_kept; row++) {
    active_box_candidate[row] = 1;
  }

  for (int i = 0; i < num_boxes_kept; ++i) {
    if (output_size >= 0) {
      if (num_active_candidate == 0 || selected->size() >= static_cast<size_t>(output_size)) {
        break;
      }
    }
    if (active_box_candidate[i] == 1) {
      selected->push_back(keep_indices[sorted_indices[i]]);
      active_box_candidate[i] = 0;
      num_active_candidate--;
    } else {
      continue;
    }
    for (int j = i + 1; j < num_boxes_kept; ++j) {
      if (active_box_candidate[j] == 1) {
        float intersection_over_union =
          ComputeIntersectionOverUnion(keep_indices[sorted_indices[i]], keep_indices[sorted_indices[j]]);
        if (intersection_over_union > g_nms_iou_threshold) {
          active_box_candidate[j] = 0;
          num_active_candidate--;
        }
      }
    }
  }
}

void OpTFLiteDetectionPostProcess::NonMaxFastHelper(const float *scores) {
  const int num_classes_with_background = static_cast<int>(class_predictions->GetDims()[2]);
  // The row index offset is 1 if background class is included and 0 otherwise.
  int label_offset = num_classes_with_background - g_num_classes;
  const int num_categories_per_anchor = min(g_max_classes_per_detection, g_num_classes);
  int loop_cn = num_boxes;
  loop_cn = std::max(loop_cn, 0);
  loop_cn = std::min(loop_cn, kNumBoxLimit);
  Vector<float> max_scores(static_cast<size_t>(loop_cn));
  Vector<int> sorted_class_indices(static_cast<size_t>(loop_cn * g_num_classes));
  for (int row = 0; row < loop_cn; row++) {
    const float *box_scores = scores + row * num_classes_with_background + label_offset;
    int *class_indices = sorted_class_indices.data() + row * g_num_classes;
    DecreasingPartialArgSort(box_scores, g_num_classes, num_categories_per_anchor, class_indices);
    max_scores[static_cast<size_t>(row)] = box_scores[(class_indices[0])];
  }
  // Perform non-maximal suppression on max scores
  Vector<int> selected;
  NonMaxSuppressionSingleClass(max_scores, &selected, g_max_detections);
  // Allocate output tensors
  int output_box_index = 0;
  for (const auto &selected_index : selected) {
    const float *box_scores = scores + selected_index * num_classes_with_background + label_offset;
    const int *class_indices = sorted_class_indices.data() + selected_index * g_num_classes;
    for (int col = 0; col < num_categories_per_anchor; ++col) {
      int box_offset = num_categories_per_anchor * output_box_index + col;
      for (int i = 0; i < kNumCoordBox; ++i) {
        if (box_offset * kNumCoordBox + i < 0 || box_offset * kNumCoordBox + i >= kNumBoxLimit) {
          continue;
        }
        if (selected_index * kNumCoordBox + i < 0 || selected_index * kNumCoordBox + i >= num_boxes * kNumCoordBox) {
          continue;
        }
        detection_boxes[box_offset * kNumCoordBox + i] = decoded_boxes.get()[selected_index * kNumCoordBox + i];
      }
      // detection_classes
      detection_classes[box_offset] = static_cast<float>(class_indices[col]);
      // detection_scores
      detection_scores[box_offset] = box_scores[class_indices[col]];
      output_box_index++;
    }
  }
  *num_detections = static_cast<float>(output_box_index);
}

#if !defined(STRIP_UNACTIVE_FUNCTION)
void OpTFLiteDetectionPostProcess::NonMaxReguHelperImpl(const float *scores, int &size_of_sorted_indices,
                                                        Vector<int> &box_indices_after_regular_non_max_suppression,
                                                        Vector<float> &scores_after_regular_non_max_suppression) {
  int num_classes_with_background = class_predictions->GetDims()[2];
  int label_offset = num_classes_with_background - g_num_classes;
  const int num_detections_per_class = g_detections_per_class;
  // The row index offset is 1 if background class is included and 0 otherwise.
  // For each class, perform non-max suppression.
  Vector<float> class_scores(num_boxes);

  Vector<int> sorted_indices;
  sorted_indices.resize(g_max_detections);
  Vector<float> sorted_values;
  sorted_values.resize(g_max_detections);
  for (int col = 0; col < g_num_classes; col++) {
    for (int row = 0; row < num_boxes; row++) {
      // Get scores of boxes corresponding to all anchors for single class
      class_scores[row] = *(scores + row * num_classes_with_background + col + label_offset);
    }
    // Perform non-maximal suppression on single class
    Vector<int> selected;
    NonMaxSuppressionSingleClass(class_scores, &selected, num_detections_per_class);
    // Add selected indices from non-max suppression of boxes in this class
    int output_index = size_of_sorted_indices;
    for (const auto &selected_index : selected) {
      box_indices_after_regular_non_max_suppression[output_index] =
        (selected_index * num_classes_with_background + col + label_offset);
      scores_after_regular_non_max_suppression[output_index] = class_scores[selected_index];
      output_index++;
    }
    // Sort the max scores among the selected indices
    // Get the indices for top scores
    int num_indices_to_sort = std::min(output_index, g_max_detections);
    DecreasingPartialArgSort(scores_after_regular_non_max_suppression.data(), output_index, num_indices_to_sort,
                             sorted_indices.data());
    // Copy values to temporary Vectors
    for (int row = 0; row < num_indices_to_sort; row++) {
      int temp = sorted_indices[row];
      sorted_indices[row] = box_indices_after_regular_non_max_suppression[temp];
      sorted_values[row] = scores_after_regular_non_max_suppression[temp];
    }
    // Copy scores and indices from temporary Vectors
    for (int row = 0; row < num_indices_to_sort; row++) {
      box_indices_after_regular_non_max_suppression[row] = sorted_indices[row];
      scores_after_regular_non_max_suppression[row] = sorted_values[row];
    }
    size_of_sorted_indices = num_indices_to_sort;
  }
}

void OpTFLiteDetectionPostProcess::NonMaxReguHelper(const float *scores) {
  int size_of_sorted_indices = 0;
  Vector<int> box_indices_after_regular_non_max_suppression(num_boxes + g_max_detections);
  Vector<float> scores_after_regular_non_max_suppression(num_boxes + g_max_detections);
  int num_classes_with_background = class_predictions->GetDims()[2];
  int label_offset = num_classes_with_background - g_num_classes;

  NonMaxReguHelperImpl(scores, size_of_sorted_indices, box_indices_after_regular_non_max_suppression,
                       scores_after_regular_non_max_suppression);

  // Allocate output tensors
  for (int output_box_index = 0; output_box_index < g_max_detections; output_box_index++) {
    if (output_box_index < size_of_sorted_indices) {
      int anchor_index =
        static_cast<int>(box_indices_after_regular_non_max_suppression[output_box_index] / num_classes_with_background);
      const int class_index = box_indices_after_regular_non_max_suppression[output_box_index] -
                              anchor_index * num_classes_with_background - label_offset;
      const float selected_score = scores_after_regular_non_max_suppression[output_box_index];
      for (int i = 0; i < kNumCoordBox; ++i) {
        if (output_box_index * kNumCoordBox + i < 0 || output_box_index * kNumCoordBox + i >= kNumBoxLimit) {
          continue;
        }
        if (anchor_index * kNumCoordBox + i < 0 || anchor_index * kNumCoordBox + i >= num_boxes * kNumCoordBox) {
          continue;
        }
        detection_boxes[output_box_index * kNumCoordBox + i] = decoded_boxes.get()[anchor_index * kNumCoordBox + i];
      }
      // detection_classes
      detection_classes[output_box_index] = static_cast<float>(class_index);
      // detection_scores
      detection_scores[output_box_index] = selected_score;
    } else {
      for (int i = 0; i < kNumCoordBox; ++i) {
        if (output_box_index * kNumCoordBox + i < 0 || output_box_index * kNumCoordBox + i >= kNumBoxLimit) {
          continue;
        }
        detection_boxes[output_box_index * kNumCoordBox + i] = 0.0f;
      }
      // detection_classes
      detection_classes[output_box_index] = 0.0f;
      // detection_scores
      detection_scores[output_box_index] = 0.0f;
    }
  }
  *num_detections = size_of_sorted_indices;
  box_indices_after_regular_non_max_suppression.clear();
  scores_after_regular_non_max_suppression.clear();
}
#endif  // STRIP_UNACTIVE_FUNCTION

void OpTFLiteDetectionPostProcess::DecodeCenterSizeBoxes() {
  // Decode the boxes to get (ymin, xmin, ymax, xmax) based on the anchors
  int loop_cn;
  if (num_boxes < 0) {
    loop_cn = 0;
  } else if (num_boxes > kNumBoxLimit) {
    loop_cn = kNumBoxLimit;
  } else {
    loop_cn = num_boxes;
  }
  for (int idx = 0; idx < loop_cn; ++idx) {
    CenterSizeEncoding *box_centersize;
    CenterSizeEncoding *anchor;
    box_centersize = reinterpret_cast<CenterSizeEncoding *>(box_encodings->GetData()) + idx;
    anchor = reinterpret_cast<CenterSizeEncoding *>(anchors->GetData()) + idx;
    float ycenter = box_centersize->y / g_y_scale * anchor->h + anchor->y;
    float xcenter = box_centersize->x / g_x_scale * anchor->w + anchor->x;
    float half_h = 0.5f * static_cast<float>(exp(box_centersize->h / g_h_scale)) * anchor->h;
    float half_w = 0.5f * static_cast<float>(exp(box_centersize->w / g_w_scale)) * anchor->w;
    auto box = reinterpret_cast<BoxCornerEncoding *>(decoded_boxes.get()) + idx;
    box->ymin = ycenter - half_h;
    box->xmin = xcenter - half_w;
    box->ymax = ycenter + half_h;
    box->xmax = xcenter + half_w;
  }
}

void OpTFLiteDetectionPostProcess::NonMaxSuppressionMultiClass() {
  float *scores = (float *)(class_predictions->GetData());
#if !defined(STRIP_UNACTIVE_FUNCTION)  // todo
  if (g_use_regular_nms) {
    NonMaxReguHelper(scores);
  } else {
#endif  // STRIP_UNACTIVE_FUNCTION
    NonMaxFastHelper(scores);
#if !defined(STRIP_UNACTIVE_FUNCTION)
  }
#endif  // STRIP_UNACTIVE_FUNCTION
}

int OpTFLiteDetectionPostProcess::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  // input data
  box_encodings = inputs[0];
  class_predictions = inputs[1];
  anchors = inputs[2];

  // output data
  Tensor *detection_boxes_ = outputs[0];
  Tensor *detection_classes_ = outputs[1];
  Tensor *detection_scores_ = outputs[2];
  Tensor *num_detections_ = outputs[3];
  detection_boxes = reinterpret_cast<float *>(detection_boxes_->GetData());
  detection_classes = reinterpret_cast<float *>(detection_classes_->GetData());
  detection_scores = reinterpret_cast<float *>(detection_scores_->GetData());
  num_detections = reinterpret_cast<float *>(num_detections_->GetData());

  DecodeCenterSizeBoxes();
  NonMaxSuppressionMultiClass();
  return RET_OK;
}

OpBase *OpTFLiteDetectionPostProcessCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpTFLiteDetectionPostProcess(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpTFLiteDetectionPostProcess return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTFLiteDetectionPostProcess InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTFLiteDetectionPostProcess Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_DetectionPostProcess, OpTFLiteDetectionPostProcessCreate)
}  // namespace predict_c
}  // namespace mindspore
