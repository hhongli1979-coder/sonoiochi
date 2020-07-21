/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_TFLITE_DETECTION_POSTPROCESS_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_TFLITE_DETECTION_POSTPROCESS_H_

#include "csrc/op.h"

using namespace std;
namespace mindspore {
namespace predict_c {
class OpTFLiteDetectionPostProcess : public OpBase {
 public:
  OpTFLiteDetectionPostProcess(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                               const InnerContext *ctx, const OpDesc &desc);

  virtual ~OpTFLiteDetectionPostProcess() {}

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  void SelectDetectionsAboveScoreThreshold(const Vector<float> &values, const float threshold,
                                           Vector<float> *keep_values, Vector<int> *keep_indices);
  void DecreasingPartialArgSort(const float *values, int num_values, int num_to_sort, int *indices);
  float ComputeIntersectionOverUnion(const int i, const int j);
  void NonMaxSuppressionSingleClass(const Vector<float> &scores, Vector<int> *const selected,
                                    int _max_detections);
  void NonMaxFastHelper(const float *scores);

#if !defined(STRIP_UNACTIVE_FUNCTION)
  void NonMaxReguHelperImpl(const float *scores, int &size_of_sorted_indices,
                            Vector<int> &box_indices_after_regular_non_max_suppression,
                            Vector<float> &scores_after_regular_non_max_suppression);
  void NonMaxReguHelper(const float *scores);
#endif  // STRIP_UNACTIVE_FUNCTION

  void DecodeCenterSizeBoxes();
  void NonMaxSuppressionMultiClass();

  static constexpr int KTFLiteDetectionPostProcessInputNum = 3;
  static constexpr int KTFLiteDetectionPostProcessOutputNum = 4;

  const int kNumBoxLimit = 1000000;
  const int kNumCoordBox = 4;
  int num_boxes = 0;
  struct BoxCornerEncoding {
    float ymin;
    float xmin;
    float ymax;
    float xmax;
  };
  struct CenterSizeEncoding {
    float y;
    float x;
    float h;
    float w;
  };
  int g_NUM_ARGS;
  int g_max_detections;
  int g_max_classes_per_detection;
  int g_detections_per_class;
  int g_num_classes;
  float g_nms_score_threshold;
  float g_nms_iou_threshold;
  int g_y_scale;
  int g_x_scale;
  int g_h_scale;
  int g_w_scale;
  bool g_use_regular_nms;

  // input tensor's data
  Tensor *box_encodings = nullptr;
  Tensor *class_predictions = nullptr;
  Tensor *anchors = nullptr;

  // output tensor's data
  float *detection_boxes = nullptr;
  float *detection_classes = nullptr;
  float *detection_scores = nullptr;
  float *num_detections = nullptr;

  // Temporary tensors
  unique_ptr<float> decoded_boxes;
  unique_ptr<float> g_scores;
  unique_ptr<uint8_t> active_candidate;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_TFLITE_DETECTION_POSTPROCESS_H_
