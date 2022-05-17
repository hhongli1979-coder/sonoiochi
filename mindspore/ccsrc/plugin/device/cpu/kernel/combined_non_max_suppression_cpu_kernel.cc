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
#include "plugin/device/cpu/kernel/combined_non_max_suppression_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
void alloc_zeros(float *arr, int arr_len) {
  for (int i = 0; i < arr_len; i++) {
    arr[i] = static_cast<float>(0.0);
  }
}

void alloc_zeros(int *arr, int arr_len) {
  for (int i = 0; i < arr_len; i++) {
    arr[i] = 0;
  }
}
constexpr char kKernelName[] = "CombinedNonMaxSuppression";
constexpr size_t kCombinedNonMaxSuppressionInputsNum = 6;
constexpr size_t kCombinedNonMaxSuppressionOutputsNum = 4;
constexpr size_t kInputIndex0 = 0;
constexpr size_t kInputIndex1 = 1;
constexpr size_t kInputIndex2 = 2;
constexpr size_t kInputIndex3 = 3;
constexpr size_t kInputIndex4 = 4;
constexpr size_t kInputIndex5 = 5;
constexpr size_t kInputIndex6 = 6;
constexpr size_t kInputIndex7 = 7;
constexpr size_t kInputIndex8 = 8;
constexpr size_t kInputIndex9 = 9;
constexpr size_t kInputIndex10 = 10;
constexpr size_t k1 = 1;
constexpr size_t k2 = 2;
constexpr size_t k3 = 3;
constexpr size_t k4 = 4;
constexpr int k_5 = 0.5;
}  // namespace

void CombinedNonMaxSuppressionCpuKernelMod::regular_input2buffer(std::vector<std::vector<float>> *boxes_buffer,
                                                                 std::vector<float> *box_src, const int class_idx) {
  /**
   * shape of box_src
   * box_src[num_boxes_*q_*4]
   * ways to visit box_src[i][class_idx][k] which stored by 1-dimension
   * box_src[i][class_idx][k]=box_src[i*q_*4+class_idx*4+k]
   */
  int sub_box_len1 = q_ * k4;
  int box_len2 = (class_idx << k2);
  for (int i = 0; i < num_boxes_; i++) {
    int box_len1 = i * sub_box_len1 + box_len2;
    if ((*box_src)[box_len1] > (*box_src)[box_len1 + k2]) {
      (*boxes_buffer)[i][0] = (*box_src)[box_len1 + k2];
      (*boxes_buffer)[i][kInputIndex2] = (*box_src)[box_len1 + 0];
    } else {
      (*boxes_buffer)[i][0] = (*box_src)[box_len1 + 0];
      (*boxes_buffer)[i][kInputIndex2] = (*box_src)[box_len1 + k2];
    }
    if ((*box_src)[box_len1 + kInputIndex1] > (*box_src)[box_len1 + k3]) {
      (*boxes_buffer)[i][kInputIndex1] = (*box_src)[box_len1 + k3];
      (*boxes_buffer)[i][kInputIndex3] = (*box_src)[box_len1 + k1];
    } else {
      (*boxes_buffer)[i][kInputIndex1] = (*box_src)[box_len1 + k1];
      (*boxes_buffer)[i][kInputIndex3] = (*box_src)[box_len1 + k3];
    }
  }
}

// Calculate the area ratio of the intersection of two squares
float CombinedNonMaxSuppressionCpuKernelMod::IOU(std::vector<std::vector<float>> *boxes_buffer, int i, int j) {
  std::vector<float> box_a = (*boxes_buffer)[i];
  std::vector<float> box_b = (*boxes_buffer)[j];
  float lx, ly, rx, ry;
  float w, h;
  float area;
  float area_a = (box_a[kInputIndex2] - box_a[0]) * (box_a[kInputIndex3] - box_a[kInputIndex1]);
  float area_b = (box_b[kInputIndex2] - box_b[0]) * (box_b[kInputIndex3] - box_b[kInputIndex1]);
  if (area_a <= 0 || area_b <= 0) {
    return 0.0;
  }
  lx = box_a[0] > box_b[0] ? box_a[0] : box_b[0];
  ly = box_a[kInputIndex1] > box_b[kInputIndex1] ? box_a[kInputIndex1] : box_b[kInputIndex1];
  rx = box_a[kInputIndex2] < box_b[kInputIndex2] ? box_a[kInputIndex2] : box_b[kInputIndex2];
  ry = box_a[kInputIndex3] < box_b[kInputIndex3] ? box_a[kInputIndex3] : box_b[kInputIndex3];
  w = rx > lx ? (rx - lx) : 0;
  h = ry > ly ? (ry - ly) : 0;
  area = w * h;
  return area / (area_a + area_b - area);
}

/**
 * if soft_nms_sigma_ > 0.0, soft_nms is used, means update by score=score*exp(scale*iou^2)
 * if soft_nms_sigma_ <= 0.0, nms is used, means delete it when iou > iou_threshold_
 * run non max suppression per bath per class
 */
void CombinedNonMaxSuppressionCpuKernelMod::non_max_suppression(std::vector<std::vector<float>> **boxes_buffer,
                                                                std::vector<float> *scores_buffer,
                                                                std::vector<int> &selected) {
  std::priority_queue<non_max_suppression_local::score_index> pq;
  for (int i = 0; i < num_boxes_; i++) {
    if ((*scores_buffer)[i] > score_threshold_) {
      pq.push(non_max_suppression_local::score_index(i, (*scores_buffer)[i], 0));
    }
  }

  float scale = static_cast<float>(0.0);
  bool is_soft_nms = soft_nms_sigma_ > static_cast<float>(0.0);
  if (is_soft_nms) {
    scale = static_cast<float>(-k_5) / soft_nms_sigma_;
  }

  float similarity;
  non_max_suppression_local::score_index next_si;

  while (static_cast<int>(selected.size()) < size_per_class_ && !pq.empty()) {
    next_si = pq.top();
    float original_score = next_si.score;
    pq.pop();
    bool should_hard_suppress = false;

    for (int j = static_cast<int>(selected.size() - 1); j >= next_si.suppress_begin_index; j--) {
      similarity = IOU(&boxes_buffer, next_si.box_index, selected[j]);
      if (is_soft_nms) {
        next_si.score *=
          similarity <= iou_threshold_ ? std::exp(scale * similarity * similarity) : static_cast<float>(0.0);
      }
      if (!is_soft_nms && similarity > iou_threshold_) {
        should_hard_suppress = true;
        break;
      }
      if (next_si.score <= score_threshold_) break;
    }

    next_si.suppress_begin_index = selected.size();
    if (!should_hard_suppress) {
      if (next_si.score == original_score) {
        selected.push_back(next_si.box_index);
        continue;
      }
      if (next_si.score > score_threshold_) {
        pq.push(next_si);
      }
    }
  }
}

void CombinedNonMaxSuppressionCpuKernelMod::nms_perclass(
  float *boxes, float *scores, std::vector<non_max_suppression_local::result_para> &sub_result_vec, int &result_size) {
  int k = 0;
  int box_idx;
  int boxe_len1;
  int sub_box_len1 = q_ * k4;
  int box_len2 = 0;
  std::vector<std::vector<float>> boxes_buffer(num_boxes_, std::vector<float>(k4));
  std::vector<float> scores_buffer(num_boxes_);
//  for (int i = 0; i < num_boxes_; i++) {
//    boxes_buffer[i] = std::vector<float>(k4);
//  }
  /**
   * shape of score and boxes
   * score[num_boxes_*num_class_]
   * boxes[num_boxes_*q_*4]
   */
  if (q_ == 1) {
    regular_input2buffer(&boxes_buffer, &boxes, 0);
  }
  for (int j = 0; j < num_class_; j++) {
    for (int i = 0; i < num_boxes_; i++) {
      scores_buffer[i] = scores[i * num_class_ + j];
    }
    if (q_ > 1) {
      regular_input2buffer(&boxes_buffer, &boxes, j);
      box_len2 = j * k4;
    }
    std::vector<int> selected;
    non_max_suppression(&boxes_buffer, &scores_buffer, selected);
    for (size_t i = 0; i < selected.size(); i++) {
      box_idx = selected[i];
      boxe_len1 = box_idx * sub_box_len1 + box_len2;
      sub_result_vec[k++] = {
        box_idx,
        scores_buffer[box_idx],
        j,
        {boxes[boxe_len1 + 0], boxes[boxe_len1 + 1], boxes[boxe_len1 + k2], boxes[boxe_len1 + k3]}};
    }
    result_size += selected.size();
  }
}

size_t CombinedNonMaxSuppressionCpuKernelMod::nms_perbath(float *boxes, float *scores, float *nmsed_boxes,
                                                          float *nmsed_scores, float *nmsed_class,
                                                          int *valid_detection) {
  alloc_zeros(nmsed_boxes, num_bath_ * num_detection_ * k4);
  alloc_zeros(nmsed_scores, num_bath_ * num_detection_);
  alloc_zeros(nmsed_class, num_bath_ * num_detection_);
  alloc_zeros(valid_detection, num_bath_);
  const float box_min = 0.0;
  const float box_max = 1.0;
  /**
   * shape of scores and boxes:
   * scores[num_bath_*num_boxes_*num_class_]
   * boxes[num_bath_*num_boxes_*q_*4]
   */
  int score_len2 = num_boxes_ * num_class_;
  int boxes_len2 = num_boxes_ * q_ * k4;
  auto shard_nms = [this, &boxes, &scores, score_len2, boxes_len2, &nmsed_boxes, &nmsed_scores, &nmsed_class,
                    &valid_detection, box_max, box_min](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      int per_detections = 0;
      int scores_index = 0;
      int result_size = 0;
      std::vector<non_max_suppression_local::result_para> result_vec(size_per_class_ * num_class_,
                                                                     {0, 0.0, 0, {0.0, 0.0, 0.0, 0.0}});
      nms_perclass(boxes + i * boxes_len2, scores + i * score_len2, result_vec, result_size);
      if (!pad_per_class_) {
        per_detections = std::min(result_size, max_total_size_);
      } else {
        per_detections = std::min(result_size, num_detection_);
      }
      std::sort(result_vec.begin(), result_vec.end(), non_max_suppression_local::result_cmp);
      scores_index = i * num_detection_;
      for (int k = 0; k < per_detections; k++) {
        if (clip_boxes_) {
          nmsed_boxes[(scores_index << k2) + 0] = std::max(std::min(result_vec[k].box_coord[0], box_max), box_min);
          nmsed_boxes[(scores_index << k2) + k1] = std::max(std::min(result_vec[k].box_coord[k1], box_max), box_min);
          nmsed_boxes[(scores_index << k2) + k2] = std::max(std::min(result_vec[k].box_coord[k2], box_max), box_min);
          nmsed_boxes[(scores_index << k2) + k3] = std::max(std::min(result_vec[k].box_coord[k3], box_max), box_min);
          nmsed_scores[scores_index] = result_vec[k].score;
          nmsed_class[scores_index] = static_cast<float>(result_vec[k].class_idx);
        } else {
          nmsed_boxes[(scores_index << k2) + 0] = result_vec[k].box_coord[0];
          nmsed_boxes[(scores_index << k2) + k1] = result_vec[k].box_coord[kInputIndex1];
          nmsed_boxes[(scores_index << k2) + k2] = result_vec[k].box_coord[kInputIndex2];
          nmsed_boxes[(scores_index << k2) + k3] = result_vec[k].box_coord[kInputIndex3];
          nmsed_scores[scores_index] = result_vec[k].score;
          nmsed_class[scores_index] = static_cast<float>(result_vec[k].class_idx);
        }
        scores_index++;
      }
      valid_detection[i] = per_detections;
    }
  };
  ParallelLaunchAutoSearch(shard_nms, num_bath_, this, &parallel_search_info_);
  return true;
}

void CombinedNonMaxSuppressionCpuKernelMod::CheckInput() {
  constexpr int kInputDimension0 = 4;
  if (input0_shape_.size() != kInputDimension0) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The boxes's dims must be 4 but got " << input0_shape_.size();
  }
  constexpr int kInputDimension1 = 3;
  if (input1_shape_.size() != kInputDimension1) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The scores's dims must be 3 but got " << input1_shape_.size();
  }
  if (input2_shape_.size() != 0) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The max_output_size_per_class's dims must be 0 but got "
                      << input1_shape_.size();
  }
  if (input3_shape_.size() != 0) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The max_total_size's dims must be 0 but got "
                      << input1_shape_.size();
  }
  if (input4_shape_.size() != 0) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The iou_threshold's dims must be 0 but got "
                      << input1_shape_.size();
  }
  if (input5_shape_.size() != 0) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The score_threshold's dims must be 0 but got "
                      << input1_shape_.size();
  }
  if (input0_shape_[0] != input1_shape_[0]) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The boxes's 1st dim is not same with the scores's 1st dim but got "
                      << input0_shape_[0] << " and " << input1_shape_[0];
  }
  if (input0_shape_[kInputIndex1] != input1_shape_[kInputIndex1]) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The boxes's 2nd dim is not same with the scores's 2nd dim but got "
                      << input0_shape_[kInputIndex1] << " and " << input1_shape_[kInputIndex1];
  }
  if (input0_shape_[kInputIndex2] != input1_shape_[kInputIndex2] && input0_shape_[kInputIndex2] != 1) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The boxes's 3rd dim is not same with the scores's 3rd dim or 1 but "
                      << "got " << input0_shape_[kInputIndex2];
  }
  if (input0_shape_[kInputIndex3] != k4) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The boxes's 4th dim is not equal to 4 but got "
                      << input0_shape_[kInputIndex3];
  }
}

void CombinedNonMaxSuppressionCpuKernelMod::CheckOutput() {
  constexpr int kOutputDimension0 = 3;
  constexpr int kOutputDimension1 = 2;
  constexpr int kOutputDimension2 = 2;
  constexpr int kOutputDimension3 = 1;
  if (output0_shape_.size() != kOutputDimension0) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The nmsed_boxes's dims must be 3 but got " << output0_shape_.size();
  }
  if (output1_shape_.size() != kOutputDimension1) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The nmsed_scores's dims must be 2 but got "
                      << output1_shape_.size();
  }
  if (output2_shape_.size() != kOutputDimension2) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The nmsed_classes's dims must be 2 but got "
                      << output2_shape_.size();
  }
  if (output3_shape_.size() != kOutputDimension3) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The valid_detection's dims must be 1 but got "
                      << output3_shape_.size();
  }
  if ((output0_shape_[0] != output1_shape_[0] || output0_shape_[0] != output2_shape_[0]) ||
      output0_shape_[0] != output3_shape_[0]) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The nmsed_boxes's 1st dim, nmsed_scores's 1st dim,"
                      << " nmsed_classes's 1st dim, valid_detection's 1st dim, need be same with each other, but got"
                      << " four as follows" << output0_shape_[0] << " and " << output1_shape_[0] << " and "
                      << output2_shape_[0] << " and " << output3_shape_[0];
  }
  if (output0_shape_[1] != output1_shape_[1] || output0_shape_[1] != output2_shape_[1]) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << "The nmsed_boxes's 2nd dim, nmsed_scores's 2nd dim, nmsed_classes's"
                      << " 2nd dim need be same with each other but got the three as follows" << output0_shape_[1]
                      << " and " << output1_shape_[1] << " and " << output2_shape_[1];
  }
  if (static_cast<int>(output0_shape_[0]) != num_bath_) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The nmsed_boxes's 1st dim need be same with the boxes's 1st dim"
                      << " but got " << output0_shape_[0];
  }
  if (static_cast<int>(output1_shape_[0]) != num_bath_) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The nmsed_scores's 1st dim need be same with the boxes's 1st dim";
                      << " but got " << output1_shape_[0];
  }
  if (static_cast<int>(output2_shape_[0]) != num_bath_) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The nmsed_classes's 1st dim need be same with the boxes's 1st dim"
                      << " but got " << output2_shape_[0];
  }
  if (static_cast<int>(output3_shape_[0]) != num_bath_) {
    MS_LOG(EXCEPTION) << "For " << kKernelName << " The valid_detection's 1st dim need be same with the boxes's 1st dim"
                      << " but got " << output3_shape_[0];
  }
}

void CombinedNonMaxSuppressionCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  node_wpt_ = kernel_node;
  input0_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input1_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kInputIndex1);
  input2_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kInputIndex2);
  input3_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kInputIndex3);
  input4_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kInputIndex4);
  input5_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kInputIndex5);
  soft_nms_sigma_ = 0.0;
  num_bath_ = static_cast<int>(input0_shape_[0]);
  num_boxes_ = static_cast<int>(input0_shape_[kInputIndex1]);
  q_ = static_cast<int>(input0_shape_[kInputIndex2]);
  num_class_ = static_cast<int>((input1_shape_[kInputIndex2]));
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);

  pad_per_class_ = false;
  clip_boxes_ = true;
  auto prim = common::AnfAlgo::GetCNodePrimitive(kernel_node);
  auto pad_per_class = prim->GetAttr("pad_per_class");
  auto clip_boxes = prim->GetAttr("clip_boxes");
  if (pad_per_class != nullptr) {
    pad_per_class_ = GetValue<bool>(pad_per_class);
  }
  if (clip_boxes != nullptr) {
    clip_boxes_ = GetValue<bool>(clip_boxes);
  }
  CHECK_KERNEL_INPUTS_NUM(input_num, kCombinedNonMaxSuppressionInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kCombinedNonMaxSuppressionOutputsNum, kernel_name_);
}

bool CombinedNonMaxSuppressionCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                   const std::vector<kernel::AddressPtr> &,
                                                   const std::vector<kernel::AddressPtr> &outputs) {
  float *boxes = reinterpret_cast<float *>(inputs[0]->addr);
  float *scores = reinterpret_cast<float *>(inputs[kInputIndex1]->addr);
  max_output_size_per_class_ = *(reinterpret_cast<int *>(inputs[kInputIndex2]->addr));
  max_total_size_ = *(reinterpret_cast<int *>(inputs[kInputIndex3]->addr));
  iou_threshold_ = *(reinterpret_cast<float *>(inputs[kInputIndex4]->addr));
  score_threshold_ = *(reinterpret_cast<float *>(inputs[kInputIndex5]->addr));
  float *nmsed_boxes = reinterpret_cast<float *>(outputs[kInputIndex0]->addr);
  float *nmsed_scores = reinterpret_cast<float *>(outputs[kInputIndex1]->addr);
  float *nmsed_class = reinterpret_cast<float *>(outputs[kInputIndex2]->addr);
  int *valid_detection = reinterpret_cast<int *>(outputs[kInputIndex3]->addr);
  if (pad_per_class_) {
    num_detection_ = std::min(max_total_size_, max_output_size_per_class_ * num_class_);
  } else {
    num_detection_ = max_total_size_;
  }
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', node_wpt_(kernel_node) is expired. Error no: " << node_ << ".";
  }
  std::vector<size_t> shape0 = {input0_shape_[0], static_cast<size_t>(num_detection_), 4};
  std::vector<size_t> shape1 = {input0_shape_[0], static_cast<size_t>(num_detection_)};
  std::vector<size_t> shape2 = {input0_shape_[0], static_cast<size_t>(num_detection_)};
  std::vector<size_t> shape3 = {input0_shape_[0]};
  common::AnfAlgo::SetOutputInferTypeAndShape(
    {kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeInt32}, {shape0, shape1, shape2, shape3},
    node_.get());
  output0_shape_ = AnfAlgo::GetOutputDeviceShape(node_, kInputIndex0);
  output1_shape_ = AnfAlgo::GetOutputDeviceShape(node_, kInputIndex1);
  output2_shape_ = AnfAlgo::GetOutputDeviceShape(node_, kInputIndex2);
  output3_shape_ = AnfAlgo::GetOutputDeviceShape(node_, kInputIndex3);
  size_per_class_ = max_output_size_per_class_ < num_boxes_ ? max_output_size_per_class_ : num_boxes_;
  CheckInput();
  CheckOutput();
  if (max_total_size_ <= 0) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " max_total_size_ must be > 0";
  }
  if (iou_threshold_ < 0 || iou_threshold_ > 1) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " iou_threshold_ must be in [0,1]";
  }
  if (static_cast<int>(output0_shape_[1]) != num_detection_) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " The nmsed_boxes's 2nd dims need be same with " << num_detection_;
  }
  if (static_cast<int>(output1_shape_[1]) != num_detection_) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " The nmsed_scores's 2nd dims need be same with " << num_detection_;
  }
  if (static_cast<int>(output2_shape_[1]) != num_detection_) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << " The nmsed_classes's 2nd dims need be same with " << num_detection_;
  }
  nms_perbath(boxes, scores, nmsed_boxes, nmsed_scores, nmsed_class, valid_detection);
  return true;
}
std::vector<KernelAttr> CombinedNonMaxSuppressionCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {
                     KernelAttr()
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeInt32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddInputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeFloat32)
                    .AddOutputAttr(kNumberTypeInt32),
  };

  return kernel_attr_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, CombinedNonMaxSuppression, CombinedNonMaxSuppressionCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
