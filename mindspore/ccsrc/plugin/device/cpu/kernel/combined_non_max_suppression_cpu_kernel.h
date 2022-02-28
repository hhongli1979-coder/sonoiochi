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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_COMBINED_NON_MAX_SUPPRESSION_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_COMBINED_NON_MAX_SUPPRESSION_CPU_KERNEL_H_
#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <queue>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"

namespace non_max_suppression_local {
struct score_index {
  int box_index;
  float score;
  int suppress_begin_index;
  score_index() {}
  score_index(int bi, float s, int sbi) : box_index(bi), score(s), suppress_begin_index(sbi) {}
  bool operator<(const score_index &b) const{
    return ((score < b.score) || (score == b.score)) && (box_index > b.box_index);
  }
};
struct result_para {
  int box_index;
  float score;
  int class_idx;
  float box_coord[4];
};

bool result_cmp(result_para a, result_para b) { return a.score > b.score; }
}  // namespace non_max_suppression_local

namespace mindspore {
namespace kernel {
class CombinedNonMaxSuppressionCpuKernelMod : public NativeCpuKernelMod {
 public:
  CombinedNonMaxSuppressionCpuKernelMod() = default;
  ~CombinedNonMaxSuppressionCpuKernelMod() override = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  size_t nms_perbath(CpuKernelContext& , float *, float *, float *, float *, float *, int *);
  void regular_input2buffer(float **, float *, const int);
  float IOU(float **, int , int);
  void non_max_suppression(float **, float *, std::vector<int> &);
  void nms_perclass(float *, float *, std::vector<non_max_suppression_local::result_para> &, int &);
  int num_bath_;
  int num_boxes_;
  int q_;
  int num_class_;
  // per batch size;
  int num_detection_;
  int max_total_size_;
  // The length of each type of selection defined by the user
  int max_output_size_per_class_;
  // Calculation num_detection length
  int size_per_class_;
  // When lower than a score_threshold, delete the relevant box
  float score_threshold_;
  // When it is higher than the threshold value, according to the soft_nms_sigma determines deletion or decay
  float iou_threshold_;
  float soft_nms_sigma_;
  bool pad_per_class_;
  bool clip_boxes_;
  std::vector<size_t> input0_shape_;
  std::vector<size_t> input1_shape_;
  std::vector<size_t> input2_shape_;
  std::vector<size_t> input3_shape_;
  std::vector<size_t> input4_shape_;
  std::vector<size_t> input5_shape_;
  std::vector<size_t> output0_shape_;
  std::vector<size_t> output1_shape_;
  std::vector<size_t> output2_shape_;
  std::vector<size_t> output3_shape_;
};

MS_REG_CPU_KERNEL(CombinedNonMaxSuppression,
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
                  CombinedNonMaxSuppressionCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_COMBINED_NON_MAX_SUPPRESSION_CPU_KERNEL_H_
