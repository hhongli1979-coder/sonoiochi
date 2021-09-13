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

#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_MEMORY_HELPER_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_MEMORY_HELPER_H_
#include <base/base.h>
namespace mindspore {
namespace opt {
struct sparsify_nodes {
  AnfNodePtr weights;
  std::vector<float> inter_input;
  std::vector<float> inter_output;
  std::vector<int> inter_input_shape;
  std::vector<int> inter_output_shape;
};

struct teacher_stats {
  double mean;
  double stddev;
};

struct adam_stats {
  std::vector<float> mt_w;
  std::vector<float> vt_w;
  std::vector<float> mt_b;
  std::vector<float> vt_b;
};


class MemoryHelper {
 public:
  ~MemoryHelper();
  MemoryHelper(const MemoryHelper &) = delete;
  MemoryHelper &operator=(const MemoryHelper &) {
    return get_instance();
  };
  static MemoryHelper &get_instance() {
    static MemoryHelper instance;
    return instance;
  }

  FuncGraphPtr teacher_graph_ = nullptr;
  FuncGraphPtr student_graph_ = nullptr;
  std::unordered_map<std::string, sparsify_nodes> student_sparsify_nodes_;
  std::unordered_map<std::string, sparsify_nodes> teacher_sparsify_nodes_;
  std::unordered_map<std::string, teacher_stats> teacher_node_stats;
  std::unordered_map<std::string, adam_stats> student_adam_stats;
  std::unordered_map<std::string, float *> inputs_data_;
  float *one_iter_input_data_ = nullptr;
  float threshold_ = 0.0f;
  float beta1 = 0.9;
  float beta2 = 0.999;
  float eps = 1e-6;
  float learning_rate = 1e-4;

 private:
  MemoryHelper() = default;
};
}  // namespace opt
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_MEMORY_HELPER_H_
