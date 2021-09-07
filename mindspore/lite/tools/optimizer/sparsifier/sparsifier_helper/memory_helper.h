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
  float *outputs;
  size_t output_length;
};

struct teacher_stats {
  double mean;
  double stddev;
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
  std::unordered_map<std::string, float *> inputs_data_;
  float *one_iter_input_data_ = nullptr;
  float teacher_weight_mean_ = 0.0f;
  float teacher_weight_variance_ = 0.0f;
  float threshold_ = 0.0f;

 private:
  MemoryHelper() = default;
};
}  // namespace opt
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_MEMORY_HELPER_H_
