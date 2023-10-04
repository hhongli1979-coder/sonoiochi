/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "perf.h"

namespace mindspore {
namespace jit {
namespace graph {

void OptPerf::AddDuration(double duration) {
  if (max_duration_ < duration) {
    max_duration_ = duration;
  }
  if (min_duration_ > duration) {
    min_duration_ = duration;
  }
  avg_duration_ = (avg_duration_ * total_count_ + duration) / (double)(total_count_ + 1);
  total_count_ += 1;
}

void OptPerf::GetStatistics(double &avg, double &max, double &min, int &cnt) {
  avg = avg_duration_;
  max = max_duration_;
  min = min_duration_;
  cnt = total_count_;
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore
