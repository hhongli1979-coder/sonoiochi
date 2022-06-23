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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_SCHEDULING_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_SCHEDULING_H_

#include <list>
#include <vector>
#include <utility>
#include <memory>

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/eval.h"

namespace mindspore::opt::pgm {

struct ProcessingElement {
  size_t id;
  CoreType type;
  Time load;
  std::list<std::pair<Time, Time>> idle;
};

struct Interval {  // Thread-level information extracted by scheduling
  ThreadId id;
  Time start;
  Time end;
};

struct Assignment {  // Block-level information extracted by scheduling
  size_t processing_unit_id;
  size_t block_id;
  Time debut_time;
};

struct SchedulingInput {
  std::vector<std::shared_ptr<Thread>> threads;
  std::shared_ptr<Evaluator> evaluator;
};

struct SchedulingOutput {
  std::vector<Assignment> assignment;
  std::vector<Interval> thread_times;
  Time makespan;  // TODO(samuelbt) time maybe in float ? computed
};

using Selector = Algorithm<std::pair<PeId, Time>>;
using TaskSelector = Algorithm<Block>;
using Scheduler = Algorithm<SchedulingOutput, const SchedulingInput &>;

std::vector<std::pair<ThreadId, ThreadId>> ScheduleToDependencies(const SchedulingOutput &);

}  // namespace mindspore::opt::pgm
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_SCHEDULING_H_
