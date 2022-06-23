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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_OPTIMIZER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_OPTIMIZER_H_

#include <string>
#include <memory>
#include <vector>

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/cut.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/scheduling.h"

namespace mindspore::opt::pgm {

class Level {};

struct Pipeline {
  using Cut2SchedulingInput = Algorithm<SchedulingInput, const CutOutput &, PreOptGraph &>;

  std::string name;
  std::unique_ptr<Cutter> cutting;
  std::unique_ptr<Cut2SchedulingInput> cut2schedule;
  std::unique_ptr<Scheduler> scheduling;
};

class Optimizer {
 public:
  // Returns the iteration step of the optimization
  int32_t Iteration();
  void Optimization();

  Optimizer(const Evaluator &evaluator, PreOptGraph pre_opt_graph, const Pipeline &pipeline)
      : evaluator_(evaluator),
        pipeline_(pipeline),
        iteration_(0),
        pog_(pre_opt_graph),
        policies_{pre_opt_graph.GetNumNodes()} {}

  // Get the policies for each node, populated if someone called Optimization, empty if not
  const std::vector<Policy> &Policies() const;
  const Pipeline &GetPipeline() const;

 private:
  const Evaluator &evaluator_;
  const Pipeline &pipeline_;
  int32_t iteration_;
  PreOptGraph pog_;
  std::vector<Policy> policies_;
};

};  // namespace mindspore::opt::pgm

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_OPTIMIZER_H_
