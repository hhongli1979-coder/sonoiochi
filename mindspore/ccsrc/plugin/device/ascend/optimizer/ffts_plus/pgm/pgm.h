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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_PGM_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_PGM_H_

#include <string>
#include <vector>
#include <memory>
#include <iostream>
#include <cstdint>

#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/cut.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/eval.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/scheduling.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/optimizer.h"

namespace mindspore::opt::pgm {

using SliceInformation = size_t;
using PolicyDb = FFTSKnowledgeLib;

// Entry point of PGM, it has and handles all the objects needed for the optimization.
class Pgm {
 public:
  Pgm() noexcept;
  explicit Pgm(const SliceInformation &);

  // Generate a policy for the graph passed in parameter returns the knowledge lib,
  // with the policy populated. The tune method is thread safe, nothing is mutated inside, can be called
  // concurrently.
  FFTSKnowledgeLibPtr Tune(const InputGraph &graph) const;

 private:
  Config config_;
  std::shared_ptr<Evaluator> evaluator_;
  std::vector<Pipeline> pipelines_;
  Statistic statistic_;
  SliceInformation slice_information_;
  void AddOptimizer(Optimizer &&);
};

}  // namespace mindspore::opt::pgm

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_PGM_H_
