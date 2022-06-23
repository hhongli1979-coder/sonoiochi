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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_EVAL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_EVAL_H_

#include <vector>
#include <cstdint>

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"

namespace mindspore::opt::pgm {

class Evaluator {
  FFTSAbstractModel ffts_abstract_model_;

 public:
  double EvaluateMem(const std::vector<PreOptNode> &ponl, uint32_t windows_size, uint32_t thread_size) const;
  double EvaluateContext(const std::vector<PreOptNode> &ponl, uint32_t windows_size, uint32_t thread_size) const;
  double EvaluatePerf() const;
  double Evaluate(const PreOptGraph &pog) const;

  explicit Evaluator(FFTSAbstractModel ffts_abstract_model) : ffts_abstract_model_(ffts_abstract_model) {}

  const FFTSAbstractModel &GetFFTSAbstractModel() const { return this->ffts_abstract_model_; }
};

class Statistic {
  int32_t peak_mem_size_;
  int32_t total_mem_size_;

 public:
  void UpdatePeakMemSize(const PreOptGraph &pre_opt_graph);
  void UpdateTotalMemSize(const PreOptGraph &pre_opt_graph);
  void UpdateMem(const PreOptGraph &pre_opt_graph);

  int32_t getPeakMemSize() const;
  int32_t getTotalMemSize() const;
};

}  // namespace mindspore::opt::pgm

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_EVAL_H_
