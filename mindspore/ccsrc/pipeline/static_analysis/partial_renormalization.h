/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef PIPELINE_STATIC_ANALYSIS_PARTIAL_RENORMALIZATION_H_
#define PIPELINE_STATIC_ANALYSIS_PARTIAL_RENORMALIZATION_H_

#include <memory>
#include <string>
#include <unordered_set>

#include "ir/anf.h"
#include "ir/manager.h"
#include "pipeline/static_analysis/static_analysis.h"
#include "pipeline/static_analysis/prim.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace abstract {
class PartialRenormalization : public AnalysisEngine {
 public:
  explicit PartialRenormalization(const FuncGraphManagerPtr &manager)
      : AnalysisEngine(GetPrimEvaluatorConstructors(), manager) {}
  void Renormalize();
};
}  // namespace abstract
}  // namespace mindspore

#endif  // PIPELINE_STATIC_ANALYSIS_PARTIAL_RENORMALIZATION_H_
