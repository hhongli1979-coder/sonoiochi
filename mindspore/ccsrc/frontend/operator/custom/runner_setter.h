/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_RUNNER_SETTER_H_
#define MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_RUNNER_SETTER_H_

#include "ms_extension/graph/graph_extension.h"
#include "ms_extension/common/utils.h"
#include "include/common/visible.h"
#include "ir/anf.h"
#include "ir/value.h"
#include <map>
#include <string>
#include <mutex>
#include <utility>
namespace ms::graph {
using PrimitivePtr = mindspore::PrimitivePtr;

class RunnerHolder : public mindspore::Value {
 public:
  RunnerHolder(GraphRunnerPtr runner) : runner_(std::move(runner)){};
  ~RunnerHolder() = default;
  bool operator==(const Value &other) const override;
  GraphRunnerPtr value() { return runner_; }

 private:
  GraphRunnerPtr runner_;
};

class FRONTEND_EXPORT RunnerSetter {
 public:
  static RunnerSetter &GetInstance();
  RunnerSetter(const RunnerSetter &) = delete;
  RunnerSetter &operator=(const RunnerSetter &) = delete;
  void SetRunner(const GraphRunnerPtr &runner);
  void SetPrim(const PrimitivePtr &prim) { prim_ = prim; }
  std::mutex mutex_;

 private:
  RunnerSetter() {}
  PrimitivePtr prim_;
};

using RunnerHolderPtr = std::shared_ptr<RunnerHolder>;
}  // namespace ms::graph
#endif  // MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_RUNNER_SETTER_H_
