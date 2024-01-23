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
#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_ANALYZER_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_ANALYZER_H

#include <set>
#include <vector>
#include "pipeline/jit/pi/graph_capture/cfg.h"
#include "pipeline/jit/pi/graph_capture/abstract_object.h"
namespace mindspore {
namespace jit {
namespace graph {

class Graph;
class AbstractNode;
class ValueNode;
class CallNode;

class GraphParameterBuilder {
 public:
  static std::string Key(int, ValueNode *n);

  void Init(const std::vector<ValueNode *> &graph_inputs, ValueNode *vargs, ValueNode *kwargs);
  void Build(const std::unordered_map<ValueNode *, int> &locals);

  std::vector<ValueNode *> args_;
  std::vector<ValueNode *> globals_;
  std::vector<std::unique_ptr<Instr>> load_;  // load parameters and store parameters to global, for caller
  std::vector<std::unique_ptr<Instr>> dele_;  // delete global parameters, for caller
  std::vector<std::unique_ptr<Instr>> sort_;  // load global parameter and store to locals, for callee
  ValueNode *vargs_;
  ValueNode *kwargs_;

 private:
  void BuildVargs(const std::unordered_map<ValueNode *, int> &locals);
  void BuildKwVargs(const std::unordered_map<ValueNode *, int> &locals);
};

class GraphAnalyzer {
 public:
  // escaped_locals and captured.values do not intersect
  struct CapturedInfo {
    struct Info {
      // contains inputs and operations, used to find
      std::set<ValueNode *> values;
      // the inputs of operations
      std::vector<ValueNode *> inputs;
      // bytecode operations
      std::vector<ValueNode *> operations;
      // ordered outputs, used to restore stack and locals
      std::vector<ValueNode *> outputs;
    };

    /**
     * for captured inputs, it's parameters, maybe unordered.
     * for captured outputs, it's ordered by stack values and alive locals.
     */
    Info captured_;

    /**
     * for interpret inputs, it's ordered and same as original function.
     * if not break graph, outputs is return value, else outputs is ordered by stack values and alive locals.
     */
    Info interpret_;
    bool has_grad_ = false;
  };

  explicit GraphAnalyzer(Graph *g) : graph_(g) {}
  auto &GetCaptureInfo() { return info_; }
  const auto &GetCaptureInfo() const { return info_; }
  const auto &alive_locals() const { return alive_locals_; }
  const auto &param_info() const { return param_info_; }

  void Analyze();
  bool HasTensorOperation() const;
  bool NeedInterpret() const { return need_interpret_; }

 private:
  bool AnalyzeRecursive(Graph *g);
  bool AnalyzeCall(CallNode *);
  bool TryToCapture(AbstractNode *value);
  bool AddToCaptured(ValueNode *value);
  bool HandleCallableToGraph(AObject *f);
  void AddToEscaped(ValueNode *value);
  bool ProduceInterpretValue(ValueNode *v);
  void CollectInputs();
  void CleanCapturedValue();
  // UD analyze
  void UseDefAnalyze();
  std::vector<ValueNode *> GetAliveLocals(Graph *g);
  bool AnalyzeAliveLocals(std::vector<ValueNode *> aliveNodes);
  void ClearCapturedInfo();
  void CheckNeedInterpret();

  /**
   * collect inputs outputs for code generator
   * TODO:
   * do this when UD analyze
   */
  void InitNodeSet();

  /**
   * used to exclude unsupported parameter for graph.
   * generate rebuild operations for code generator.
   */
  void InitGraphInputs();

  Graph *graph_;
  CapturedInfo info_;

  /**
   * interpret outputs is stack values and alive local values.
   * alive_local use to restore local status if break graph, else unused.
   */
  std::vector<int> alive_locals_;

  /**
   * rebuild captured inputs. if input is unsupported as a parameter but can be accept as an AnfNode by graph.
   * such as dict of mixed mindspore.Tensor, mindspore.Parameters or other user-defined object, expand dict by interpret
   * operations, and rebuild by graph operations
   */
  std::unique_ptr<GraphParameterBuilder> param_info_;

  bool need_interpret_;
};

bool ValidateGraphParameters(ValueNode *i);

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_GRAPH_ANALYZER_H
