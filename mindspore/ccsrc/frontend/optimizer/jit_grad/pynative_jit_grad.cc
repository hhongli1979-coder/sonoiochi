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

#include "frontend/optimizer/jit_grad/pynative_jit_grad.h"

#include <string>
#include <vector>
#include <memory>
#include <utility>
#include <algorithm>
#include <set>
#include "pynative/pynative_utils.h"
#include "include/common/utils/primitive_utils.h"
#include "include/common/pynative/common_utils.h"
#include "pipeline/jit/ps/pass.h"
#include "ir/func_graph_cloner.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/structure_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "pipeline/jit/ps/pipeline.h"
#include "frontend/optimizer/fallback_rewriter.h"
#include "frontend/optimizer/jit_grad/bprop_generator.h"
#include "frontend/optimizer/jit_grad/compile_grad_graphs.h"

namespace mindspore {
namespace opt {
using BaseRefFuncPtr = std::shared_ptr<std::function<BaseRef(const VectorRef &)>>;
mindspore::HashMap<std::string, std::pair<FuncGraphPtr, FuncGraphPtr>> pass_grad_graph_;
mindspore::HashMap<std::string, pipeline::ResourcePtr> jit_forward_resource;

namespace {
BaseRef GetGraphResult(const FuncGraphPtr &fg, const VectorRef &arg_list, bool cache_hit,
                       const std::string &cache_key) {
  pipeline::ResourcePtr resource;
  const auto &it = jit_forward_resource.find(cache_key);
  if (it == jit_forward_resource.end()) {
    if (cache_hit) {
      MS_LOG(WARNING) << "Can not find cached resource for func graph: " << fg->ToString();
    }
    resource = std::make_shared<pipeline::Resource>();
    resource->set_func_graph(fg);
    auto manager = resource->manager();
    manager->AddFuncGraph(resource->func_graph(), true);
    (void)TaskEmitAction(resource);
    (void)ExecuteAction(resource);
    jit_forward_resource[cache_key] = resource;
  } else {
    resource = it->second;
  }
  BaseRefFuncPtr run = resource->GetResult(pipeline::kOutput).cast<BaseRefFuncPtr>();
  auto result = (*run)(arg_list);
  MS_LOG(INFO) << "Finish running funcgraph: " << fg->ToString() << " , result: " << result.ToString();
  return result;
}

// Helper function to handle forward result
py::object HandleForwardResult(const BaseRef &forward_result, const FuncGraphPtr &forward_fg,
                               const pynative::GradParamPtr &grad_param, bool need_reuse_forward_node) {
  MS_EXCEPTION_IF_NULL(forward_result);
  MS_EXCEPTION_IF_NULL(forward_fg);
  const auto &output = forward_fg->output();
  MS_EXCEPTION_IF_NULL(output);
  const auto &output_abs = output->abstract();
  MS_EXCEPTION_IF_NULL(output_abs);
  const auto forward_fg_str = forward_fg->ToString();
  if (!need_reuse_forward_node) {
    return pipeline::BaseRefToPyDataWithUserData(forward_result, output_abs);
  }
  grad_param->added_args.clear();
  if (utils::isa<VectorRef>(forward_result)) {
    MS_LOG(INFO) << "Run forward graph: " << forward_fg_str << " in sync pipeline mode.";
    auto vector_result = utils::cast<VectorRef>(forward_result);
    auto result = vector_result[kIndex0];
    VectorRef add_args(vector_result.begin() + 1, vector_result.end());
    grad_param->added_args = add_args;
    // {prim::kPrimMakeTuple, origin_forward_output, {prim::kPrimMakeTuple, reuse_cnode1, reuse_cnode2, ...}}
    auto tuple_output_abstract = output_abs->cast<abstract::AbstractTuplePtr>();
    if (tuple_output_abstract == nullptr || tuple_output_abstract->size() == 0) {
      MS_LOG(EXCEPTION) << "Invalid output abstract: " << output_abs->ToString();
    }
    const auto &node_abstracts = tuple_output_abstract->elements();
    return pipeline::BaseRefToPyDataWithUserData(result, node_abstracts[kIndex0]);
  } else {
    MS_LOG(INFO) << "Run forward graph: " << forward_fg_str << " in async pipeline mode.";
    auto py_forward_result = pipeline::BaseRefToPyDataWithUserData(forward_result, output_abs);
    py::tuple ret_tuple = py::cast<py::tuple>(py_forward_result);
    if (!py::isinstance<py::tuple>(ret_tuple) || !ret_tuple.size()) {
      MS_LOG(EXCEPTION) << "Forward output is not valid for fg: " << forward_fg_str
                        << " , output: " << py::str(py_forward_result);
    }
    std::transform(
      ret_tuple.begin() + 1, ret_tuple.end(), std::back_inserter(grad_param->added_args),
      [](const auto &element) { return parse::data_converter::PyObjToValue(py::cast<py::object>(element)); });
    return ret_tuple[kIndex0];
  }
}

void DumpGraphIR(const std::string &filename, const FuncGraphPtr &graph) {
#ifdef ENABLE_DUMP_IR
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->CanDump(kIntroductory)) {
    DumpIR(filename, graph);
  }
#endif
}

}  // namespace

std::pair<bool, FuncGraphPtr> GetBpropGraph(const pynative::GradParamPtr &grad_param) {
  MS_EXCEPTION_IF_NULL(grad_param);
  MS_EXCEPTION_IF_NULL(grad_param->op_grad_info);

  FuncGraphPtr bprop_fg = grad_param->bprop_fg;
  FuncGraphPtr forward_fg = grad_param->forward_fg;

  // Determine if forward result is needed, eg: second grad for high grad no need
  const bool need_forward_result = (grad_param->op_grad_info->out_value == nullptr);
  // Determine if forward node reuse is needed, first grad for high grad is ir_grad, no need reuse forward node
  const bool need_reuse_forward_node = need_forward_result && !grad_param->is_high_order;
  grad_param->graph_cache_key = grad_param->graph_cache_key + (grad_param->is_high_order ? ".high_order" : "");
  MS_LOG(INFO) << "Get Bprop from fprop, need forward result: " << need_forward_result
               << " , need reuse forward node: " << need_reuse_forward_node
               << " , is high order: " << grad_param->is_high_order << " , cache key: " << grad_param->graph_cache_key;

  // 1. Check cache for existing graphs
  const auto it = pass_grad_graph_.find(grad_param->graph_cache_key);
  bool cache_hit = it != pass_grad_graph_.end();
  if (cache_hit) {
    MS_LOG(DEBUG) << "Get ad grad graph by cache, cache key: " << grad_param->graph_cache_key;
    std::tie(forward_fg, bprop_fg) = it->second;
  }

  // 2. Execute forward graph if needed
  // Prepare argument list for graph execution
  VectorRef arg_list;
  std::transform(grad_param->op_grad_info->input_value.begin(), grad_param->op_grad_info->input_value.end(),
                 std::back_inserter(arg_list), [](const ValuePtr &value) { return value; });
  ValuePtr forward_output_value = grad_param->op_grad_info->out_value;
  if (need_forward_result) {
    DumpGraphIR("opt_forward.ir", forward_fg);
    MS_LOG(INFO) << "Start running forward graph.";
    auto forward_result = GetGraphResult(forward_fg, arg_list, cache_hit, grad_param->graph_cache_key);
    MS_LOG(INFO) << "Finish running forward graph.";
    py::object py_forward_result = HandleForwardResult(forward_result, forward_fg, grad_param, need_reuse_forward_node);
    MS_LOG(INFO) << "Run forward graph get result: " << py::str(py_forward_result);
    forward_output_value = parse::data_converter::PyObjToValue(py_forward_result);
    grad_param->op_grad_info->out_value = forward_output_value;
  }

  // 3. Update grad_param info about forward output value
  grad_param->args = arg_list;
  grad_param->jit_out_has_dict = forward_fg->has_flag(kHasDictOutput);

  // 4. Store forward_graph and bprop
  if (!cache_hit) {
    if (grad_param->is_jit_graph) {
      pass_grad_graph_[grad_param->graph_cache_key] = {forward_fg, bprop_fg};
    }
    DumpGraphIR("opt_backward.ir", bprop_fg);
  }
  return std::make_pair(cache_hit, bprop_fg);
}

void ClearGradCache() {
  pass_grad_graph_.clear();
  jit_forward_resource.clear();
  ClearInvalidViewDoutCheck();
}

void CheckBpropGraphHasInvalidDout(const std::string &cache_key, const std::vector<bool> &need_grads) {
  if (cache_key.empty()) {
    MS_LOG(ERROR) << "Empty cache_key, cannot checkout invalid dout";
    return;
  }
  InvalidDoutCheckExecute(cache_key, need_grads);
}

}  // namespace opt
}  // namespace mindspore
