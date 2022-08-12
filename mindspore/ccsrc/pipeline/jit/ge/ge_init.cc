/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/ge/ge_init.h"

#include <memory>
#include <vector>
#include <string>
#include <algorithm>

#include "utils/hash_map.h"
#include "ir/func_graph_cloner.h"
#include "pipeline/jit/parse/parse_base.h"
#include "pipeline/jit/resource.h"
#include "pipeline/jit/validator.h"
#include "pipeline/jit/remove_value_node_dup.h"
#include "include/common/utils/parallel_context.h"
#include "utils/log_adapter.h"
#include "pipeline/jit/pipeline_split.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/jit/static_analysis/auto_monad.h"
#include "frontend/optimizer/ge_irpass/ge/ge_specialized_prepare.h"
#include "frontend/optimizer/ge_irpass/ge/batchnorm_transform.h"
#ifdef WITH_BACKEND
#include "ps/util.h"
#include "ps/ps_context.h"
#endif

namespace mindspore {
namespace pipeline {
using OptPassGroupMap = opt::OptPassGroupMap;
using Optimizer = opt::Optimizer;

bool BatchNormTransformPass(const ResourcePtr &resource) {
  // Transform only work in train process;
  auto env_ge = common::GetEnv("MS_GE_TRAIN");
  if (env_ge != "1") {
    MS_LOG(INFO) << "no need transfer batch norm in inference process";
    return true;
  }
  MS_EXCEPTION_IF_NULL(resource);
  FuncGraphPtr func_graph = resource->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  opt::irpass::BatchNormTransform(func_graph, resource->manager());
  return true;
}

OptPassGroupMap GetSparseSoftmaxCrossEntropyWithLogitsSplitPass(const opt::irpass::OptimizeGEIRPassLib &irpass) {
  opt::OptPassConfig sparse_split = opt::OptPassConfig({irpass.sparse_softmax_cross_entropy_with_logits_});
  OptPassGroupMap map({{"sparse_split", sparse_split}});
  return map;
}

OptPassGroupMap GetAvgPoolGradForGEPass(const opt::irpass::OptimizeGEIRPassLib &irpass) {
  opt::OptPassConfig avg_pool_grad = opt::OptPassConfig({irpass.avg_pool_grad_for_ge_});
  OptPassGroupMap map({{"avg_pool_grad_for_ge", avg_pool_grad}});
  return map;
}

OptPassGroupMap GetDropoutForGEPass(const opt::irpass::OptimizeGEIRPassLib &irpass) {
  opt::OptPassConfig dropout = opt::OptPassConfig({
    irpass.dropout_for_ge_,
    irpass.dropout_grad_for_ge_,
  });
  OptPassGroupMap map({{"dropout_for_ge", dropout}});
  return map;
}

OptPassGroupMap GetLambForGEPass(const opt::irpass::OptimizeGEIRPassLib &irpass) {
  opt::OptPassConfig lamb = opt::OptPassConfig({irpass.lamb_for_ge_});
  OptPassGroupMap map({{"lamb_for_ge", lamb}});
  return map;
}

OptPassGroupMap GetClipByNormForGEPass(const opt::irpass::OptimizeGEIRPassLib &irpass) {
  opt::OptPassConfig clip_by_norm = opt::OptPassConfig({irpass.clip_by_norm_for_ge_});
  OptPassGroupMap map({{"clip_by_norm_for_ge", clip_by_norm}});
  return map;
}

void InitGeOpt(const ResourcePtr &resource, mindspore::HashMap<std::string, std::shared_ptr<Optimizer>> *g_pass_opts) {
  (*g_pass_opts)["sparse_split"] =
    Optimizer::MakeOptimizer("sparse_spilt", resource, GetSparseSoftmaxCrossEntropyWithLogitsSplitPass(irpass));
  (*g_pass_opts)["avg_pool_grad_for_ge"] =
    Optimizer::MakeOptimizer("avg_pool_grad_for_ge", resource, GetAvgPoolGradForGEPass(irpass));
  (*g_pass_opts)["dropout_for_ge"] = Optimizer::MakeOptimizer("dropout_for_ge", resource, GetDropoutForGEPass(irpass));
  (*g_pass_opts)["lamb_for_ge"] = Optimizer::MakeOptimizer("lamb_for_ge", resource, GetLambForGEPass(irpass));
  (*g_pass_opts)["clip_by_norm_for_ge"] =
    Optimizer::MakeOptimizer("clip_by_norm_for_ge", resource, GetClipByNormForGEPass(irpass));
}
}  // namespace pipeline
}  // namespace mindspore
