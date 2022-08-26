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

#include "pipeline/jit/ge/ge_pass.h"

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
#include "frontend/optimizer/ge_irpass/ge_irpass.h"
#include "frontend/optimizer/ge_irpass/ge/ge_specialized_prepare.h"
#include "frontend/optimizer/ge_irpass/ge/batchnorm_transform.h"
#include "pipeline/jit/pass.h"
#ifdef WITH_BACKEND
#include "ps/util.h"
#include "ps/ps_context.h"
#endif

namespace mindspore {
namespace pipeline {
using OptPassGroupMap = opt::OptPassGroupMap;
using Optimizer = opt::Optimizer;

opt::OptPassConfig GetGeTensorArrayPass(const opt::irpass::OptimizeGEIRPassLib &irpass) {
  return opt::OptPassConfig({
    irpass.ge_tensor_array_add_flow_,
    irpass.ge_tensor_array_cast_index_,
  });
}

OptPassGroupMap GetGeSpecializedPhases() {
  opt::OptPassConfig ge_ta_size_group = opt::OptPassConfig(opt::irpass::GeTensorArrayPrepare());
  opt::irpass::OptimizeGEIRPassLib irpass;
  opt::OptPassConfig ge_tensor_array_passes = GetGeTensorArrayPass(irpass);
  OptPassGroupMap map({
    {"ge_ta_size_group", ge_ta_size_group},
    {"ge_ta_passes", ge_tensor_array_passes},
  });
  return map;
}

bool GeSpecializedPass(const ResourcePtr &resource) {
  // valid null ptr
  MS_EXCEPTION_IF_NULL(resource);
  FuncGraphPtr func_graph = resource->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  // get phases
  auto ge_specialized_map = GetGeSpecializedPhases();
  auto ge_specialized_opt = opt::Optimizer::MakeOptimizer("ge_specialized", resource, ge_specialized_map, true);
  (void)ge_specialized_opt->step(func_graph, false);
  return true;
}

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

bool SparseSplitPass(const ResourcePtr &resource) { return OptPassGroup(resource, "sparse_split"); }
bool AvgPoolGradForGEPass(const ResourcePtr &resource) { return OptPassGroup(resource, "avg_pool_grad_for_ge"); }
bool DropoutGradForGEPass(const ResourcePtr &resource) { return OptPassGroup(resource, "dropout_for_ge"); }
bool LambForGEPass(const ResourcePtr &resource) { return OptPassGroup(resource, "lamb_for_ge"); }
bool ClipByNormForGEPass(const ResourcePtr &resource) { return OptPassGroup(resource, "clip_by_norm_for_ge"); }

std::vector<PassItem> kGePasses = {{"simplify_data_structures", SimplifyDataStructuresPass},
                                   {"batchnorm_transform", BatchNormTransformPass},
                                   {"opt_a", OptPassAGroup},
                                   {"clean_after_opta", CleanAfterOptAPass},
                                   {"opt_b", OptPassBGroup},
                                   {"opt_control", ControlGroup},
                                   {"opt_prepare", PrepareGroup},
                                   {"sparse_split", SparseSplitPass},
                                   {"avg_pool_grad_for_ge", AvgPoolGradForGEPass},
                                   {"dropout_for_ge", DropoutGradForGEPass},
                                   {"lamb_for_ge", LambForGEPass},
                                   {"clip_by_norm_for_ge", ClipByNormForGEPass},
                                   {"cconv", CconvPass}};
}  // namespace pipeline
}  // namespace mindspore
