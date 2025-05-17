/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_STATIC_ANALYSIS_PRIM_UTILS_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_STATIC_ANALYSIS_PRIM_UTILS_H_

#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <utility>

#include "utils/hash_map.h"
#include "pipeline/jit/ps/static_analysis/evaluator.h"
#include "pipeline/jit/ps/static_analysis/prim_to_function.h"
#include "abstract/ops/primitive_infer_map.h"
#include "ops/op_def.h"
#include "ops/ops_frontend_func_impl.h"
#include "include/common/visible.h"

namespace mindspore {
namespace abstract {
FRONTEND_EXPORT py::tuple PreparePyInputs(const AbstractBasePtrList &args);
FRONTEND_EXPORT AbstractBasePtr PyInferRes2Abstract(const PrimitivePyPtr &prim_py, const py::dict &output);

AnfNodePtrList GeneratePrimitiveDefaultArgs(const std::string &op_name, const std::vector<AnfNodePtr> &args_list,
                                            const std::vector<ops::OpInputArg> &op_args,
                                            const std::function<AbstractBasePtr(const AnfNodePtr &)> &eval_func,
                                            const FuncGraphPtr &graph);

void GetKeywordArgsMap(const AbstractBasePtr &input_abs, const std::vector<ops::OpInputArg> &op_args,
                       const AnfNodePtr &input, const FuncGraphPtr &graph, std::map<std::string, AnfNodePtr> *key_map);

std::shared_ptr<Functional> BuildMethodFunctional(const std::string &name);

bool IsGetAttrNode(const AnfNodePtr &op_node);

// Check whether type x is a subtype of model.
bool IsSubtype(const AbstractBasePtr x, const TypePtr model);
}  // namespace abstract
}  // namespace mindspore
#endif  //  MINDSPORE_CCSRC_PIPELINE_JIT_STATIC_ANALYSIS_PRIM_UTILS_H_
