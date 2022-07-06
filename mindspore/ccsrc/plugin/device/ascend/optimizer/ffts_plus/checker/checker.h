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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_CHECKER_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_CHECKER_H_

#include <vector>
#include <string>
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/ffts_cut_plan.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"

namespace mindspore {
namespace opt {
void CheckAndUpdateCutPlan(const FFTSNodeInfo &node_info, const NodeCutPlanInfoPtr &node_cut_plan);

bool CheckNAxisCutTypeAndValue(const NodeCutPlanInfoPtr &node_cut_plan, FFTSNodeInfo *node_info);

bool CheckKnowledgeLibNodeInfo(const FFTSNodeInfo &node_info, const AnfNodePtr &node);

bool CheckSupportFormat(const std::vector<int64_t> &src_shape, const std::string &src_format,
                        const std::vector<int64_t> &dst_shape, const std::string &dst_format);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_CHECKER_H_
