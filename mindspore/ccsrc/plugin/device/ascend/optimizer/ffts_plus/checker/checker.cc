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

#include "plugin/device/ascend/optimizer/ffts_plus/checker/checker.h"
#include <functional>
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/shape_transform.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/slice_info.h"

namespace mindspore {
namespace opt {
void CheckAndUpdateCutPlan(const FFTSNodeInfo &node_info, const NodeCutPlanInfoPtr &node_cut_plan) {
  MS_EXCEPTION_IF_NULL(node_cut_plan);
  if (node_cut_plan->GetCutPlanNum() == 0) {
    MS_LOG(WARNING) << "No cut info for node " << node_cut_plan->node_name();
    return;
  }

  std::vector<CutPlan> new_cut_plan;
  std::vector<size_t> new_cut_size;
  for (size_t i = 0; i < node_cut_plan->GetCutPlanNum(); ++i) {
    size_t cur_max_cut = node_cut_plan->GetMaxCutNumOfCutPlan(i);
    if (cur_max_cut == 1) {
      continue;
    } else if (cur_max_cut == 0) {
      MS_LOG(WARNING) << "Get 0 cut in infer process for node " << node_cut_plan->node_name();
      continue;
    }

    CutPlan cut_plan;
    if (!node_cut_plan->GetCutPlan(i, &cut_plan)) {
      MS_LOG(WARNING) << "Get cut plan " << i << " for node [" << node_cut_plan->node_name() << "] failed.";
      continue;
    }
    auto iter = std::find(node_info.cut_type.begin(), node_info.cut_type.end(), i);
    if (iter == node_info.cut_type.end()) {
      MS_LOG(INFO) << "Current cut plan isn't in knowledgeslib cut type.";
      continue;
    }
    size_t cut_size = node_info.cut_value.at(iter - node_info.cut_type.begin());
    if (cur_max_cut >= cut_size) {
      // if current cut plan can already split the cut number, add the cut plan and break
      new_cut_plan.push_back(cut_plan);
      new_cut_size.push_back(cut_size);
      break;
    }
    new_cut_plan.push_back(cut_plan);
    new_cut_size.push_back(cur_max_cut);
  }
  node_cut_plan->UpdateCutPlansAndCuts(new_cut_plan, new_cut_size);
}

bool CheckNAxisCutTypeAndValue(const NodeCutPlanInfoPtr &node_cut_plan, FFTSNodeInfo *node_info) {
  MS_EXCEPTION_IF_NULL(node_cut_plan);
  MS_EXCEPTION_IF_NULL(node_info);
  // TODO(hs): only support n axis cut now?
  size_t max_cut = node_cut_plan->GetMaxCutNumOfNAxis();
  if (node_info->cut_value.size() == 0 || node_info->cut_value.size() != node_info->cut_type.size()) {
    return false;
  }
  auto value_iter = node_info->cut_value.begin();
  auto type_iter = node_info->cut_type.begin();
  for (; value_iter != node_info->cut_value.end();) {
    if ((*value_iter) > max_cut || (*type_iter) >= node_cut_plan->GetCutPlanNum()) {
      value_iter = node_info->cut_value.erase(value_iter);
      type_iter = node_info->cut_type.erase(type_iter);
    } else {
      value_iter++;
      type_iter++;
    }
  }
  return true;
}

void UpdateKonwledgeLibAndCutPlan(const FFTSKnowledgeLibPtr &knowledge_lib, const FFTSCutPlanInfo &graph_cut_plan) {
  for (const auto &node_cut_plan : graph_cut_plan) {
    FFTSNodeInfo node_info;
    if (!knowledge_lib->GetNodeInfo(node_cut_plan.first, &node_info)) {
      continue;
    }
    if (!CheckNAxisCutTypeAndValue(node_cut_plan.second, &node_info)) {
      continue;
    }
    knowledge_lib->SetNodeInfo(node_cut_plan.first, node_info);
    CheckAndUpdateCutPlan(node_info, node_cut_plan.second);
  }
}

bool CheckKnowledgeLibNodeInfo(const FFTSNodeInfo &node_info, const AnfNodePtr &node) {
  if (node_info.ffts_mode != ThreadMode::kThreadAuto && node_info.ffts_mode != ThreadMode::kThreadManual) {
    MS_LOG(WARNING) << "Unsupported ffts mode: " << node_info.ffts_mode << " with node " << node->fullname_with_scope();
    return false;
  }
  if (node_info.cut_value.empty()) {
    MS_LOG(INFO) << "Cut value list size is 0 for node " << node->fullname_with_scope();
    return false;
  }
  if (node_info.cut_type.size() != node_info.cut_value.size()) {
    MS_LOG(WARNING) << "Cut type list size " << node_info.cut_type.size() << " is not same with cut value list size "
                    << node_info.cut_value.size() << " for node " << node->fullname_with_scope();
    return false;
  }
  if (std::accumulate(node_info.cut_value.begin(), node_info.cut_value.end(), 1, std::multiplies<size_t>()) == 1) {
    MS_LOG(INFO) << "Total cut num is 1 for node " << node->fullname_with_scope();
    return false;
  }
  return true;
}

bool CheckSupportFormat(const std::vector<int64_t> &src_shape, const std::string &src_format,
                        const std::vector<int64_t> &dst_shape, const std::string &dst_format) {
  QueryParam src_param{src_format, src_shape.size()};
  QueryParam dst_param{dst_format, dst_shape.size()};
  bool ret = TuneShapeTransform::GetInstance().CheckSupportFormatMap(src_param, dst_param);
  return ret;
}
}  // namespace opt
}  // namespace mindspore
