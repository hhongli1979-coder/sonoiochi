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

#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/match/exact_match/hash_node.h"
#include <vector>
#include <string>
#include <sstream>
#include <functional>
#include "utils/hash_map.h"
#include "utils/anf_utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
void HashNode::Init(const CNodePtr &node) { ExtractFeatures(node); }

void HashNode::ExtractFeatures(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  op_type_ = common::AnfAlgo::GetCNodeName(node);

  auto build_info = AnfAlgo::GetSelectKernelBuildInfo(node);
  input_dtypes_ = build_info->GetAllInputDeviceTypes();
  input_formats_ = build_info->GetAllInputFormats();
  auto input_num = AnfUtils::GetInputTensorNum(node);
  if (input_dtypes_.size() != input_num || input_formats_.size() != input_num) {
    MS_LOG(EXCEPTION) << "Node[" << node->fullname_with_scope()
                      << "] should have size of input_dtypes, input_formats equal to " << input_num
                      << ", but got input_dtypes size: " << input_dtypes_.size()
                      << ", input_formats size: " << input_formats_.size();
  }
  for (size_t i = 0; i < input_num; ++i) {
    input_shapes_.push_back(AnfAlgo::GetInputDeviceShapeForTbeBuild(node, i, input_formats_[i]));
  }
  output_dtypes_ = build_info->GetAllOutputDeviceTypes();
  output_formats_ = build_info->GetAllOutputFormats();
  auto output_num = AnfUtils::GetOutputTensorNum(node);
  if (output_dtypes_.size() != output_num || output_formats_.size() != output_num) {
    MS_LOG(EXCEPTION) << "Node[" << node->fullname_with_scope()
                      << "] should have size of output_dtypes, output_formats equal to " << output_num
                      << ", but got output_dtypes size: " << output_dtypes_.size()
                      << ", output_formats size: " << output_formats_.size();
  }
  for (size_t i = 0; i < output_num; ++i) {
    output_shapes_.push_back(AnfAlgo::GetOutputDeviceShapeForTbeBuild(node, i, output_formats_[i]));
  }
}

void HashNode::SetNodeId(uint32_t id) { id_ = id; }

std::string HashNode::SerializeFeatures(bool use_id) const {
  std::ostringstream features;
  if (use_id) {
    features << id_;
  }
  features << op_type_;
  features << input_dtypes_;
  features << input_shapes_;
  features << input_formats_;
  features << output_dtypes_;
  features << output_shapes_;
  features << output_formats_;
  return features.str();
}

size_t HashNode::Hash(bool use_id) const {
  std::string features = SerializeFeatures(use_id);
  return std::hash<std::string>()(features);
}
}  // namespace opt
}  // namespace mindspore
