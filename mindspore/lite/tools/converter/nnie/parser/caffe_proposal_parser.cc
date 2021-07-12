/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "parser/caffe_proposal_parser.h"
#include <memory>
#include <vector>
#include "ops/custom.h"
#include "parser/caffe_proposal_attributes.h"

namespace mindspore {
namespace lite {
ops::PrimitiveC *CaffeProposalParser::Parse(const caffe::LayerParameter &proto, const caffe::LayerParameter &weight) {
  auto prim = std::make_unique<ops::Custom>();
  prim->set_type("Proposal");

  // set height and width of input to attributes.
  ProposalAttr *proposal_attr = ProposalAttr::GetProposalAttr();
  if (proposal_attr == nullptr) {
    MS_LOG(ERROR) << "The proposal_attr is nullptr.";
    return nullptr;
  }

  std::map<std::string, std::vector<uint8_t>> custom_attrs;
  std::string height_str = std::to_string(proposal_attr->GetProposalHeight());
  std::vector<uint8_t> input_height_attr(height_str.begin(), height_str.end());
  custom_attrs["image_height"] = input_height_attr;

  std::string width_str = std::to_string(proposal_attr->GetProposalWidth());
  std::vector<uint8_t> input_width_attr(width_str.begin(), width_str.end());
  custom_attrs["image_width"] = input_width_attr;

  int32_t id = proposal_attr->GetProposalId();
  std::string id_str = std::to_string(id);
  std::vector<uint8_t> proposal_id_attr(id_str.begin(), id_str.end());
  custom_attrs["proposal_id"] = proposal_id_attr;
  prim->set_attr(custom_attrs);
  proposal_attr->SetProposalId(++id);
  return prim.release();
}

CaffeNodeRegistrar g_caffeProposalParser("Proposal", new CaffeProposalParser());
CaffeNodeRegistrar g_caffePythonParser("Python", new CaffeProposalParser());
}  // namespace lite
}  // namespace mindspore
