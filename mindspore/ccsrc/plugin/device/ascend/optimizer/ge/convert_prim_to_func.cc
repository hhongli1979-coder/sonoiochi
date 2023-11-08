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

#include "plugin/device/ascend/optimizer/ge/convert_prim_to_func.h"

#include <memory>
#include <vector>
#include <map>
#include <utility>
#include <string>

#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore::opt {
namespace {

using ConvertFunc = std::function<ValuePtr(ValuePtr)>;
struct AttrToInputInfo {
  std::string to_node_type;
  std::vector<std::pair<std::string, ConvertFunc>> attr_input_info;
};

static ValuePtr Convert(ValuePtr node) { return node; }

static ValuePtr ConvertAvgPool(ValuePtr node) {
  auto vals = GetValue<std::vector<int64_t>>(node);
  return MakeValue(std::vector<int64_t>(vals[kIndex2], vals[kIndex3]));
}

static ValuePtr ConvertDataFormat(ValuePtr node) {
  auto data_format = GetValue<std::string>(node);
  static const std::map<std::string, int64_t> data_formats_id = {{"NCHW", 0}, {"NHWC", 1}};
  int64_t data_format_id = data_formats_id.at(data_format);
  return MakeValue(data_format_id);
}

// old version node name | new version node name | {ori_attr_name, convert_func}
static const std::map<std::string, AttrToInputInfo> kNeedTransMap = {
  {"AvgPool",
   {"AvgPool",
    {{"ksize", ConvertAvgPool},
     {"strides", ConvertAvgPool},
     {"padding", ConvertAvgPool},
     {"data_format", ConvertDataFormat}}}},
  {"AvgPool1",
   {"AvgPool", {{"ksize", Convert}, {"strides", Convert}, {"padding", Convert}, {"data_format", Convert}}}}};

bool NeedConvert(const BaseRef &ref) {
  if (utils::isa<AnfNodePtr>(ref)) {
    auto node = utils::cast<AnfNodePtr>(ref);
    MS_EXCEPTION_IF_NULL(node);
    if (!IsValueNode<Primitive>(node)) {
      return false;
    }
    auto prim = GetValuePtr<Primitive>(node);
    MS_EXCEPTION_IF_NULL(prim);
    return kNeedTransMap.find(prim->name()) != kNeedTransMap.cend();
  }
  return false;
}
}  // namespace

const BaseRef ConvertPrimToFunc::DefinePattern() const {
  VarPtr convert = std::make_shared<CondVar>(NeedConvert);
  VarPtr inputs = std::make_shared<SeqVar>();
  return VectorRef({convert, inputs});
}

const AnfNodePtr ConvertPrimToFunc::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  const auto &origin_prim = common::AnfAlgo::GetCNodePrimitive(node);
  MS_EXCEPTION_IF_NULL(origin_prim);
  const auto &item = kNeedTransMap.at(origin_prim->name());
  std::string new_prim_name = item.to_node_type;
  auto attr_input_info = item.attr_input_info;
  const auto &origin_attrs = origin_prim->attrs();
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  // Create new primitive and inherit the origin attributes.
  auto new_prim = std::make_shared<Primitive>(new_prim_name);
  MS_EXCEPTION_IF_NULL(new_prim);
  MS_LOG(INFO) << "Begin to convert Primitive to Primitive_Func for node: " << node->DebugString()
               << "new name: " << new_prim_name;
  for (const auto &attr_item : attr_input_info) {
    if (origin_attrs.count(attr_item.first) == 0) {
      MS_LOG(WARNING) << "Origin primitive: " << origin_prim->name() << "has no attr : " << attr_item.first
                      << ", so only update to new primitive: " << new_prim_name;
    } else {
      // Convert the specific attr to input and erase the specific attr.
      auto attr_value = origin_prim->GetAttr(attr_item.first);
      MS_EXCEPTION_IF_NULL(attr_value);
      auto new_value = attr_item.second(attr_value);
      auto new_value_node = std::make_shared<ValueNode>(new_value);
      MS_EXCEPTION_IF_NULL(new_value_node);
      new_value_node->set_abstract(attr_value->ToAbstract());
      manager->AddEdge(cnode, new_value_node);
    }
  }
  // Update the primitive of cnode
  manager->SetEdge(cnode, kIndex0, std::make_shared<ValueNode>(new_prim));
  cnode->set_fullname_with_scope("");
  MS_LOG(INFO) << "End, new node: " << node->DebugString();
  return node;
}
}  // namespace mindspore::opt
