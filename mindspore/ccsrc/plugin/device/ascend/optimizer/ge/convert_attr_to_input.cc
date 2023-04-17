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

#include "plugin/device/ascend/optimizer/ge/convert_attr_to_input.h"

#include <memory>
#include <map>
#include <utility>
#include <string>

#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore::opt {
namespace {
typedef struct kAttrToInputInfo {
  std::string to_node_type_;
  std::vector<std::pair<std::string, string>> attr_input_info_;
} kAttrToInputInfo;
// old version node name | new version node name | {ori_attr_name, new_input_name}
static const std::map<std::string, kAttrToInputInfo> kNeedTransMap = {
  {"ArgMaxV2", {"ArgMaxV2", {{"axis", "dimension"}}}},
  {"ArgMin", {"ArgMin", {{"axis", "dimension"}}}},
  {"ResizeNearestNeighborV2", {"ResizeNearestNeighborV2", {{"size", "size"}}}},
  {"ResizeNearestNeighborV2Grad", {"ResizeNearestNeighborV2Grad", {{"size", "size"}}}},
  {"ResizeBilinearV2", {"ResizeBilinearV2", {{"size", "size"}}}},
  {"CropAndResize", {"CropAndResize", {{"crop_size", "crop_size"}}}},
  {"Conv2DBackpropInput", {"Conv2DBackpropInput", {{"input_sizes", "input_size"}}}},
  {"Conv2DBackpropFilter", {"Conv2DBackpropFilter", {{"filter_sizes", "filter_size"}}}},
  {"Conv3DTranspose", {"Conv3DTranspose", {{"input_size", "input_size"}}}},
  {"Conv3DBackpropFilter", {"Conv3DBackpropFilter", {{"filter_size", "filter_size"}}}},
  {"AvgPoolGrad", {"AvgPoolGrad", {{"x_origin", "orig_input_shape"}}}},
  {"AvgPool3DGrad", {"AvgPool3DGrad", {{"origin_input_shape", "orig_input_shape"}}}},
  {"SparseApplyFtrl", {"SparseApplyFtrl", {{"lr", "lr"}, {"l1", "l1"}, {"l2", "l2"}, {"lr_power", "lr_power"}}}},
  {"SparseApplyRMSProp", {"SparseApplyRMSProp", {{"rho", "rho"}, {"momentum", "momentum"}, {"epsilon", "epsilon"}}}},
  {"SparseApplyAdagrad", {"SparseApplyAdagrad", {{"lr", "lr"}}}},
  {"SparseApplyAdagradV2", {"SparseApplyAdagradV2", {{"lr", "lr"}, {"epsilon", "epsilon"}}}},
  {"ApplyAdamWithAmsgrad", {"ApplyAdamWithAmsgrad", {{"beta1", "beta1"}, {"beta2", "beta2"}, {"epsilon", "epsilon"}}}},
  {"ApplyAdagradV2", {"ApplyAdagradV2", {{"epsilon", "epsilon"}}}},
  {"ApplyRMSProp", {"ApplyRMSProp", {{"rho", "rho"}, {"momentum", "momentum"}, {"epsilon", "epsilon"}}}},
  {"SparseApplyAdadelta", {"SparseApplyAdadelta", {{"epsilon", "epsilon"}}}},
  {"SparseApplyFtrlV2",
   {"SparseApplyFtrlV2",
    {{"lr", "lr"}, {"l1", "l1"}, {"l2", "l2"}, {"l2_shrinkage", "l2_shrinkage"}, {"lr_power", "lr_power"}}}},
  {"Pad", {"Pad", {{"paddings", "paddings"}}}},
  {"BroadcastTo", {"BroadcastTo", {{"shape", "shape"}}}},
  {"ReduceAny", {"ReduceAny", {{"axis", "axes"}}}},
  {"ReduceSum", {"ReduceSum", {{"axis", "axes"}}}},
  {"ReduceAll", {"ReduceAll", {{"axis", "axes"}}}},
  {"ReduceMean", {"ReduceMean", {{"axis", "axes"}}}},
  {"ReduceMin", {"ReduceMin", {{"axis", "axes"}}}},
  {"ReduceMax", {"ReduceMax", {{"axis", "axes"}}}},
  {"ReduceProd", {"ReduceProd", {{"axis", "axes"}}}},
  {"Cumsum", {"Cumsum", {{"axis", "axis"}}}},
  {"Cumprod", {"Cumprod", {{"axis", "axis"}}}},
  {"Tile", {"Tile", {{"multiples", "multiples"}}}},
  {"OneHot", {"OneHot", {{"depth", "depth"}}}},
  {"GatherV2", {"GatherV2", {{"axis", "axis"}}}},
  {"ScatterNd", {"ScatterNd", {{"shape", "shape"}}}},
  {"StridedSlice", {"StridedSlice", {{"begin", "begin"}, {"end", "end"}, {"strides", "strides"}}}},
  {"UnsortedSegmentSum", {"UnsortedSegmentSum", {{"num_segments", "num_segments"}}}},
  {"UnsortedSegmentProd", {"UnsortedSegmentProd", {{"num_segments", "num_segments"}}}},
  {"ReverseV2", {"ReverseV2", {{"axis", "axis"}}}},
  {"InplaceAdd", {"InplaceAdd", {{"indices", "indices"}}}},
  {"InplaceSub", {"InplaceSub", {{"indices", "indices"}}}},
  {"InplaceUpdate", {"InplaceUpdate", {{"indices", "indices"}}}},
  {"UnsortedSegmentMax", {"UnsortedSegmentMax", {{"num_segments", "num_segments"}}}},
  {"Split", {"Split", {{"axis", "split_dim"}}}},
  {"Concat", {"Concat", {{"axis", "concat_dim"}}}},
  {"SplitV", {"SplitV", {{"size_splits", "size_splits"}, {"split_dim", "split_dim"}}}},
  {"Transpose", {"Transpose", {{"perm", "perm"}}}},
  {"SpaceToBatchND", {"SpaceToBatchND", {{"block_shape", "block_shape"}, {"paddings", "paddings"}}}},
  {"BatchToSpace", {"BatchToSpace", {{"crops", "crops"}}}},
  {"SpaceToBatch", {"SpaceToBatch", {{"paddings", "paddings"}}}},
  {"BatchToSpaceND", {"BatchToSpaceND", {{"block_shape", "block_shape"}, {"crops", "crops"}}}}};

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

const BaseRef ConvertAttrToInput::DefinePattern() const {
  VarPtr convert = std::make_shared<CondVar>(NeedConvert);
  VarPtr inputs = std::make_shared<SeqVar>();
  return VectorRef({convert, inputs});
}

const AnfNodePtr ConvertAttrToInput::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                             const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  MS_LOG(INFO) << "Begin to convert attr to input for node: " << node->DebugString();

  const auto &origin_prim = common::AnfAlgo::GetCNodePrimitive(node);
  MS_EXCEPTION_IF_NULL(origin_prim);
  const auto &item = kNeedTransMap.at(origin_prim->name());
  std::string new_prim_name = item.to_node_type_;
  auto attr_input_info = item.attr_input_info_;
  const auto &origin_attrs = origin_prim->attrs();
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  // Create new primitive and inherit the origin attributes.
  auto new_prim = std::make_shared<Primitive>(new_prim_name);
  MS_EXCEPTION_IF_NULL(new_prim);
  (void)new_prim->SetAttrs(origin_attrs);
  for (const auto &[ori_attr_name, input_name] : attr_input_info) {
    if (origin_attrs.count(ori_attr_name) == 0) {
      MS_LOG(WARNING) << "Origin primitive: " << origin_prim->name() << "has no attr : " << ori_attr_name
                      << ", so only update to new primitive: " << new_prim_name;
    } else {
      // Convert the specific attr to input and erase the specific attr.
      auto attr_value = new_prim->GetAttr(ori_attr_name);
      MS_EXCEPTION_IF_NULL(attr_value);
      auto new_value_node = std::make_shared<ValueNode>(attr_value);
      MS_EXCEPTION_IF_NULL(new_value_node);
      new_value_node->set_abstract(attr_value->ToAbstract());
      manager->AddEdge(cnode, new_value_node);
      new_prim->EraseAttr(ori_attr_name);
    }
  }
  // Update the primitive of cnode
  manager->SetEdge(cnode, kIndex0, std::make_shared<ValueNode>(new_prim));
  MS_LOG(INFO) << "End, new node: " << node->DebugString();
  return node;
}
}  // namespace mindspore::opt
