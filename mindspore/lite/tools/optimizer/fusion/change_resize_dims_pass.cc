/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#define USE_DEPRECATED_API
#include "tools/optimizer/fusion/change_resize_dims_fusion.h"
#include "ops/resize.h"
#include "ops/op_utils.h"
#include "src/common/utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/core/ops/lite_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "ops/op_utils.h"
#include "ops/space_to_batch.h"
#include "ops/space_to_batch_nd.h"
#include "ops/space_to_depth.h"
#include "nnacl/op_base.h"
#include "src/common/log_util.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/auto_generate/gen_lite_ops.h"
#include "ops/squeeze.h"
#include "ops/fusion/mul_fusion.h"
#include "ops/unsqueeze.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kResizeInputIndex_1 = 1;
constexpr size_t kResizeInputIndex_2 = 2;
constexpr size_t kFirstDimIndex = 0;
constexpr size_t kResizeInputDim_3 = 3;
constexpr size_t kResizeInputDim_5 = 5;

}  // namespace

CNodePtr CreateBeforeReshapeNode(const FuncGraphPtr &func_graph, const CNodePtr cnode /*resize cnode*/) {
  auto reshape_prim_c = mindspore::prim::kPrimReshape;
  if (reshape_prim_c == nullptr) {
    MS_LOG(WARNING) << "reshape_prim_c is nullptr.";
    return nullptr;
  }

  std::vector<int32_t> shape = {1, -1, 0, 0, 0};

  AnfNodePtr shape_node = BuildIntVecParameterNode(func_graph, shape, cnode->fullname_with_scope() + "_shape_1");
  if (shape_node == nullptr) {
    MS_LOG(WARNING) << "shape_node is nullptr.";
    return nullptr;
  }
  auto inputs = {cnode->input(1), shape_node};
  auto reshape_node = func_graph->NewCNode(reshape_prim_c, inputs);
  if (reshape_node == nullptr) {
    MS_LOG(ERROR) << "new reshape cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  reshape_node->set_fullname_with_scope(cnode->fullname_with_scope() + "_reshape_1");
  if (cnode->abstract() != nullptr) {
    reshape_node->set_abstract(cnode->abstract()->Clone());
  }
  MS_LOG(INFO) << "create reshape node end.";
  return reshape_node;
}

CNodePtr CreateSqueezeCnode(const FuncGraphPtr &func_graph, const CNodePtr cnode /*before_reshape*/) {
  auto squeeze_prim = std::make_unique<ops::Squeeze>();
  if (squeeze_prim == nullptr) {
    MS_LOG(ERROR) << "new flatten prim failed, flatten_prim is nullptr!";
    return nullptr;
  }
  squeeze_prim->set_axis({0});

  auto squeeze_prim_c = squeeze_prim->GetPrim();
  if (squeeze_prim_c == nullptr) {
    MS_LOG(WARNING) << "squeeze_prim_c is nullptr.";
    return nullptr;
  }
  std::vector<AnfNodePtr> inputs = {cnode};
  auto squeeze_node = func_graph->NewCNode(squeeze_prim_c, inputs);
  if (squeeze_node == nullptr) {
    MS_LOG(ERROR) << "new squeeze cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  squeeze_node->set_fullname_with_scope(cnode->fullname_with_scope() + "_squeeze_1");
  if (cnode->abstract() != nullptr) {
    squeeze_node->set_abstract(cnode->abstract()->Clone());
  }
  MS_LOG(INFO) << "create squeeze node end.";
  return squeeze_node;
}

CNodePtr CreateResizeCNodeFor5D(const FuncGraphPtr &func_graph, const CNodePtr resize_cnode,
                                const CNodePtr squeeze_cnode) {
  auto resize_prim_c = mindspore::prim::kPrimResize;
  if (resize_prim_c == nullptr) {
    MS_LOG(WARNING) << "resize_prim_c is nullptr.";
    return nullptr;
  }
  ValueNodePtr value_node = resize_cnode->input(0)->cast<ValueNodePtr>();
  PrimitivePtr src_prim = GetValueNode<PrimitivePtr>(value_node);
  resize_prim_c->SetAttrs(src_prim->attrs());
  (void)resize_prim_c->AddAttr(ops::kFormat, MakeValue<int64_t>(NHWC));
  std::vector<float> shape = {2, 2};
  AnfNodePtr shape_node =
    BuildFloatVecParameterNode(func_graph, shape, squeeze_cnode->fullname_with_scope() + "_shape");
  if (shape_node == nullptr) {
    MS_LOG(WARNING) << "shape_node is nullptr.";
    return nullptr;
  }
  std::vector<AnfNodePtr> inputs = {squeeze_cnode, shape_node};
  auto new_resize_cnode = func_graph->NewCNode(resize_prim_c, inputs);
  if (new_resize_cnode == nullptr) {
    MS_LOG(ERROR) << "new reshape cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  new_resize_cnode->set_fullname_with_scope(squeeze_cnode->fullname_with_scope() + "_new_resize");
  if (squeeze_cnode->abstract() != nullptr) {
    new_resize_cnode->set_abstract(squeeze_cnode->abstract()->Clone());
  }
  MS_LOG(INFO) << "create reshape node end.";
  return new_resize_cnode;
}

CNodePtr CreateShapeCNode(const FuncGraphPtr &func_graph, const CNodePtr resize_cnode) {
  auto shape_prim_c = mindspore::prim::kPrimShape;
  if (shape_prim_c == nullptr) {
    MS_LOG(WARNING) << "resize_prim_c is nullptr.";
    return nullptr;
  }
  std::vector<AnfNodePtr> inputs = {resize_cnode->input(1)};
  auto shape_cnode = func_graph->NewCNode(shape_prim_c, inputs);
  if (shape_cnode == nullptr) {
    MS_LOG(ERROR) << "new reshape cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  shape_cnode->set_fullname_with_scope(shape_cnode->fullname_with_scope() + "_shape_2");
  if (resize_cnode->abstract() != nullptr) {
    shape_cnode->set_abstract(resize_cnode->abstract()->Clone());
  }
  MS_LOG(INFO) << "create reshape node end.";
  return shape_cnode;
}

CNodePtr CreateGatherCNode(const FuncGraphPtr &func_graph, const CNodePtr shape_node) {
  auto prim_c = mindspore::prim::kPrimGather;
  if (prim_c == nullptr) {
    MS_LOG(WARNING) << "prim_c is nullptr.";
    return nullptr;
  }

  auto indices_node = BuildIntVecParameterNode(func_graph, {3, 4}, shape_node->fullname_with_scope() + "_indices");
  if (indices_node == nullptr) {
    MS_LOG(ERROR) << "make indices node failed.";
    return nullptr;
  }
  auto axis_node = BuildIntVecParameterNode(func_graph, {0}, shape_node->fullname_with_scope() + "_axis");
  if (axis_node == nullptr) {
    MS_LOG(ERROR) << "make indices node failed.";
    return nullptr;
  }
  auto cnode = func_graph->NewCNode(prim_c, {shape_node, indices_node, axis_node});
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "new reshape cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  cnode->set_fullname_with_scope(shape_node->fullname_with_scope() + "_gather_11");
  if (shape_node->abstract() != nullptr) {
    cnode->set_abstract(shape_node->abstract()->Clone());
  }
  MS_LOG(INFO) << "create reshape node end.";
  return cnode;
}

CNodePtr CreateAfterReshapeNode(const FuncGraphPtr &func_graph, const CNodePtr cnode, const CNodePtr shape_node) {
  auto reshape_prim_c = mindspore::prim::kPrimReshape;
  if (reshape_prim_c == nullptr) {
    MS_LOG(WARNING) << "reshape_prim_c is nullptr.";
    return nullptr;
  }
  std::vector<AnfNodePtr> inputs = {cnode, shape_node};
  auto reshape_node = func_graph->NewCNode(reshape_prim_c, inputs);
  if (reshape_node == nullptr) {
    MS_LOG(ERROR) << "new reshape cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  reshape_node->set_fullname_with_scope(cnode->fullname_with_scope() + "_reshape_after_1");
  if (cnode->abstract() != nullptr) {
    reshape_node->set_abstract(cnode->abstract()->Clone());
  }
  MS_LOG(INFO) << "create reshape node end.";
  return reshape_node;
}

CNodePtr CreateMulNode(const FuncGraphPtr &func_graph, const CNodePtr input_cnode) {
  auto prim_c = mindspore::prim::kPrimMulFusion;
  if (prim_c == nullptr) {
    MS_LOG(WARNING) << "prim_c is nullptr.";
    return nullptr;
  }

  auto indices_node =
    BuildIntVecParameterNode(func_graph, {1, 1, 1, 2, 2}, input_cnode->fullname_with_scope() + "_indices");
  if (indices_node == nullptr) {
    MS_LOG(ERROR) << "make indices node failed.";
    return nullptr;
  }

  auto cnode = func_graph->NewCNode(prim_c, {input_cnode, indices_node});
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "new reshape cnode failed, input_cnode is nulpptr.";
    return nullptr;
  }
  cnode->set_fullname_with_scope(cnode->fullname_with_scope() + "_gather_11");
  if (input_cnode->abstract() != nullptr) {
    cnode->set_abstract(input_cnode->abstract()->Clone());
  }
  MS_LOG(INFO) << "create reshape node end.";
  return cnode;
}

CNodePtr CreateUnsqueezeCNode(const FuncGraphPtr &func_graph, const CNodePtr cnode) {
  auto unsqueeze_prim = std::make_unique<ops::Unsqueeze>();
  if (unsqueeze_prim == nullptr) {
    MS_LOG(ERROR) << "new flatten prim failed, flatten_prim is nullptr!";
    return nullptr;
  }
  unsqueeze_prim->set_axis({0});

  auto unsqueeze_prim_c = unsqueeze_prim->GetPrim();
  if (unsqueeze_prim_c == nullptr) {
    MS_LOG(WARNING) << "unsqueeze_prim_c is nullptr.";
    return nullptr;
  }
  std::vector<AnfNodePtr> inputs = {cnode->input(1)};
  auto unsqueeze_node = func_graph->NewCNode(unsqueeze_prim_c, inputs);
  if (unsqueeze_node == nullptr) {
    MS_LOG(ERROR) << "new unsqueeze cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  unsqueeze_node->set_fullname_with_scope(cnode->fullname_with_scope() + "_unsqueeze_1");
  if (cnode->abstract() != nullptr) {
    unsqueeze_node->set_abstract(cnode->abstract()->Clone());
  }
  MS_LOG(ERROR) << "create unsqueeze node end.";
  return unsqueeze_node;
}

CNodePtr CreateResizeCNodeFor3D(const FuncGraphPtr &func_graph, const CNodePtr resize_cnode,
                                const CNodePtr unsqueeze_cnode) {
  auto resize_shape_node = resize_cnode->input(2)->cast<ParameterPtr>();
  auto shape_tensor = std::dynamic_pointer_cast<tensor::Tensor>(resize_shape_node->default_param());
  std::vector<float> shape = {
    1,
  };
  MS_LOG(ERROR) << "shape tensor dtype: " << shape_tensor->Dtype();
  float *tensor_data = reinterpret_cast<float *>(shape_tensor->data_c());

  for (int i = 0; i < shape_tensor->ElementsNum(); i++) {
    MS_LOG(WARNING) << "original resize value: " << tensor_data[i];
    shape.push_back(tensor_data[i]);
  }

  MS_LOG(ERROR) << "shape: " << shape;

  auto resize_prim_c = mindspore::prim::kPrimResize;
  if (resize_prim_c == nullptr) {
    MS_LOG(WARNING) << "resize_prim_c is nullptr.";
    return nullptr;
  }
  ValueNodePtr value_node = resize_cnode->input(0)->cast<ValueNodePtr>();
  PrimitivePtr src_prim = GetValueNode<PrimitivePtr>(value_node);
  resize_prim_c->SetAttrs(src_prim->attrs());
  (void)resize_prim_c->AddAttr(ops::kFormat, MakeValue<int64_t>(NHWC));

  AnfNodePtr shape_node =
    BuildFloatVecParameterNode(func_graph, shape, unsqueeze_cnode->fullname_with_scope() + "_shape");
  if (shape_node == nullptr) {
    MS_LOG(WARNING) << "shape_node is nullptr.";
    return nullptr;
  }
  std::vector<AnfNodePtr> inputs = {unsqueeze_cnode, shape_node};
  auto new_resize_cnode = func_graph->NewCNode(resize_prim_c, inputs);
  if (new_resize_cnode == nullptr) {
    MS_LOG(ERROR) << "new reshape cnode failed, cnode is nulpptr.";
    return nullptr;
  }
  new_resize_cnode->set_fullname_with_scope(unsqueeze_cnode->fullname_with_scope() + "_new_resize");
  if (unsqueeze_cnode->abstract() != nullptr) {
    new_resize_cnode->set_abstract(unsqueeze_cnode->abstract()->Clone());
  }
  MS_LOG(ERROR) << "create reshape node end.";
  return new_resize_cnode;
}

int GetResizeInputDims(const CNodePtr cnode) {
  auto size_node = cnode->input(kResizeInputIndex_2);
  MS_CHECK_TRUE_RET(size_node != nullptr, RET_ERROR);
  if (!utils::isa<ParameterPtr>(size_node)) {
    MS_LOG(ERROR) << "size node is not parmater.";
    return 0;
  }
  if (size_node->cast<ParameterPtr>() == nullptr) {
    MS_LOG(ERROR) << "size node is nullptr.";
    return 0;
  }
  if (!size_node->cast<ParameterPtr>()->has_default()) {
    MS_LOG(ERROR) << "size node has not default.";
    return 0;
  }
  auto resize_shape_node = cnode->input(kResizeInputIndex_2)->cast<ParameterPtr>();
  auto shape_tensor = std::dynamic_pointer_cast<tensor::Tensor>(resize_shape_node->default_param());
  if (shape_tensor == nullptr) {
    MS_LOG(ERROR) << " shape tensor is nullptr.";
    return 0;
  }
  int input_dim = shape_tensor->shape().at(kFirstDimIndex);
  MS_LOG(INFO) << "shape_tensor dimension: " << input_dim;
  return input_dim;
}

void Resize5DTo4DPass(const FuncGraphPtr &func_graph, const CNodePtr &resize_cnode) {
  MS_LOG(INFO) << "resize input node name: " << resize_cnode->input(kResizeInputIndex_1)->fullname_with_scope();
  auto input_shape_cnode = CreateShapeCNode(func_graph, resize_cnode);
  auto before_reshape_cnode = CreateBeforeReshapeNode(func_graph, resize_cnode);
  auto squeeze_cnode = CreateSqueezeCnode(func_graph, before_reshape_cnode);
  auto new_resize_cnode = CreateResizeCNodeFor5D(func_graph, resize_cnode, squeeze_cnode);
  auto mul_node = CreateMulNode(func_graph, input_shape_cnode);
  auto reshape_node = CreateAfterReshapeNode(func_graph, new_resize_cnode, mul_node);
  auto manager = Manage(func_graph);
  manager->Replace(resize_cnode, reshape_node);
}

void Resize3DTo4DPass(const FuncGraphPtr &func_graph, const CNodePtr &resize_cnode) {
  MS_LOG(INFO) << "resize input node name : " << resize_cnode->input(kResizeInputIndex_1)->fullname_with_scope();
  auto unsqueze_cnode = CreateUnsqueezeCNode(func_graph, resize_cnode);
  auto new_resize_cnode = CreateResizeCNodeFor3D(func_graph, resize_cnode, unsqueze_cnode);
  auto squeeze_cnode = CreateSqueezeCnode(func_graph, new_resize_cnode);
  auto manager = Manage(func_graph);
  manager->Replace(resize_cnode, squeeze_cnode);
}

bool ChangeResizeDimsPass::Run(const FuncGraphPtr &func_graph) {
  // return true;
  MS_LOG(INFO) << "Resize5DTo4D run.";
  auto node_list = TopoSort(func_graph->get_return());
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return false;
  }
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (!opt::CheckPrimitiveType(node, prim::kPrimResize)) {
      continue;
    }
    auto resize_cnode = node->cast<CNodePtr>();
    MS_LOG(INFO) << resize_cnode->fullname_with_scope();
    int resize_input_dims = GetResizeInputDims(resize_cnode);
    if (resize_input_dims == kResizeInputDim_3) {
      Resize3DTo4DPass(func_graph, resize_cnode);
    } else if (resize_input_dims == kResizeInputDim_5) {
      Resize5DTo4DPass(func_graph, resize_cnode);
    } else {
      continue;
    }
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore