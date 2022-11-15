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

#include "tools/converter/adapter/acl/mapper/resize_mapper.h"
#include <memory>
#include <vector>
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "tools/converter/adapter/acl/mapper/tbe_op_def.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/adapter/acl/common/utils.h"
#include "ops/op_utils.h"
#include "ops/cast.h"
#include "ops/shape.h"
#include "ops/mul.h"
#include "src/common/log_util.h"
#include "mindspore/core/ops/op_name.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr auto kNameInputNum = 3;
constexpr auto kShapeFirstIdx = 0;
constexpr auto kShapeSecondIdx = 1;
constexpr auto kShapeThirdIdx = 2;
constexpr auto kShapeForthIdx = 3;
constexpr auto kNameSizeTwo = 2;
constexpr auto kNameSizeFour = 4;
}  // namespace

STATUS ResizeMapper::Mapper(const CNodePtr &cnode) {
  if (cnode->inputs().size() != kNameInputNum) {
    MS_LOG(WARNING) << "Input of resize must be " << kNameInputNum << ", real size: " << cnode->inputs().size();
    return lite::RET_OK;
  }
  ValueNodePtr value_node = nullptr;
  PrimitivePtr src_prim = nullptr;
  if (GetValueNodeAndPrimFromCnode(cnode, &value_node, &src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Get primitive from cnode failed.";
    return lite::RET_ERROR;
  }
  if (ProcScaleInput(cnode, src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Proc scale input failed.";
    return lite::RET_ERROR;
  }
  auto val_ptr = src_prim->GetAttr(ops::kMethod);
  CHECK_NULL_RETURN(val_ptr);
  int64_t method = GetValue<int64_t>(val_ptr);
  PrimitivePtr dst_prim = nullptr;
  if (method == static_cast<int64_t>(mindspore::ResizeMethod::NEAREST)) {
    dst_prim = std::make_shared<acl::ResizeNearestNeighborV2>();
  } else if (method == static_cast<int64_t>(mindspore::ResizeMethod::LINEAR)) {
    dst_prim = std::make_shared<acl::ResizeBilinearV2>();
  } else {
    MS_LOG(ERROR) << "Not support resize method " << method;
    return RET_ERROR;
  }
  CHECK_NULL_RETURN(dst_prim);
  auto pytorch_half_pixel_ptr = src_prim->GetAttr("coordinate_transform_mode");
  if (pytorch_half_pixel_ptr != nullptr &&
      GetValue<int64_t>(pytorch_half_pixel_ptr) == mindspore::CoordinateTransformMode::HALF_PIXEL) {
    dst_prim->set_attr("half_pixel_centers", MakeValue(true));
  }
  dst_prim->SetAttrs(src_prim->attrs());
  value_node->set_value(dst_prim);
  return RET_OK;
}

CNodePtr NewCast(const FuncGraphPtr &func_graph, const AnfNodePtr &input_node, TypeId dst_type) {
  auto cast = std::make_shared<ops::Cast>();
  MS_CHECK_TRUE_RET(cast != nullptr, nullptr);
  auto cast_prim = cast->GetPrim();
  MS_CHECK_TRUE_RET(cast_prim != nullptr, nullptr);
  TypePtr type_ptr = TypeIdToType(dst_type);
  MS_CHECK_TRUE_RET(type_ptr != nullptr, nullptr);
  ValueNodePtr value_node = NewValueNode(type_ptr);
  MS_CHECK_TRUE_RET(value_node != nullptr, nullptr);
  std::vector<int64_t> shape_vec_shape = {};
  auto abstract = std::make_shared<abstract::AbstractTensor>(kInt64, shape_vec_shape);
  MS_CHECK_TRUE_RET(abstract != nullptr, nullptr);
  value_node->set_abstract(abstract);
  auto ret_node = func_graph->NewCNode(cast_prim, {input_node, value_node});
  auto input_abstract = input_node->abstract();
  MS_CHECK_TRUE_RET(input_abstract != nullptr, nullptr);
  ret_node->set_abstract(input_abstract->Clone());
  return ret_node;
}

STATUS ProcScaleWithDynamicInputShape(const CNodePtr &cnode, const PrimitivePtr &prim, int64_t node_format) {
  MS_ASSERT(cnode != nullptr && prim != nullptr);
  auto input_node = cnode->input(1);
  auto scale_node = cnode->input(kNameInputNum - 1);
  MS_CHECK_TRUE_RET(input_node != nullptr && scale_node != nullptr, RET_ERROR);
  auto abstract = scale_node->abstract();
  MS_CHECK_TRUE_RET(abstract != nullptr, RET_ERROR);
  // scale --> input_shape + (gather) * scale
  auto func_graph = cnode->func_graph();
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  auto shape = std::make_shared<ops::Shape>();
  MS_CHECK_TRUE_RET(shape != nullptr, RET_ERROR);
  auto shape_prim = shape->GetPrim();
  MS_CHECK_TRUE_RET(shape_prim != nullptr, RET_ERROR);
  auto shape_cnode = func_graph->NewCNode(shape_prim, {input_node});
  MS_CHECK_TRUE_RET(shape_cnode != nullptr, RET_ERROR);
  shape_cnode->set_abstract(abstract->Clone());

  auto cast = NewCast(func_graph, shape_cnode, kNumberTypeFloat32);
  if (cast == nullptr) {
    MS_LOG(ERROR) << "new cast node failed.";
    return RET_ERROR;
  }

  auto mul = std::make_shared<ops::Mul>();
  MS_CHECK_TRUE_RET(mul != nullptr, RET_ERROR);
  auto mul_prim = mul->GetPrim();
  MS_CHECK_TRUE_RET(mul_prim != nullptr, RET_ERROR);
  auto mul_cnode = func_graph->NewCNode(mul_prim, {cast, scale_node});
  MS_CHECK_TRUE_RET(mul_cnode != nullptr, RET_ERROR);
  mul_cnode->set_abstract(abstract->Clone());

  auto post_cast = NewCast(func_graph, mul_cnode, kNumberTypeInt32);
  if (post_cast == nullptr) {
    MS_LOG(ERROR) << "new cast node failed.";
    return RET_ERROR;
  }

  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, RET_ERROR);
  (void)manager->SetEdge(cnode, kNameInputNum - 1, post_cast);
  return RET_OK;
}

STATUS ProcScaleWithStaticInputShape(const CNodePtr &cnode, const PrimitivePtr &prim,
                                     const std::vector<int64_t> &shape_vector, int64_t node_format) {
  MS_ASSERT(cnode != nullptr && prim != nullptr);
  int32_t new_height;
  int32_t new_width;
  if (shape_vector.size() == kNameSizeTwo) {
    new_height = static_cast<int32_t>(shape_vector[kShapeFirstIdx]);
    new_width = static_cast<int32_t>(shape_vector[kShapeSecondIdx]);
  } else if (shape_vector.size() == kNameSizeFour) {
    if (node_format == Format::NHWC) {
      new_height = static_cast<int32_t>(shape_vector[kShapeSecondIdx]);
      new_width = static_cast<int32_t>(shape_vector[kShapeThirdIdx]);
    } else {
      new_height = static_cast<int32_t>(shape_vector[kShapeThirdIdx]);
      new_width = static_cast<int32_t>(shape_vector[kShapeForthIdx]);
    }
  } else {
    MS_LOG(ERROR) << "Size of shape must be two or four, real size: " << shape_vector.size();
    return RET_ERROR;
  }
  std::vector<int32_t> new_tensor_size = {new_height, new_width};
  auto func_graph = cnode->func_graph();
  auto param_node = opt::BuildIntVecParameterNode(func_graph, new_tensor_size, cnode->fullname_with_scope() + "_sizes");
  cnode->set_input(kNameInputNum - 1, param_node);
  return lite::RET_OK;
}

// success to get resize size, first infer shape must be done;
STATUS ResizeMapper::ProcScaleInput(const CNodePtr &cnode, const PrimitivePtr &prim) {
  TypeId type_id;
  auto scale_input = cnode->inputs()[kNameInputNum - 1];
  if (opt::GetDataTypeFromAnfNode(scale_input, &type_id) != RET_OK) {
    MS_LOG(ERROR) << "Get input of resize data type failed.";
    return RET_ERROR;
  }
  int64_t node_format = Format::NCHW;
  if (prim->GetAttr(ops::kFormat) != nullptr) {
    node_format = GetValue<int64_t>(prim->GetAttr(ops::kFormat));
  }
  if (type_id != kNumberTypeFloat32) {
    MS_LOG(INFO) << "The input is not a scale, do not need to process.";
    return RET_OK;
  }
  std::vector<int64_t> shape_vector;
  if (acl::GetShapeVectorFromCNode(cnode, &shape_vector) != RET_OK) {
    MS_LOG(ERROR) << "Get shape of cnode failed.";
    return RET_ERROR;
  }
  if (shape_vector.empty()) {
    return ProcScaleWithDynamicInputShape(cnode, prim, node_format);
  }
  return ProcScaleWithStaticInputShape(cnode, prim, shape_vector, node_format);
}

REGISTER_PRIMITIVE_MAPPER(kNameResize, ResizeMapper)
}  // namespace lite
}  // namespace mindspore
