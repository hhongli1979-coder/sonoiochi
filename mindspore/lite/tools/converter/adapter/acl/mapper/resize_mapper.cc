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
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "tools/converter/adapter/acl/mapper/tbe_op_def.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/adapter/acl/common/utils.h"
#include "ops/op_utils.h"
#include "src/common/log_util.h"

namespace mindspore {
namespace lite {
namespace {
constexpr auto kNameInputNum = 3;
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
  auto val_ptr = src_prim->GetAttr(ops::kMethod);
  CHECK_NULL_RETURN(val_ptr);
  int64_t method = GetValue<int64_t>(val_ptr);
  PrimitivePtr dst_prim = nullptr;
  if (method == static_cast<int64_t>(mindspore::ResizeMethod::NEAREST)) {
    if (ProcScaleInput(cnode) != lite::RET_OK) {
      MS_LOG(ERROR) << "proc scale input failed.";
      return lite::RET_ERROR;
    }
    dst_prim = std::make_shared<acl::ResizeNearestNeighborV2>();
  } else {
    MS_LOG(WARNING) << "Not support method " << method;
    return lite::RET_OK;
  }
  CHECK_NULL_RETURN(dst_prim);
  dst_prim->SetAttrs(src_prim->attrs());
  value_node->set_value(dst_prim);
  return RET_OK;
}

STATUS ResizeMapper::ProcScaleInput(const CNodePtr &cnode) {
  TypeId type_id;
  auto scale_input = cnode->inputs()[kNameInputNum - 1];
  if (opt::GetDataTypeFromAnfNode(scale_input, &type_id) != RET_OK) {
    MS_LOG(ERROR) << "Get input of resize data type failed.";
    return RET_ERROR;
  }
  if (type_id == kNumberTypeFloat32) {
    std::vector<int64_t> shape_vector;
    if (acl::GetShapeVectorFromCNode(cnode, &shape_vector) != RET_OK) {
      MS_LOG(ERROR) << "Get shape of cnode failed.";
      return RET_ERROR;
    }
    int32_t new_height;
    int32_t new_width;
    if (shape_vector.size() == kNameSizeTwo) {
      new_height = static_cast<int32_t>(shape_vector[0]);
      new_width = static_cast<int32_t>(shape_vector[1]);
    } else if (shape_vector.size() == kNameSizeFour) {
      new_height = static_cast<int32_t>(shape_vector[2]);
      new_width = static_cast<int32_t>(shape_vector[3]);
    } else {
      MS_LOG(ERROR) << "Size of shape must be two or four, real size: " << shape_vector.size();
      return RET_ERROR;
    }
    std::vector<int32_t> new_tensor_size = {new_height, new_width};
    auto func_graph = cnode->func_graph();
    auto param_node = opt::BuildIntVecParameterNode(func_graph, new_tensor_size, scale_input->fullname_with_scope());
    cnode->set_input(kNameInputNum - 1, param_node);
  }
  return lite::RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNameResize, ResizeMapper)
}  // namespace lite
}  // namespace mindspore
