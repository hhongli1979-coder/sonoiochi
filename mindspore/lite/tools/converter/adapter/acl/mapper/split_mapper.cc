/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "tools/converter/adapter/acl/mapper/split_mapper.h"
#include <memory>
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "src/common/log_util.h"
#include "tools/converter/adapter/acl/mapper/tbe_op_def.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
STATUS SplitMapper::Mapper(const CNodePtr &cnode) {
  auto func_graph = cnode->func_graph();
  CHECK_NULL_RETURN(func_graph);

  ValueNodePtr value_node = nullptr;
  PrimitivePtr src_prim = nullptr;

  // replace split with splitV, which support to specify split size by list
  if (GetValueNodeAndPrimFromCnode(cnode, &value_node, &src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Get value node and primitive from cnode" << cnode->fullname_with_scope() << " failed!";
    return lite::RET_ERROR;
  }

  if (src_prim->HasAttr(kAttrSizeSplits)) {
    PrimitivePtr dst_prim = std::make_shared<acl::SplitV>();
    value_node->set_value(dst_prim);

    // convert attr size_splits to const input
    ValuePtr val_size_splits = src_prim->GetAttr(kAttrSizeSplits);
    CHECK_NULL_RETURN(val_size_splits);
    std::vector<int64_t> size_splits = GetValue<std::vector<int64_t>>(val_size_splits);
    dst_prim->AddAttr(kAttrSizeSplits, MakeValue<std::vector<int64_t>>(size_splits));
    int status = AddIntVecAttrToInput(func_graph, cnode, dst_prim, kAttrSizeSplits);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Add size_split const value to input for cnode" << cnode->fullname_with_scope() << "failed.";
      return RET_ERROR;
    }

    // convert attr axis to const input split_dim
    ValuePtr val_axis = src_prim->GetAttr(kAttrAxis);
    CHECK_NULL_RETURN(val_axis);
    int64_t axis = GetValue<int64_t>(val_axis);
    dst_prim->AddAttr(kAttrSplitDim, MakeValue<int64_t>(axis));
    status = AddIntAttrToInput(func_graph, cnode, dst_prim, kAttrSplitDim, false);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Add split_dim const value to input for cnode" << cnode->fullname_with_scope() << "failed.";
      return RET_ERROR;
    }

    // ad attr num split
    int64_t num_split = size_splits.size();
    dst_prim->AddAttr(kAttrNumSplit, MakeValue<int64_t>(num_split));
    return RET_OK;
  }

  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  CHECK_NULL_RETURN(prim);
  auto split_num_val = prim->GetAttr(ops::kOutputNum);
  CHECK_NULL_RETURN(split_num_val);
  prim->AddAttr("num_split", split_num_val);
  if (cnode->size() == opt::kInputSizeThree) {
    auto dst_prim = std::make_shared<acl::SplitV>();
    if (MoveAttrMap(cnode, dst_prim) != RET_OK) {
      MS_LOG(ERROR) << "Split mapper failed.";
      return RET_ERROR;
    }
  }
  int status = AddIntAttrToInput(func_graph, cnode, prim, ops::kAxis, false);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Add axis constant value to input failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNameSplit, SplitMapper)
}  // namespace lite
}  // namespace mindspore
