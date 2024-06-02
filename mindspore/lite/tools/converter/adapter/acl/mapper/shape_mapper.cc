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

#include "tools/converter/adapter/acl/mapper/shape_mapper.h"
#include <memory>
#include <vector>
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/common/log_util.h"
#include "ops/op_utils.h"
#include "nnacl/op_base.h"
#include "tools/converter/adapter/acl/common/utils.h"
#include "ops/auto_generate/gen_lite_ops.h"
#include "tools/converter/adapter/acl/mapper/primitive_mapper.h"

namespace mindspore {
namespace lite {

STATUS ShapeMapper::Mapper(const CNodePtr &cnode) {
  ValueNodePtr value_node = nullptr;
  PrimitivePtr src_prim = nullptr;
  if (GetValueNodeAndPrimFromCnode(cnode, &value_node, &src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Get primitive from cnode failed!";
    return lite::RET_ERROR;
  }
  src_prim->AddAttr("dtype", MakeValue<int64_t>(kNumberTypeInt64));
  return RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNameShape, ShapeMapper)
}  // namespace lite
}  // namespace mindspore
