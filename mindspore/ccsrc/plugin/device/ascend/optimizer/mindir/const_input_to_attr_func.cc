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
#include "plugin/device/ascend/optimizer/mindir/const_input_to_attr_func.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
namespace mindspore {
namespace opt {
CNodePtr CheckSupported(const CNodePtr &ori_cnode, const CNodePtr &target_cnode) {
  MS_EXCEPTION_IF_NULL(ori_cnode);
  MS_EXCEPTION_IF_NULL(target_cnode);
  auto is_dynamic = common::AnfAlgo::IsDynamicShape(ori_cnode);
  // when cnode is a dynamic shape node, if origin op supported, use origin op
  if (is_dynamic) {
    auto ret = CheckAICoreSupported(ori_cnode);
    if (ret) {
      MS_LOG(DEBUG) << "Origin op " << ori_cnode->fullname_with_scope() << " is supported in this configuration";
      return ori_cnode;
    }
  }

  auto ret = CheckAICoreSupported(target_cnode);
  if (!ret) {
    return ori_cnode;
  }
  return target_cnode;
}
}  // namespace opt
}  // namespace mindspore
