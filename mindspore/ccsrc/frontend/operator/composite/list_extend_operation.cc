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

#include "frontend/operator/composite/list_extend_operation.h"

#include "abstract/param_validator.h"
#include "frontend/optimizer/opt.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {
FuncGraphPtr ListExtend::GenerateFuncGraph(const abstract::AbstractBasePtrList &args_list) {
  abstract::CheckArgsSize("ListExtend", args_list, 2);

  AbstractBasePtr arg0 = args_list[0];
  AbstractBasePtr arg1 = args_list[1];
  abstract::AbstractListPtr arg0_list = dyn_cast<abstract::AbstractList>(arg0);
  abstract::AbstractListPtr arg1_list = dyn_cast<abstract::AbstractList>(arg1);
  MS_EXCEPTION_IF_NULL(arg0_list);
  MS_EXCEPTION_IF_NULL(arg1_list);

  size_t list0_len = arg0_list->size();
  int64_t len0 = SizeToLong(list0_len);
  size_t list1_len = arg1_list->size();
  int64_t len1 = SizeToLong(list1_len);

  FuncGraphPtr ret = std::make_shared<FuncGraph>();
  ret->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  ret->debug_info()->set_name("extend");
  AnfNodePtr arg0_node = ret->add_parameter();
  AnfNodePtr arg1_node = ret->add_parameter();

  std::vector<AnfNodePtr> elems;
  elems.push_back(NewValueNode(prim::kPrimMakeList));
  for (int64_t i = 0; i < len0; ++i) {
    auto value = ret->NewCNode({NewValueNode(prim::kPrimListGetItem), arg0_node, NewValueNode(i)});
    elems.push_back(value);
  }
  for (int64_t i = 0; i < len1; ++i) {
    auto value = ret->NewCNode({NewValueNode(prim::kPrimListGetItem), arg1_node, NewValueNode(i)});
    elems.push_back(value);
  }

  auto out = ret->NewCNode(elems);
  ret->set_output(out);
  return ret;
}
}  // namespace prim
}  // namespace mindspore
