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

#include "frontend/operator/composite/list_count_operation.h"

#include <vector>
#include <string>
#include <memory>

#include "abstract/param_validator.h"
#include "frontend/optimizer/opt.h"
#include "include/common/pybind_api/api_register.h"
#include "mindspore/core/ir/tensor.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {
FuncGraphPtr ListCount::GenerateFuncGraph(const abstract::AbstractBasePtrList &args_list) {
  const size_t list_count_args_size = 2;
  abstract::CheckArgsSize("ListCount", args_list, list_count_args_size);
  AbstractBasePtr arg0 = args_list[0];
  AbstractBasePtr arg1 = args_list[1];

  abstract::AbstractListPtr arg0_list = dyn_cast<abstract::AbstractList>(arg0);
  MS_EXCEPTION_IF_NULL(arg0_list);
  FuncGraphPtr ret = std::make_shared<FuncGraph>();
  ret->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  ret->debug_info()->set_name("count");
  (void)ret->add_parameter();
  (void)ret->add_parameter();

  ValuePtr count_value = arg1->BuildValue();
  const auto &values = arg0_list->elements();
  int64_t count_ = 0;
  for (auto value_ : values) {
    if (ComparesTwoValues(count_value, value_->BuildValue())) {
      count_++;
    }
  }

  auto out = NewValueNode(MakeValue(count_));
  ret->set_output(out);
  return ret;
}

bool ListCount::ComparesTwoValues(const ValuePtr &count_value, const ValuePtr &list_value) {
  MS_EXCEPTION_IF_NULL(count_value);
  MS_EXCEPTION_IF_NULL(list_value);

  if (!count_value->IsSameTypeId(list_value->tid())) {
    return false;
  }

  if (count_value->isa<AnyValue>() || list_value->isa<AnyValue>()) {
    MS_EXCEPTION(NotSupportError) << "The list count not support " << count_value->type_name() << " type now.";
  } else if (count_value->isa<tensor::Tensor>()) {
    auto count_tensor = count_value->cast<tensor::TensorPtr>();
    auto list_tensor = list_value->cast<tensor::TensorPtr>();
    return count_tensor->ToString() == list_tensor->ToString();
  } else {
    return *count_value == *list_value;
  }
}
}  // namespace prim
}  // namespace mindspore
