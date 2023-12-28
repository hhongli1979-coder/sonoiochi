/**
* Copyright 2023 Huawei Technologies Co., Ltd
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/

#include "ops/ops_func_impl/softmax_ext.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
BaseShapePtr SoftmaxExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  MS_LOG(EXCEPTION) << "Not impl";
}

TypePtr SoftmaxExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) const {
  MS_LOG(EXCEPTION) << "Not impl";
}
}  // namespace ops
}  // namespace mindspore
