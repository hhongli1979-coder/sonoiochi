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

#ifndef MINDSPORE_CORE_OPS_DEPTHWISE_CONV2D_NATIVE_BACKPROP_FILTER_H_
#define MINDSPORE_CORE_OPS_DEPTHWISE_CONV2D_NATIVE_BACKPROP_FILTER_H_
#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
namespace mindspore {
namespace ops {
constexpr auto kNameDepthwiseConv2DNativeBackpropFilter = "DepthwiseConv2DNativeBackpropFilter";
class MS_CORE_API DepthwiseConv2DNativeBackpropFilter : public PrimitiveC {
 public:
  explicit DepthwiseConv2DNativeBackpropFilter(const std::string &k_name = kNameDepthwiseConv2DNativeBackpropFilter)
      : PrimitiveC(k_name) {
    InitIOName({"input_size", "filter_size", "dout"}, {"output"});
  }
  ~DepthwiseConv2DNativeBackpropFilter() = default;
  MS_DECLARE_PARENT(DepthwiseConv2DNativeBackpropFilter, PrimitiveC);
};
AbstractBasePtr DepthwiseConv2DNativeBackpropFilterInfer(const abstract::AnalysisEnginePtr &,
                                                         const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_DEPTHWISE_CONV2D_NATIVE_BACKPROP_FILTER_H_
