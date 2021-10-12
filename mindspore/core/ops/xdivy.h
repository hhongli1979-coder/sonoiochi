/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_XDIVY_H_
#define MINDSPORE_CORE_OPS_XDIVY_H_
#include <map>
#include <vector>
##include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "ops/op_utils.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
//算子名称字符串常量表达式
constexpr auto kNameXdivy = prim::KXdivy;
//类定义
class MS_CORE_API Xdivy: public PrimitiveC {
 public:
 //构造函数，输入名称为‘x’,‘y’,输出名称为'output'
  Xdivy() : PrimitiveC(prim::kPrimXdivy->name()) { InitIOName({"x","y"}, {"output"}); }
//析构函数使用默认函数
  ~Xdivy() = default;
//宏定义
  MS_DECLARE_PARENT(Xdivy, PrimitiveC);
};
//算子推理函数
AbstractBasePtr XdivyInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args);

//类指针别名定义
using PrimXdivyPtr = std::shared_ptr<Xdivy>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_XDIVY_H_
