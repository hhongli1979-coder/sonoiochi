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




#define MINDSPORE_CORE_OPS_LU_H_
#define MINDSPORE_CORE_OPS_LU_H_
#include <map>
#include <set>
#include <string>
#include <memory>
#include <vector>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
#include "ops/base_operator.h"

namespace mindspore {
namespace ops {

// 1. 算子名称字符串常量表达式。
constexpr auto kNameLu = "Lu";
constexpr auto kLu = "Lu"; 

inline const PrimitivePtr kPrimLu = std::make_shared<Primitive>(kLu);

// 2. 类定义。
class MS_CORE_API Lu: public PrimitiveC {
 public:


// 3. 构造函数，输入名称为’x’，输出名称为’y’和'p'。
  Lu() : PrimitiveC(kNameLu) { InitIOName({"x"}, {"y","p"}); }

// 4. 析构函数使用默认函数。
  // ~Lu() = default; //改动

// 5. 宏定义。 使用宏定义需引入头文件 #include "ops/base_operator.h"
  MIND_API_BASE_MEMBER(Lu);
  MS_DECLARE_PARENT(Lu, PrimitiveC);
};

// 6. 算子推理函数。
AbstractBasePtr LuInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);

}  // namespace ops
}  // namespace mindspore