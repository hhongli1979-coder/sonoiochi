/**
 * Copyright  2019-2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CORE_OPS_SHAPE_CALC_H_
#define MINDSPORE_CORE_OPS_SHAPE_CALC_H_

#include <string>
#include "ops/base_operator.h"
#include "utils/hash_map.h"
#include "mindapi/base/macros.h"
#include "mindapi/base/shape_vector.h"

namespace mindspore {
namespace ops {
using ShapeFunc = std::function<ShapeArray(const ShapeArray &input_shapes)>;
constexpr auto kNameShapeCalc = "ShapeCalc";
constexpr auto kAttrSource = "source";
constexpr auto kAttrOutputsSize = "outputs_size";

class MIND_API ShapeCalc : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(ShapeCalc);
  ShapeCalc() : BaseOperator(kNameShapeCalc) { InitIOName({"inputs_shape"}, {"outputs_shape"}); }

  // Search shape func by key 'source' in ShapeFunctionRegister
  void set_source(const std::string &source);
  std::string get_source() const;
};

class MS_EXPORT ShapeFunctionRegister {
 public:
  static ShapeFunctionRegister &Instance() {
    static ShapeFunctionRegister instance;
    return instance;
  }

  void Register(const std::string &source, const ShapeFunc &func) {
    if (shape_func_map_.find(source) == shape_func_map_.end()) {
      shape_func_map_[source] = func;
    }
  }

  ShapeFunc GetShapeFunc(const std::string &source) {
    const auto iter = shape_func_map_.find(source);
    if (iter != shape_func_map_.end()) {
      return iter->second;
    }
    return nullptr;
  }

 private:
  HashMap<std::string, ShapeFunc> shape_func_map_;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SHAPE_CALC_H_
