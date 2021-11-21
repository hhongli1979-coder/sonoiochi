/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_GRAD_LAYERNORMGRADGRAD_H_
#define MINDSPORE_CORE_OPS_GRAD_LAYERNORMGRADGRAD_H_
#include <string>
#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameLayerNormGradGrad = "LayerNormGradGrad";
class MS_CORE_API LayerNormGradGrad : public PrimitiveC {
 public:
  LayerNormGradGrad() : PrimitiveC(kNameLayerNormGradGrad) {}
  explicit LayerNormGradGrad(const std::string k_name) : PrimitiveC(k_name) {}
  ~LayerNormGradGrad() = default;
  MS_DECLARE_PARENT(LayerNormGradGrad, PrimitiveC);
  void Init(const int64_t begin_norm_axis = 1, const int64_t begin_params_axis = 1);
  void set_begin_norm_axis(const int64_t begin_norm_axis);
  void set_begin_params_axis(const int64_t begin_params_axis);
  int64_t get_begin_norm_axis() const;
  int64_t get_begin_params_axis() const;
};

AbstractBasePtr LayerNormGradGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args);
using PrimLayerNormGradGradPtr = std::shared_ptr<LayerNormGradGrad>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_GRAD_LAYERNORMGRADGRAD_H_
