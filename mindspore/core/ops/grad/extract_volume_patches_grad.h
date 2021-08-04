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

#ifndef MINDSPORE_CORE_OPS_EXTRACT_VOLUME_PATCHES_H_
#define MINDSPORE_CORE_OPS_EXTRACT_VOLUME_PATCHES_H_
#include <vector>
#include <memory>
#include <string>
#include <set>
#include <map>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameExtractVolumePatchesGrad = "ExtractVolumePatchesGrad";
class ExtractVolumePatchesGrad : public PrimitiveC {
 public:
  ExtractVolumePatchesGrad() : PrimitiveC(kNameExtractVolumePatchesGrad) {}
  ~ExtractVolumePatchesGrad() = default;
  MS_DECLARE_PARENT(ExtractVolumePatchesGrad, PrimitiveC);
  void init(const std::vector<int64_t> ksizes, const std::vector<int64_t> strides, const std::string padding);
  void set_ksizes(const std::vector<int64_t> ksizes);
  void set_strides(const std::vector<int64_t> strides);
  void set_padding(const std::string padding);
  std::vector<int64_t> get_ksizes() const;
  std::vector<int64_t> get_strides() const;
  std::string get_padding() const;
};

AbstractBasePtr ExtractVolumePatchesGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args);
using PrimExtractVolumePatchesGradPtr = std::shared_ptr<ExtractVolumePatchesGrad>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_EXTRACT_VOLUME_PATCHES_H_
