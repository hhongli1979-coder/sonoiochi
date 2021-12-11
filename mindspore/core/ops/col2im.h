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

#ifndef MINDSPORE_CORE_OPS_COL2IM_H_
#define MINDSPORE_CORE_OPS_COL2IM_H_

#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCol2Im = "Col2Im";
/// \brief Im2Col operation. Refer to Python API @ref mindspore.ops.Col2Im for more details.
class MS_CORE_API Col2Im : public PrimitiveC {
 public:
  /// \brief Constructor.
  Col2Im() : PrimitiveC(kNameCol2Im) { InitIOName({"x", "output_size"}, {"y"}); }
  explicit Col2Im(const std::string k_name) : PrimitiveC(k_name) { InitIOName({"x", "output_size"}, {"y"}); }
  /// \brief Destructor.
  ~Col2Im() = default;
  MS_DECLARE_PARENT(Col2Im, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.Col2Im for the inputs.
  void Init(const std::vector<int64_t> &kernel_size = {1, 1}, const std::vector<int64_t> &dilation = {1, 1},
            const std::vector<int64_t> &padding = {1, 1}, const std::vector<int64_t> &stride = {1, 1});
  /// \brief Set kernel_size.
  void set_kernel_size(const std::vector<int64_t> &kernel_size);
  /// \brief Set dilation.
  void set_dilation(const std::vector<int64_t> &dilation);
  /// \brief Set padding.
  void set_padding(const std::vector<int64_t> &padding);
  /// \brief Set stride.
  void set_stride(const std::vector<int64_t> &stride);

  /// \brief Get kernel_size.
  /// \return kernel_size.
  std::vector<int64_t> get_kernel_size() const;
  /// \brief Get dilation.
  /// \return dilation.
  std::vector<int64_t> get_dilation() const;
  /// \brief Get padding.
  /// \return padding.
  std::vector<int64_t> get_padding() const;
  /// \brief Get stride.
  /// \return stride.
  std::vector<int64_t> get_stride() const;
};

AbstractBasePtr Col2ImInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args);
using PrimCol2ImPtr = std::shared_ptr<Col2Im>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_COL2IM_H_
