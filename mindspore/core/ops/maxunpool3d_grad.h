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

/*C++侧前端定义 */
#ifndef MINDSPORE_CORE_OPS_MAXUNPOOL3D_GRAD_H_
#define MINDSPORE_CORE_OPS_MAXUNPOOL3D_GRAD_H_
#include <string>
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "mindapi/base/type_id.h"
#include "mindapi/base/format.h"

namespace mindspore {
namespace ops {
constexpr auto kNameMaxUnpool3DGrad = "MaxUnpool3DGrad";
/// \brief Returns the indices of the maximum value of a tensor across the axis.
/// Refer to Python API @ref mindspore.ops.Argmax for more details.
class MIND_API MaxUnpool3DGrad : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(MaxUnpool3DGrad);
  /// \brief Constructor.
  MaxUnpool3DGrad() : BaseOperator(kNameMaxUnpool3DGrad) { InitIOName({"x", "indices"}, {"y"}); }
  explicit MaxUnpool3DGrad(const std::string k_name) : BaseOperator(k_name) { InitIOName({"x", "indices"}, {"y"}); }
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.Argmax for the inputs.
//   void Init(const std::vector<int64_t> &ksize, const std::vector<int64_t> &strides,
//             const std::vector<int64_t> &pads = {0, 0}, const std::vector<int64_t> &output_shape = {}, const Format &format = NCHW);

  /// \brief Get kernel_size.
  ///
  /// \return kernel_size.
  std::vector<int64_t> get_ksize() const;
  /// \brief Get strides.
  ///
  /// \return strides.
  std::vector<int64_t> get_strides() const;
  /// \brief Get pad.
  ///
  /// \return pad.
  std::vector<int64_t> get_pads() const;
  /// \brief Get output_shape.
  ///
  /// \return output_shape.
  std::vector<int64_t> get_output_shape() const;
  /// \brief Get format.
  ///
  /// \return format.
  std::string get_format() const;
 

 //   TypeId get_output_type() const;
};
abstract::AbstractBasePtr MaxUnpool3DGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                      const std::vector<abstract::AbstractBasePtr> &input_args);
// using MaxUnPool2D = std::shared_ptr<MaxUnPool2D>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_ARG_MAX_H_
