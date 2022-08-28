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

#ifndef MINDSPORE_CORE_OPS_CONV3D_BACKPROP_INPUT_H_
#define MINDSPORE_CORE_OPS_CONV3D_BACKPROP_INPUT_H_

#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "mindapi/base/type_id.h"
#include "mindapi/base/format.h"

namespace mindspore {
namespace ops {
constexpr auto kNameConv3DBackpropInput = "Conv3DBackpropInput";
class MIND_API Conv3DBackpropInput : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(Conv3DBackpropInput);
  Conv3DBackpropInput() : BaseOperator(kNameConv3DBackpropInput)
  { InitIOName({"filter", "out_backprop", "input_size"}, {"y"}); }
  // _size
  explicit Conv3DBackpropInput(const std::string k_name) : BaseOperator(k_name)
  { InitIOName({"filter", "out_backprop", "input_size"}, {"y"}); }

  void Init(int64_t out_channel, const std::vector<int64_t> &kernel_size, int64_t mode = 1,
            const PadMode &pad_mode = VALID, const std::vector<int64_t> &pad = {0, 0, 0, 0, 0, 0},
            const std::vector<int64_t> &stride = {1, 1, 1, 1, 1},
            const std::vector<int64_t> &dilation = {1, 1, 1, 1, 1}, int64_t group = 1, const Format &format = NCDHW);
  /// \brief Set kernel_size.
  void set_kernel_size(const std::vector<int64_t> &kernel_size);
  /// \brief Set stride.
  void set_strides(const std::vector<int64_t> &stride);
  /// \brief Set dilation.
  void set_dilations(const std::vector<int64_t> &dilation);
  /// \brief Set pad_mode.
  void set_pad_mode(const PadMode &pad_mode);
  /// \brief Set pad.
  void set_pad(const std::vector<int64_t> &pad);
  /// \brief Set mode.
  void set_mode(int64_t mode);
  /// \brief Set group.
  void set_group(int64_t group);
  /// \brief Set out_channel.
  void set_out_channel(int64_t out_channel);
  /// \brief Set format.
  void set_format(const Format &format);
  /// \brief Get kernel_size.
  ///
  /// \return kernel_size.
  std::vector<int64_t> get_kernel_size() const;
  /// \brief Get stride.
  ///
  /// \return strides.
  std::vector<int64_t> get_strides() const;
  /// \brief Get dilations.
  ///
  /// \return dilations.
  std::vector<int64_t> get_dilations() const;
  /// \brief Get pad_mode.
  ///
  /// \return pad_mode.
  std::string get_pad_mode() const;
  /// \brief Get pad.
  ///
  /// \return pad.
  std::vector<int64_t> get_pad() const;
  /// \brief Get mode.
  ///
  /// \return mode.
  int64_t get_mode() const;
  /// \brief Get group.
  ///
  /// \return group.
  int64_t get_group() const;
  /// \brief Get out_channel.
  ///
  /// \return out_channel.
  int64_t get_out_channel() const;
  /// \brief Get format.
  ///
  /// \return format.
  std::string get_format() const;
};

abstract::AbstractBasePtr Conv3DBackpropInputInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                    const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_CONV3D_BACKPROP_INPUT_H_
