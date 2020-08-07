/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_C_OPS_NN_OPS_H
#define MINDSPORE_CORE_C_OPS_NN_OPS_H
#include <map>
#include <vector>
#include <string>
#include "c_ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
namespace mindspore {
class Conv2d : public PrimitiveC {
 public:
  Conv2d() : PrimitiveC("Conv2d") { InitIOName({"x", "w"}, {"output"}); }
  void Init(int out_channel, const std::vector<int> &kernel_size, int mode = 1, const std::string &pad_mode = "valid",
            const std::vector<int> &pad = {0, 0, 0, 0}, const std::vector<int> &stride = {1, 1, 1, 1},
            const std::vector<int> &dilation = {1, 1, 1, 1}, int group = 1);
  std::vector<int> GetKernelSize() const {
    auto value_ptr = this->GetAttr(kernel_size_);
    return GetValue<std::vector<int>>(value_ptr);
  }
  std::vector<int> GetStride() const {
    auto value_ptr = GetAttr(stride_);
    return GetValue<std::vector<int>>(value_ptr);
  }
  std::vector<int> GetDilation() const {
    auto value_ptr = GetAttr(dilation_);
    return GetValue<std::vector<int>>(value_ptr);
  }
  std::string GetPadMode() const {
    auto value_ptr = this->GetAttr(pad_mode_);
    return GetValue<string>(value_ptr);
  }
  std::vector<int> GetPad() const {
    auto value_ptr = this->GetAttr(pad_);
    return GetValue<std::vector<int>>(value_ptr);
  }
  int GetMode() const {
    auto value_ptr = this->GetAttr(mode_);
    return GetValue<int>(value_ptr);
  }

  int GetGroup() const {
    auto value_ptr = this->GetAttr(group_);
    return GetValue<int>(value_ptr);
  }
  int GetOutputChannel() const {
    auto value_ptr = this->GetAttr(output_channel_);
    return GetValue<int>(value_ptr);
  }

  void SetKernelSize(const std::vector<int> &kernel_size) { this->AddAttr(kernel_size_, MakeValue(kernel_size)); }
  void SetStride(const std::vector<int> &stride) { this->AddAttr(stride_, MakeValue(stride)); }
  void SetDilation(const std::vector<int> &dilation) { this->AddAttr(dilation_, MakeValue(dilation)); }
  void SetPadMode(const std::string &pad_mode) { this->AddAttr(pad_mode_, MakeValue(pad_mode)); }
  void SetPad(const std::vector<int> &pad) { this->AddAttr(pad_, MakeValue(pad)); }
  void SetMode(int mode) { this->AddAttr(mode_, MakeValue(mode)); }
  void SetGroup(int group) { this->AddAttr(group_, MakeValue(group)); }
  void SetOutChannel(int output_channel) { this->AddAttr(output_channel_, MakeValue(output_channel)); }
  void SetPadList(const std::vector<int> &pad_list) { this->AddAttr(pad_list_, MakeValue(pad_list)); }

 private:
  const string kernel_size_ = "kerngit el_size";
  const string stride_ = "stride";
  const string dilation_ = "dilation";
  const string pad_mode_ = "pad_mode";
  const string pad_ = "pad";
  const string mode_ = "mode";
  const string group_ = "group";
  const string output_channel_ = "output channel";
  const string pad_list_ = "pad_list";
};
AbstractBasePtr Conv2dInfer(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
}  // namespace mindspore

#endif  // MINDSPORE_CORE_C_OPS_NN_OPS_H
