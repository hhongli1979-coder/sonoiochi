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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_PARAM_NAME_TYPE_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_PARAM_NAME_TYPE_H_

#include <utility>
#include <string>
#include <vector>
#include "ir/dtype/type_id.h"

namespace mindspore {
namespace ps {
class ParamNameAndType {
 public:
  ParamNameAndType() = default;
  ~ParamNameAndType() = default;

  ParamNameAndType &AddInputNameAndType(const std::string &name, TypeId type);
  ParamNameAndType &AddWorkspaceNameAndType(const std::string &name, TypeId type);
  ParamNameAndType &AddOutputNameAndType(const std::string &name, TypeId type);
  size_t GetInputSize() const;
  size_t GetOutputSize() const;
  const std::pair<std::string, TypeId> &GetInputNameAndType(size_t index) const;
  const std::pair<std::string, TypeId> &GetOutputNameAndType(size_t index) const;
  const std::vector<std::string> &GetInputNames() const;
  const std::vector<std::string> &GetWorkspaceNames() const;
  const std::vector<std::string> &GetOutputNames() const;

 private:
  std::vector<std::pair<std::string, TypeId>> input_names_and_types_;
  std::vector<std::pair<std::string, TypeId>> workspace_names_and_types_;
  std::vector<std::pair<std::string, TypeId>> output_names_and_types_;
  std::vector<std::string> input_names_;
  std::vector<std::string> workspace_names_;
  std::vector<std::string> output_names_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_PARAM_NAME_TYPE_H_
