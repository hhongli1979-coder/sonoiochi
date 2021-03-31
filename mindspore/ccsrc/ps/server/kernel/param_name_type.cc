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

#include "ps/server/kernel/param_name_type.h"

namespace mindspore {
namespace ps {
ParamNameAndType &ParamNameAndType::AddInputNameAndType(const std::string &name, TypeId type) {
  input_names_and_types_.push_back(std::make_pair(name, type));
  input_names_.push_back(name);
  return *this;
}

ParamNameAndType &ParamNameAndType::AddWorkspaceNameAndType(const std::string &name, TypeId type) {
  workspace_names_and_types_.push_back(std::make_pair(name, type));
  workspace_names_.push_back(name);
  return *this;
}

ParamNameAndType &ParamNameAndType::AddOutputNameAndType(const std::string &name, TypeId type) {
  output_names_and_types_.push_back(std::make_pair(name, type));
  output_names_.push_back(name);
  return *this;
}

size_t ParamNameAndType::GetInputSize() const { return input_names_and_types_.size(); }

size_t ParamNameAndType::GetOutputSize() const { return output_names_and_types_.size(); }

const std::pair<std::string, TypeId> &ParamNameAndType::GetInputNameAndType(size_t index) const {
  return input_names_and_types_[index];
}

const std::pair<std::string, TypeId> &ParamNameAndType::GetOutputNameAndType(size_t index) const {
  return output_names_and_types_[index];
}

const std::vector<std::string> &ParamNameAndType::GetInputNames() const { return input_names_; }

const std::vector<std::string> &ParamNameAndType::GetWorkspaceNames() const { return workspace_names_; }

const std::vector<std::string> &ParamNameAndType::GetOutputNames() const { return output_names_; }
}  // namespace ps
}  // namespace mindspore
