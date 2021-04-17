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

#include <unordered_map>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include "ir/anf.h"
#include "schema/inner/model_generated.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore {
namespace lite {
std::vector<std::string> GetStrFromWkConfigFile(const std::string &file, const std::string &key);
std::vector<std::map<std::string, std::string>> GetImageListFromWKConfigFile(const std::string &file);
std::shared_ptr<std::vector<char>> ReadWkFile(const std::string &file);

STATUS GetPrimitiveType(const AnfNodePtr &node, std::string *name);
std::string GetAbsolutePathFromReferPath(const std::string &relative_path, const std::string &refer);

STATUS GetShapeVectorFromParameter(const AnfNodePtr &weight, ShapeVector *shape_vector);

std::vector<std::vector<int64_t>> DecodeShapeFromString(const std::string &encode_str);
}  // namespace lite
}  // namespace mindspore
