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

#include "tools/converter/nnie/utils.h"
#include <fstream>
#include <memory>
#include <map>
#include <utility>

namespace mindspore {
namespace lite {
std::vector<std::string> GetStrFromWkConfigFile(const std::string &file, const std::string &key) {
  std::vector<std::string> res;
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return res;
  }

  char real_path[PATH_MAX] = {0};
  if (realpath(file.c_str(), real_path) == nullptr) {
    MS_LOG(ERROR) << "Get realpath failed, wk file is" << file;
    return res;
  }
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return res;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return res;
  }
  std::string wk_file;
  while (!ifs.eof()) {
    std::string::size_type pos;
    getline(ifs, wk_file);
    pos = wk_file.find('\r');
    if (pos != std::string::npos) {
      wk_file.replace(pos, 1, "");
    }
    pos = wk_file.find("[" + key + "]");
    if (pos != std::string::npos) {
      if (key == "instruction_name") {
        res.push_back(wk_file.substr(pos + key.size() + 3) + ".wk");
        return res;
      } else if (key == "image_type") {
        res.push_back(wk_file.substr(pos + key.size() + 3));
      } else if (key == "image_list") {
        res.push_back(wk_file.substr(pos + key.size() + 3));
      } else if (key == "RGB_order") {
        res.push_back(wk_file.substr(pos + key.size() + 3));
        return res;
      }
    }
  }
  return res;
}

std::vector<std::map<std::string, std::string>> GetImageListFromWKConfigFile(const std::string &file) {
  std::vector<std::map<std::string, std::string>> res;
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return res;
  }

  char real_path[PATH_MAX] = {0};
  if (realpath(file.c_str(), real_path) == nullptr) {
    MS_LOG(ERROR) << "Get realpath failed, wk file is" << file;
    return res;
  }
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return res;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return res;
  }
  std::vector<std::string> patterns = {"[image_type]", "[image_list]", "[mean_file]", "[norm_type]", "[data_scale]"};
  std::string attr_val;
  std::map<std::string, std::string> one_node;
  while (!ifs.eof()) {
    std::string::size_type pos;
    getline(ifs, attr_val);
    pos = attr_val.find('\r');
    if (pos != std::string::npos) {
      attr_val.replace(pos, 1, "");
    }
    for (auto const &pat : patterns) {
      pos = attr_val.find(pat);
      if (pos != std::string::npos) {
        if (one_node.find(pat) != one_node.end()) {
          res.push_back(one_node);
          one_node = std::map<std::string, std::string>();
        }
        one_node.insert(std::pair<std::string, std::string>(pat, attr_val.substr(pos + pat.size() + 1)));
        break;
      }
    }
  }
  if (one_node.size() != 0) {
    res.push_back(one_node);
  }
  return res;
}

std::string GetAbsolutePathFromReferPath(const std::string &relative_path, const std::string &refer) {
  if (relative_path[0] == '/') {
    return relative_path;
  } else {
    return refer + "/" + relative_path;
  }
}
std::shared_ptr<std::vector<char>> ReadWkFile(const std::string &file) {
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return nullptr;
  }
  char real_path[PATH_MAX] = {0};
  if (realpath(file.c_str(), real_path) == nullptr) {
    MS_LOG(ERROR) << "Get realpath failed, wk file is" << file;
    return nullptr;
  }
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return nullptr;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return nullptr;
  }
  ifs.seekg(0, std::ios::end);
  size_t size = ifs.tellg();
  std::shared_ptr<std::vector<char>> buf(new (std::nothrow) std::vector<char>(size));
  if (buf == nullptr) {
    MS_LOG(ERROR) << "malloc buf failed, file: " << real_path;
    ifs.close();
    return nullptr;
  }
  ifs.seekg(0, std::ios::beg);
  ifs.read(buf->data(), size);
  ifs.close();

  return buf;
}

STATUS GetPrimitiveType(const AnfNodePtr &node, std::string *name) {
  if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();
    if (IsValueNode<Primitive>(cnode->input(0))) {
      auto fn_value = GetValueNode<PrimitivePtr>(cnode->input(0));
      *name = fn_value->name();
      return RET_OK;
    }
  } else if (node->isa<ValueNode>()) {
    auto fn_value = GetValueNode<PrimitivePtr>(node);
    *name = fn_value->name();
    return RET_OK;
  }
  MS_LOG(ERROR) << "There is no name for this node";
  return RET_ERROR;
}

STATUS GetShapeVectorFromParameter(const AnfNodePtr &weight, ShapeVector *shape_vector) {
  if (!utils::isa<ParameterPtr>(weight)) {
    MS_LOG(ERROR) << "weight should be parameter node. ";
    return RET_ERROR;
  }
  auto param_node = weight->cast<ParameterPtr>();
  auto abstract_base = param_node->abstract();
  if (abstract_base == nullptr) {
    MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << param_node->name();
    return RET_PARAM_INVALID;
  }
  if (!utils::isa<abstract::AbstractTensorPtr>(abstract_base)) {
    MS_LOG(ERROR) << "Abstract of parameter should be anstract tensor, " << param_node->name();
    return RET_INPUT_TENSOR_ERROR;
  }
  auto abstract_tensor = utils::cast<abstract::AbstractTensorPtr>(abstract_base);
  if (!utils::isa<abstract::ShapePtr>(abstract_tensor->BuildShape())) {
    MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << param_node->name();
    return RET_PARAM_INVALID;
  }
  *shape_vector = utils::cast<abstract::ShapePtr>(abstract_tensor->BuildShape())->shape();
  return RET_OK;
}

std::vector<std::vector<int64_t>> DecodeShapeFromString(const std::string &encode_str) {
  std::vector<std::vector<int64_t>> shape_vectors;
  std::vector<int64_t> shape_vector;
  std::string::size_type last_pos = 0;
  auto cur_pos = encode_str.find(',');
  int dim_size = 0;
  while (cur_pos != std::string::npos) {
    int num = std::stoi(encode_str.substr(last_pos, cur_pos - last_pos));
    if (dim_size == 0) {
      dim_size = num;
    } else {
      shape_vector.push_back(num);
    }
    if (shape_vector.size() == dim_size) {
      dim_size = 0;
      shape_vectors.push_back(shape_vector);
    }
    cur_pos++;
    last_pos = cur_pos;
    cur_pos = encode_str.find(',', cur_pos);
  }
  return shape_vectors;
}
}  // namespace lite
}  // namespace mindspore
