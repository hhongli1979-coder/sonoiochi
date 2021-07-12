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

#include <string>
#include <memory>
#include <algorithm>
#include "checker/op_checker.h"

namespace mindspore {
namespace lite {
OpCheckerRegistry::~OpCheckerRegistry() {
  for (auto ite : checkers) {
    if (ite.second != nullptr) {
      delete ite.second;
      ite.second = nullptr;
    }
  }
}

OpCheckerRegistry *OpCheckerRegistry::GetInstance() {
  static OpCheckerRegistry instance;
  return &instance;
}

OpChecker *OpCheckerRegistry::GetOpChecker(const std::string &type) {
  auto it = checkers.find(type);
  if (it != checkers.end()) {
    return it->second;
  }
  return nullptr;
}

STATUS GetAnfNodeShape(const AnfNodePtr &node, std::vector<int64_t> *shape) {
  auto cnode = node->cast<CNodePtr>();
  if (cnode != nullptr) {
    if (nnie::GetShapeVectorFromCNode(cnode, shape) != RET_OK) {
      MS_LOG(ERROR) << "get node shape failed.";
      return RET_ERROR;
    }
    return RET_OK;
  }

  auto param = node->cast<ParameterPtr>();
  if (param != nullptr) {
    auto param_abstract_base = param->abstract();
    if (param_abstract_base == nullptr) {
      MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << param->name();
      return lite::RET_PARAM_INVALID;
    }
    if (!utils::isa<abstract::AbstractTensorPtr>(param_abstract_base)) {
      MS_LOG(ERROR) << "Abstract of parameter should be abstract tensor, " << param->name();
      return lite::RET_INPUT_TENSOR_ERROR;
    }
    auto param_abstract_tensor = utils::cast<abstract::AbstractTensorPtr>(param_abstract_base);
    if (!utils::isa<abstract::ShapePtr>(param_abstract_tensor->BuildShape())) {
      MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << param->name();
      return lite::RET_PARAM_INVALID;
    }
    auto shape_vector = utils::cast<abstract::ShapePtr>(param_abstract_tensor->BuildShape())->shape();
    if (shape_vector.empty()) {
      MS_LOG(ERROR) << "Shape is empty " << param->name();
      return lite::RET_PARAM_INVALID;
    }
    shape->clear();
    std::copy(shape_vector.begin(), shape_vector.end(), std::back_inserter(*shape));
    return RET_OK;
  }

  MS_LOG(ERROR) << "Input AnfNode is not cnode or parameter";
  return lite::RET_ERROR;
}

STATUS GetWidth(const std::vector<int64_t> &shape, mindspore::Format format, int64_t *width) {
  if (shape.size() == 4) {
    if (format == mindspore::Format::NCHW) {
      *width = shape.at(3);
    } else if (format == mindspore::Format::NHWC) {
      *width = shape.at(2);
    } else {
      MS_LOG(ERROR) << "format should be NCHW or NHWC";
      return RET_ERROR;
    }
  } else {
    *width = shape.back();
  }
  return RET_OK;
}

STATUS GetHeight(const std::vector<int64_t> &shape, mindspore::Format format, int64_t *height) {
  if (shape.size() != 4) {
    MS_LOG(ERROR) << "shape size should be 4, but is " << shape.size();
    return RET_ERROR;
  } else {
    if (format == mindspore::Format::NCHW) {
      *height = shape.at(2);
    } else if (format == mindspore::Format::NHWC) {
      *height = shape.at(1);
    } else {
      MS_LOG(ERROR) << "format should be NCHW or NHWC";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS GetTensorChannel(const std::vector<int64_t> &shape, mindspore::Format format, int64_t *channel) {
  if (shape.size() != 4) {
    MS_LOG(ERROR) << "shape size should be 4, but is " << shape.size();
    return RET_ERROR;
  } else {
    if (format == mindspore::Format::NCHW) {
      *channel = shape.at(1);
    } else if (format == mindspore::Format::NHWC) {
      *channel = shape.at(3);
    } else {
      MS_LOG(ERROR) << "format should be NCHW or NHWC";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS GetVectorChannel(const std::vector<int64_t> &shape, int64_t *channel) {
  if (shape.size() != 2) {
    MS_LOG(ERROR) << "shape size should be 2, but is " << shape.size();
    return RET_ERROR;
  }
  *channel = shape.back();
  return RET_OK;
}

bool IsCpuNode(const AnfNodePtr &node) {
  auto node_name = node->fullname_with_scope();
  return node_name.find("_cpu") != std::string::npos;
}

}  // namespace lite
}  // namespace mindspore
