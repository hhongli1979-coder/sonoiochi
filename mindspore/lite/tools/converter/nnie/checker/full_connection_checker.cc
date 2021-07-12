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

#include "checker/full_connection_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool FullConnectionChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), &input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  int64_t input_w;
  if (GetWidth(input_shape, format, &input_w) != RET_OK) {
    MS_LOG(ERROR) << "get input_w failed";
    return false;
  }
  if (input_shape.size() == 4 && input_w > kMaxInputW) {
    return false;
  }

  if (op->inputs().size() < 3) {
    MS_LOG(ERROR) << "FullConnection should has 2 inputs, but is " << op->inputs().size() - 1;
    return false;
  }
  std::vector<int64_t> weight_shape;
  if (GetAnfNodeShape(op->input(2), &weight_shape) != RET_OK) {
    MS_LOG(ERROR) << "get weight shape failed";
    return false;
  }

  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  if (primitive_c->GetAttr("num_output") != nullptr) {
    auto num_output = GetValue<uint32_t>(primitive_c->GetAttr("num_output"));
    if (num_output > 32768) {
      return false;
    }
  }

  return true;
}

OpCheckerRegistrar g_FullConnectionChecker("FullConnection", new FullConnectionChecker());  // InnerProduct
OpCheckerRegistrar g_GemmChecker("Gemm", new FullConnectionChecker());
OpCheckerRegistrar g_MatMulChecker("MatMul", new FullConnectionChecker());
}  // namespace lite
}  // namespace mindspore
