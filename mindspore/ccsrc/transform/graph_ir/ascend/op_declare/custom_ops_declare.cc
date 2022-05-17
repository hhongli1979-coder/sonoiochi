/**
 * Copyright 2022-2022 Huawei Technologies Co., Ltd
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

#include "transform/graph_ir/ascend/op_declare/op_declare_macro.h"

namespace mindspore::transform {
namespace {
REG_ADPT_DESC(Custom, kNameCustomOp, ADPT_DESC(Operator))
}  // namespace
template <>
mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>>
  OpAdapter<ge::Operator, ge::Operator, GeOpAdapterImpl>::cus_input_map_{};
template <>
mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>>
  OpAdapter<ge::Operator, ge::Operator, GeOpAdapterImpl>::cus_output_map_{};
}  // namespace mindspore::transform
