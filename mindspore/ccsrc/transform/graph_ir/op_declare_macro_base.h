/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_DECLARE_MACRO_BASE_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_DECLARE_MACRO_BASE_H_

#include <string>
#include <memory>
#include "utils/hash_map.h"
#include "transform/graph_ir/op_adapter.h"
#include "transform/graph_ir/op_adapter_desc.h"
#include "include/transform/graph_ir/op_adapter_map.h"
#include "mindspore/core/ops/core_ops.h"

namespace mindspore::transform {
#define DECLARE_OP_ADAPTER_BASE(K, T, U)                                   \
  template <>                                                              \
  const mindspore::HashMap<int, InputDesc> OpAdapter<K, T, U>::input_map_; \
  template <>                                                              \
  const mindspore::HashMap<std::string, AttrDesc> OpAdapter<K, T, U>::attr_map_;

#define DECLARE_OP_ATTR_BASE(K, T, U) \
  template <>                         \
  const mindspore::HashMap<std::string, AttrDesc> OpAdapter<K, T, U>::attr_map_;

#define DECLARE_OP_USE_ENUM_BASE(K, T, U) \
  template <>                             \
  const mindspore::HashMap<std::string, int> OpAdapter<K, T, U>::enum_map_{};

#define DECLARE_OP_USE_INPUT_ATTR_BASE(K, T, U) \
  template <>                                   \
  const mindspore::HashMap<unsigned int, AttrDesc> OpAdapter<K, T, U>::input_attr_map_;

#define DECLARE_OP_USE_DYN_INPUT_BASE(K, T, U) \
  template <>                                  \
  const mindspore::HashMap<int, DynInputDesc> OpAdapter<K, T, U>::dyn_input_map_;

#define DECLARE_OP_USE_OUTPUT_BASE(K, T, U) \
  template <>                               \
  const mindspore::HashMap<int, OutputDesc> OpAdapter<K, T, U>::output_map_;

#define DECLARE_OP_USE_DYN_OUTPUT_BASE(K, T, U) \
  template <>                                   \
  const mindspore::HashMap<int, DynOutputDesc> OpAdapter<K, T, U>::dyn_output_map_;

#define DECLARE_OP_USE_SUBGRAPH_BASE(K, T, U) \
  template <>                                 \
  const mindspore::HashMap<int, SubGraphDesc> OpAdapter<K, T, U>::subgraph_map_;

#define DECLARE_OP_USE_DYN_SUBGRAPH_BASE(K, T, U) \
  template <>                                     \
  const mindspore::HashMap<int, DynSubGraphDesc> OpAdapter<K, T, U>::dyn_subgraph_map_;

#define INPUT_MAP_BASE(K, T, U) \
  template <>                   \
  const mindspore::HashMap<int, InputDesc> OpAdapter<K, T, U>::input_map_

#define EMPTY_INPUT_MAP mindspore::HashMap<int, InputDesc>()

#define ATTR_MAP_BASE(K, T, U) \
  template <>                  \
  const mindspore::HashMap<std::string, AttrDesc> OpAdapter<K, T, U>::attr_map_

#define EMPTY_ATTR_MAP mindspore::HashMap<std::string, AttrDesc>()

#define SUBGRAPH_MAP_BASE(K, T, U) \
  template <>                      \
  const mindspore::HashMap<int, SubGraphDesc> OpAdapter<K, T, U>::subgraph_map_

#define DYN_INPUT_MAP_BASE(K, T, U) \
  template <>                       \
  const mindspore::HashMap<int, DynInputDesc> OpAdapter<K, T, U>::dyn_input_map_

#define DYN_SUBGRAPH_MAP_BASE(K, T, U) \
  template <>                          \
  const mindspore::HashMap<int, DynSubGraphDesc> OpAdapter<K, T, U>::dyn_subgraph_map_

#define INPUT_ATTR_MAP_BASE(K, T, U) \
  template <>                        \
  const mindspore::HashMap<unsigned int, AttrDesc> OpAdapter<K, T, U>::input_attr_map_

#define OUTPUT_MAP_BASE(K, T, U) \
  template <>                    \
  const mindspore::HashMap<int, OutputDesc> OpAdapter<K, T, U>::output_map_

#define DYN_OUTPUT_MAP_BASE(K, T, U) \
  template <>                        \
  const mindspore::HashMap<int, DynOutputDesc> OpAdapter<K, T, U>::dyn_output_map_

#define ADPT_DESC_ONE(K, T, U) std::make_shared<OpAdapterDesc>(std::make_shared<OpAdapter<K, T, U>>())
#define ADPT_DESC_TWO(K, T, I, U) \
  std::make_shared<OpAdapterDesc>(std::make_shared<OpAdapter<K, T, U>>(), std::make_shared<OpAdapter<K, I, U>>())

#define GET_MACRO(_1, _2, _3, _4, DESC, ...) DESC
#define ADPT_DESC_BASE(...) GET_MACRO(__VA_ARGS__, ADPT_DESC_TWO, ADPT_DESC_ONE, ...)(__VA_ARGS__)

#define REG_ADPT_DESC_BASE(name, name_str, adpt_desc)                  \
  static struct RegAdptDesc##name {                                    \
   public:                                                             \
    RegAdptDesc##name() { OpAdapterMap::get()[name_str] = adpt_desc; } \
                                                                       \
   private:                                                            \
    int ph_{0};                                                        \
  } g_reg_adpt_desc_##name;
}  // namespace mindspore::transform
#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_DECLARE_MACRO_BASE_H_
