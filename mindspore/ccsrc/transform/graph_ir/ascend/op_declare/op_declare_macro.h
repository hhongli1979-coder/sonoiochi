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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_ASCEND_OP_DECLARE_MACRO_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_ASCEND_OP_DECLARE_MACRO_H_

#include <string>
#include "transform/graph_ir/op_declare_macro_base.h"
#include "transform/graph_ir/ascend/ge_op_adapter_impl.h"
#include "graph/operator_reg.h"
#include "external/ge/ge_api.h"
#include "graph/tensor.h"

namespace mindspore::transform {
using Operator = ge::Operator;
#define DECLARE_OP_ADAPTER(T) \
  using T = ge::op::T;        \
  DECLARE_OP_ADAPTER_BASE(Operator, T, GeOpAdapterImpl)

#define DECLARE_OP_ATTR(T) DECLARE_OP_ATTR_BASE(Operator, T, GeOpAdapterImpl)

#define DECLARE_OP_TYPE(T) using T = ge::op::T;

#define DECLARE_OP_CONVERT_ATTR(T) \
  template <>                      \
  const mindspore::HashMap<std::string, int> GeConvertAttr<T>::enum_map_{};

#define DECLARE_OP_USE_ENUM(T)                           \
  DECLARE_OP_USE_ENUM_BASE(Operator, T, GeOpAdapterImpl) \
  DECLARE_OP_CONVERT_ATTR(T)

#define DECLARE_OP_USE_INPUT_ATTR(T) DECLARE_OP_USE_INPUT_ATTR_BASE(Operator, T, GeOpAdapterImpl)

#define DECLARE_OP_USE_DYN_INPUT(T) DECLARE_OP_USE_DYN_INPUT_BASE(Operator, T, GeOpAdapterImpl)

#define DECLARE_OP_USE_OUTPUT(T) DECLARE_OP_USE_OUTPUT_BASE(Operator, T, GeOpAdapterImpl)

#define DECLARE_OP_USE_DYN_OUTPUT(T) DECLARE_OP_USE_DYN_OUTPUT_BASE(Operator, T, GeOpAdapterImpl)

#define DECLARE_OP_USE_SUBGRAPH(T) DECLARE_OP_USE_SUBGRAPH_BASE(Operator, T, GeOpAdapterImpl)

#define DECLARE_OP_USE_DYN_SUBGRAPH(T) DECLARE_OP_USE_DYN_SUBGRAPH_BASE(Operator, T, GeOpAdapterImpl)

#define INPUT_MAP(T) INPUT_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define ATTR_MAP(T) ATTR_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define SUBGRAPH_MAP(T) SUBGRAPH_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define DYN_INPUT_MAP(T) DYN_INPUT_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define DYN_SUBGRAPH_MAP(T) DYN_SUBGRAPH_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define INPUT_ATTR_MAP(T) INPUT_ATTR_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define OUTPUT_MAP(T) OUTPUT_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define DYN_OUTPUT_MAP(T) DYN_OUTPUT_MAP_BASE(Operator, T, GeOpAdapterImpl)

#define INPUT_DESC(name) \
  {                      \
#name, \
    [](const BaseOpPtr &op, const BaseOpPtr &input) { \
        auto real_op = GetRealOpPtr<Operator>(op); \
        auto real_input = GetRealOpPtr<Operator>(input); \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        (void)p->set_input_##name(*real_input); \
    }, \
    [](const BaseOpPtr &op, const OutHandler& handle) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto real_input = GetRealOpPtr<Operator>(handle.op);      \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        (void)p->set_input_##name(*(real_input), handle.out); \
    }, \
    [](const BaseOpPtr &op, const BaseTensorDescPtr &desc) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        auto real_desc = std::static_pointer_cast<TensorDescGen<GeTensorDesc>>(desc)->Get(); \
        (void)p->update_input_desc_##name(*real_desc); \
    }                 \
  }

#define DYN_INPUT_DESC(name) \
  {                          \
#name, \
    [](const BaseOpPtr &op, unsigned int num) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        (void)p->create_dynamic_input_##name(num); \
    }, \
    [](const BaseOpPtr &op, unsigned int index, const BaseOpPtr &input) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto real_input = GetRealOpPtr<Operator>(input);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        (void)p->set_dynamic_input_##name(index, *real_input); \
    }, \
    [](const BaseOpPtr &op, unsigned int index, const OutHandler& handle) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto real_input = GetRealOpPtr<Operator>(handle.op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        (void)p->set_dynamic_input_##name(index, *(real_input), handle.out); \
    }                     \
  }

#define SUBGRAPH_DESC(name) \
  {                         \
#name, \
    [](const BaseOpPtr &op, const BaseGraphPtr &graph) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        auto g = static_pointer_cast<GraphGen<DfGraph>>(graph)->Get(); \
        (void)p->set_subgraph_builder_##name([g](){return *g;}); \
    }                    \
  }

#define DYN_SUBGRAPH_DESC(name) \
  {                             \
#name, \
    [](const BaseOpPtr &op, unsigned int num) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        (void)p->create_dynamic_subgraph_##name(num); \
    }, \
    [](const BaseOpPtr &op, unsigned int index, const BaseGraphPtr &graph) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        auto g = static_pointer_cast<GraphGen<DfGraph>>(graph)->Get(); \
        (void)p->set_dynamic_subgraph_builder_##name(index, [g](){return *g;}); \
    }                        \
  }

#define ATTR_DESC(name, ...) \
  {                          \
#name, \
    [](const BaseOpPtr &op, const ValuePtr& value) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        (void)p->set_attr_##name(GeConvertAttr<OpType>::ConvertAny(value, __VA_ARGS__)); \
    }                     \
  }

#define OUTPUT_DESC(name) \
  {                       \
#name, \
    [](const BaseOpPtr &op, const BaseTensorDescPtr &desc) { \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        auto real_desc = std::static_pointer_cast<TensorDescGen<GeTensorDesc>>(desc)->Get(); \
        (void)p->update_output_desc_##name(*real_desc); \
    }                  \
  }

#define DYN_OUTPUT_DESC(name)      \
  {                                \
#name,                           \
    [](const BaseOpPtr &op, unsigned int num) {            \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op);      \
        (void)p->create_dynamic_output_##name(num);         \
    },                                                      \
    [](const BaseOpPtr &op, uint32_t index, const BaseTensorDescPtr &desc) {   \
        auto real_op = GetRealOpPtr<Operator>(op);                  \
        auto p = std::static_pointer_cast<OpType>(real_op); \
        auto real_desc = std::static_pointer_cast<TensorDescGen<GeTensorDesc>>(desc)->Get(); \
       (void)p->UpdateDynamicOutputDesc(#name, index, *real_desc);              \
    } \
  }

#define REG_ADPT_DESC(name, name_str, adpt_desc) REG_ADPT_DESC_BASE(name, name_str, adpt_desc)

#define ADPT_DESC(...) ADPT_DESC_BASE(Operator, __VA_ARGS__, GeOpAdapterImpl)
}  // namespace mindspore::transform
#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_ASCEND_OP_DECLARE_MACRO_H_
