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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_PARSER_PARSER_UTILS_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_PARSER_PARSER_UTILS_H

#include <set>
#include "ir/anf.h"
#include "include/api/format.h"
#include "ir/func_graph.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace lite {
void GetAllFuncGraph(const FuncGraphPtr &func_graph, std::set<FuncGraphPtr> *all_func_graphs);
int PostAdjust(const std::set<FuncGraphPtr> &all_func_graphs);
int HandleWeightConst(const FuncGraphPtr &graph, const CNodePtr &conv_node, const CNodePtr &weight_node,
                      mindspore::Format src_format, mindspore::Format dst_format);
int HandleWeightSharing(const FuncGraphPtr &graph, int64_t format, const ParameterPtr &weight_node,
                        mindspore::Format src_format, mindspore::Format dst_format);
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_PARSER_PARSER_UTILS_H
