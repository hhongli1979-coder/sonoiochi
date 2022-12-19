/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "tools/common/func_graph_utils.h"
#include <algorithm>
#include "tools/common/graph_util.h"
#include "tools/converter/converter_context.h"
namespace mindspore {
AbstractBasePtr FuncGraphUtils::GetAbstractFromNode(const std::pair<AnfNodePtr, int64_t> &node) {
  auto anfnode = node.first;
  MS_EXCEPTION_IF_NULL(anfnode);
  AbstractBasePtr abstract = anfnode->abstract();
  MS_EXCEPTION_IF_NULL(abstract);
  auto index = static_cast<size_t>(node.second);

  if (utils::isa<abstract::AbstractTuplePtr>(abstract)) {
    auto abstract_tuple = utils::cast<abstract::AbstractTuplePtr>(abstract);
    MS_EXCEPTION_IF_NULL(abstract_tuple);
    auto abstract_list = abstract_tuple->elements();
    if (abstract_list.size() <= index) {
      MS_LOG(WARNING) << "AbstractTuple's size[" << abstract_list.size() << "] is smaller than index " << index << "]";
      return nullptr;
    }
    abstract = abstract_list[index];
  }
  return abstract;
}

std::string FuncGraphUtils::GetOutputName(const std::pair<AnfNodePtr, int64_t> &node_index) {
  auto node = node_index.first;
  auto idx = node_index.second;
  MS_EXCEPTION_IF_NULL(node);
  AbstractBasePtr abstract = GetAbstractFromNode(node_index);
  MS_EXCEPTION_IF_NULL(abstract);

  std::string output_name;
  if (!abstract->name().empty()) {
    output_name = abstract->name();
    MS_LOG(ERROR) << "GetFuncGraphOutputNames output_name:" << output_name;
  } else if (idx >= 0) {
    output_name = node->fullname_with_scope() + "_" + std::to_string(idx);
    MS_LOG(ERROR) << "GetFuncGraphOutputNames output_name:" << output_name;
  } else {
    output_name = node->fullname_with_scope();
    MS_LOG(ERROR) << "GetFuncGraphOutputNames output_name:" << output_name << ", idx " << idx;
  }

  return output_name;
}

void FuncGraphUtils::SetOutputName(const std::pair<AnfNodePtr, int64_t> &node, const std::string &name) {
  AbstractBasePtr abstract = GetAbstractFromNode(node);
  MS_EXCEPTION_IF_NULL(abstract);
  abstract->set_name(name);
}

std::vector<std::string> FuncGraphUtils::GetFuncGraphOutputNames(const FuncGraphPtr &func_graph) {
  std::vector<std::string> output_names;
  output_names = lite::ConverterInnerContext::GetInstance()->GetGraphOutputTensorNames();
  if (!output_names.empty()) {
    MS_LOG(ERROR) << "GetFuncGraphOutputNames output_name:" << output_names[0];

    return output_names;
  }
  std::vector<std::pair<AnfNodePtr, int64_t>> outputs;
  std::vector<std::string> tmp_names;
  std::vector<std::vector<int64_t>> tmp_dims;
  auto ret = lite::GetFuncGraphOutputsInfo(func_graph, &outputs, &tmp_names, &tmp_dims);
  MS_EXCEPTION_IF_CHECK_FAIL((ret == lite::RET_OK), "Get outputs info of funcgraph failed");

  output_names.resize(outputs.size());
  std::transform(outputs.begin(), outputs.end(), output_names.begin(), GetOutputName);
  return output_names;
}

void FuncGraphUtils::SetFuncGraphOutputNames(const FuncGraphPtr &func_graph,
                                             const std::vector<std::string> &output_names) {
  std::vector<std::pair<AnfNodePtr, int64_t>> outputs;
  std::vector<std::string> tmp_names;
  std::vector<std::vector<int64_t>> tmp_dims;
  auto ret = lite::GetFuncGraphOutputsInfo(func_graph, &outputs, &tmp_names, &tmp_dims);
  MS_EXCEPTION_IF_CHECK_FAIL((ret == lite::RET_OK), "Get outputs info of funcgraph failed");
  MS_EXCEPTION_IF_CHECK_FAIL((outputs.size() == output_names.size()),
                             "the size of output nodes is not equal to the size of output names");

  for (size_t i = 0; i < output_names.size(); ++i) {
    SetOutputName(outputs[i], output_names[i]);
  }
  return;
}

void FuncGraphUtils::UpdateFuncGraphInputNames(const FuncGraphPtr &func_graph) {
  for (auto &input : func_graph->get_inputs()) {
    auto parameter = input->cast<ParameterPtr>();
    if (!parameter->has_default()) {
      auto abstract = parameter->abstract();
      MS_EXCEPTION_IF_CHECK_FAIL(abstract != nullptr, "Abstract is nullptr.");
      if (!abstract->name().empty()) {
        parameter->set_name(abstract->name());
      }
    }
  }
}
}  // namespace mindspore
