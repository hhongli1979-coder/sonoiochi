/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/grad/function/func_grad.h"
#include "pipeline/pynative/grad/function/func_ir_dump.h"
#include "mindspore/core/utils/log_adapter.h"
#include "frontend/expander/bprop/bprop_meta_func_graph.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "include/common/debug/common.h"
#include "mindspore/core/utils/file_utils.h"
#include "mindspore/core/utils/anf_utils.h"
#include "pipeline/pynative/pynative_utils.h"

namespace mindspore::pynative::autograd {

namespace {
using BpropGraphCacheMap = std::unordered_map<abstract::AbstractBasePtrList, std::pair<std::string, FuncGraphPtr>,
                                              abstract::AbstractBasePtrListHasher, abstract::AbstractBasePtrListEqual>;
std::unordered_map<std::string, BpropGraphCacheMap> sub_bprop_graphs_map;
OrderedSet<FuncVariablePtr>::reverse_iterator GetLastNodeReverseIter(OrderedSet<FuncVariablePtr> &variable_set,
                                                                     const FuncVariablePtr &root_variable) {
  for (auto iter = variable_set.rbegin(); iter != variable_set.rend(); ++iter) {
    if (*iter == root_variable) {
      root_variable->set_is_need_propagate(true);
      return iter;
    }
  }
  return variable_set.rend();
}

abstract::AbstractBasePtr GenerateOutputAbs(const BackwardNodePtr &fn, const abstract::AbstractBasePtrList &input_abs) {
  abstract::AbstractBasePtrList abs_list;
  for (const auto index : fn->gradient_index()) {
    if (index < input_abs.size()) {
      (void)abs_list.emplace_back(input_abs[index]);
    }
  }
  if (abs_list.size() == kSizeOne) {
    return abs_list[kIndex0];
  }
  return std::make_shared<abstract::AbstractTuple>(abs_list);
}

void GenerateZerosLikeNode(const ValuePtr &weight, size_t serial_number, const abstract::AbstractBasePtr &abs,
                           std::vector<DumpLineInfo> *dump_lines_info, std::vector<InputDataInfo> *weight_grads) {
  DumpLineInfo dump_line_info(kZerosLikeOpName, serial_number, {InputDataInfo(weight, abs)}, {abs});
  (void)dump_lines_info->emplace_back(dump_line_info);
  if (weight_grads != nullptr) {
    (void)weight_grads->emplace_back(InputDataInfo(nullptr, abs, serial_number, kZerosLikeOpName, true));
  }
}

InputDataInfo GenerateMakeTupleDataInfo(std::vector<InputDataInfo> &grads, size_t serial_number,
                                        std::vector<DumpLineInfo> *dump_lines_info) {
  abstract::AbstractBasePtrList abs_list;
  std::transform(grads.begin(), grads.end(), std::back_inserter(abs_list), [](const auto &data) { return data.abs; });
  auto output_abs = std::make_shared<abstract::AbstractTuple>(abs_list);
  DumpLineInfo dump_line_info(kMakeTupleOpName, serial_number, grads,
                              {std::make_shared<abstract::AbstractTuple>(abs_list)});
  (void)dump_lines_info->emplace_back(dump_line_info);
  return InputDataInfo(nullptr, output_abs, serial_number, kMakeTupleOpName, true);
}

void GenerateReturnDumpLineInfo(const InputDataInfo &input_data, size_t serial_number,
                                std::vector<DumpLineInfo> *dump_lines_info) {
  DumpLineInfo dump_line_info(kReturnOpName, serial_number, {input_data}, {input_data.abs});
  (void)dump_lines_info->emplace_back(dump_line_info);
}

void GenerateEmptyDumpLineInfo(size_t serial_number, std::vector<DumpLineInfo> *dump_lines_info) {
  DumpLineInfo dump_line_info(kReturnOpName, serial_number, {}, {});
  (void)dump_lines_info->emplace_back(dump_line_info);
}

void DumpValueText(std::ostringstream &graph_buffer, const ValuePtr &value) {
  if (value->isa<tensor::Tensor>()) {
    auto tensor = value->cast<tensor::TensorPtr>();
    if (tensor->param_info() != nullptr) {
      graph_buffer << tensor->param_info()->name() << "@";
    }
    graph_buffer << tensor->ToString();
  } else {
    graph_buffer << value->ToString();
  }
}

void DumpShapeAndTypeText(std::ostringstream &graph_buffer, const abstract::AbstractBasePtr &abs) {
  auto type = abs->GetType();
  auto shape = abs->GetShape();
  graph_buffer << "<" << type << ", " << shape->ToString() << ">";
}

void DumpMainGraph(std::ostringstream &graph_buffer, const std::vector<DumpLineInfo> &dump_lines_info) {
  graph_buffer << "@main_graph() {\n";
  DumpGradOperator(graph_buffer, dump_lines_info);
  graph_buffer << "}\n\n";
}

void DumpIRHeader(std::ostringstream &graph_buffer) {
  graph_buffer << "# IR entry: @main_graph\n";
  graph_buffer << "# IR: bprop graph for dynamic shape\n\n";
}

std::string RegularPythonStack(const CodeLocation &python_stack) {
  std::ostringstream oss;
  oss << "# In file: ";
  oss << python_stack.file << ":";
  oss << python_stack.line;
  ;
  oss << "  /  " << python_stack.expr << "  /";
  return oss.str();
}
}  // namespace

void DumpFuncIR(const FuncIRInfo &ir_info, const std::string &filename) {
#ifdef ENABLE_DUMP_IR
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (true || context->CanDump(kIntroductory)) {
    auto path = GetSaveGraphsPathName(Common::AddId(filename, ".ir"));
    auto realpath = Common::CreatePrefixPath(path);
    if (!realpath.has_value()) {
      MS_LOG(ERROR) << "Get real path failed, path=" << path;
      return;
    }
    ChangeFileMode(realpath.value(), S_IWUSR);
    std::ofstream fout(realpath.value());
    std::ostringstream graph_buffer;
    if (!fout.is_open()) {
      MS_LOG(ERROR) << "Open dump file '" << realpath.value() << "' failed!" << ErrnoToString(errno);
      return;
    }
    DumpFuncIRData(ir_info, graph_buffer);
    fout << graph_buffer.str();
    fout.close();
    // Set file mode to read only by user
    ChangeFileMode(realpath.value(), S_IRUSR);
  }
#endif
}

void DumpFuncIRData(const FuncIRInfo &ir_info, std::ostringstream &graph_buffer) {
  auto root_iter = GetLastNodeReverseIter(ir_info.variable_set, ir_info.root_variable);
  const auto &root_fn = (*root_iter)->func_node();
  mindspore::HashMap<BackwardNode *, std::vector<InputDataInfo>> input_buffer;
  auto root_gradient = ir_info.root_gradients.size() == kSizeOne ? ir_info.root_gradients[kIndex0]
                                                                 : std::make_shared<ValueTuple>(ir_info.root_gradients);
  input_buffer.insert({root_fn.get(), {InputDataInfo(root_gradient, root_gradient->ToAbstract()->Broaden())}});
  size_t serial_number = kSizeZero;
  std::vector<DumpLineInfo> dump_lines_info;
  for (auto iter = root_iter; iter != ir_info.variable_set.crend(); ++iter) {
    const auto &variable = *iter;
    const auto &fn = variable->func_node();
    MS_LOG(DEBUG) << "Begin construct op: " << fn->name() << " gradients!";
    if (!variable->is_need_propagate() || !variable->is_need_grad()) {
      variable->set_is_need_propagate(false);
      continue;
    }
    variable->set_is_need_propagate(false);
    if (static_cast<bool>(MS_UNLIKELY(variable->is_fake_bprop()))) {
      MS_LOG(EXCEPTION) << "Illegal primitive " << variable->fake_prim_name() << "'s bprop not defined";
    }
    if (input_buffer.find(fn.get()) == input_buffer.end()) {
      MS_LOG(EXCEPTION) << "Fn not has gradient";
    }

    auto &dout_data = input_buffer[fn.get()];
    GenerateTupleGetItemLineInfo(&dout_data, &serial_number, &dump_lines_info);
    if (dout_data.size() > kSizeOne) {
      GenerateAddDumpLineInfo(dout_data, ++serial_number, &dump_lines_info);
      auto new_input_data = InputDataInfo(nullptr, dout_data[kIndex0].abs, serial_number, kAddOpName, true);
      input_buffer[fn.get()] = {new_input_data};
    }
    if (variable->is_leaf()) {
      continue;
    }
    abstract::AbstractBasePtr output_abs;
    if (iter == root_iter) {
      GenerateGraphRootDumpLineInfo(ir_info.root_gradients, ++serial_number, &dump_lines_info);
      output_abs = GenerateOutputAbs(fn, dump_lines_info[dump_lines_info.size() - 1].output_abs);
    } else {
      MS_EXCEPTION_IF_NULL(fn->debug_info());
      output_abs = GenerateOutputAbs(fn, fn->debug_info()->input_abs);
      GenerateDumpLineInfo(variable, output_abs, input_buffer[fn.get()][kIndex0], ++serial_number, &dump_lines_info);
    }
    for (size_t i = 0; i < fn->next_edges().size(); ++i) {
      const auto &next_edge = fn->next_edges()[i];
      const auto &last_variable = next_edge.variable;
      const auto &last_fn = last_variable->func_node();
      if (!last_variable->is_need_grad()) {
        continue;
      }
      int64_t output_index = fn->next_edges().size() == kSizeOne ? -1 : i;
      input_buffer[last_fn.get()].emplace_back(
        InputDataInfo(nullptr, output_abs, serial_number, fn->name(), true, output_index));
      last_variable->set_is_need_propagate(true);
    }
    // To release data.
    fn->set_debug_info(nullptr);
  }
  GenerateReturnOperator(input_buffer, ir_info.cell_inputs, ir_info.weights, ir_info.grad_position, ir_info.grad_attr,
                         &dump_lines_info, &serial_number);
  DumpIRHeader(graph_buffer);
  DumpMainGraph(graph_buffer, dump_lines_info);
  DumpSubGraphs(graph_buffer, dump_lines_info);
  sub_bprop_graphs_map.clear();
}

void DumpGradOperator(std::ostringstream &buffer, const std::vector<DumpLineInfo> &dump_lines_info) {
  for (const auto &line_info : dump_lines_info) {
    // Print first line including operator name and inputs.
    buffer << "  %" << line_info.serial_number;
    if (line_info.is_bprop) {
      buffer << "(" << line_info.trace_id << ")";
    }
    buffer << " = " << line_info.node_name << (line_info.is_bprop ? "_Backward" : "") << "(";
    if (line_info.input_data.empty()) {
      MS_LOG(DEBUG) << line_info.node_name << " operator input is empty!";
    }
    for (size_t j = 0; j < line_info.input_data.size(); ++j) {
      const auto &input_data = line_info.input_data[j];
      if (input_data.is_output) {
        buffer << "%" << input_data.serial_number;
      } else {
        MS_EXCEPTION_IF_NULL(input_data.data);
        DumpValueText(buffer, input_data.data);
      }
      if (j != line_info.input_data.size() - kSizeOne) {
        buffer << ", ";
      }
    }
    buffer << ")";
    if (line_info.graph_with_key.first != "") {
      buffer << "@" << line_info.graph_with_key.first;
    }
    buffer << "\n";
    // Print Second line
    buffer << "      : (";
    for (size_t j = 0; j < line_info.input_data.size(); ++j) {
      const auto &input_data = line_info.input_data[j];
      MS_EXCEPTION_IF_NULL(input_data.abs);
      DumpShapeAndTypeText(buffer, input_data.abs);
      if (j != line_info.input_data.size() - kSizeOne) {
        buffer << ", ";
      }
    }
    buffer << ") -> ";
    buffer << "(";
    for (size_t j = 0; j < line_info.output_abs.size(); ++j) {
      const auto &abs = line_info.output_abs[j];
      MS_EXCEPTION_IF_NULL(abs);
      DumpShapeAndTypeText(buffer, abs);
      if (j != line_info.output_abs.size() - kSizeOne) {
        buffer << ", ";
      }
    }
    buffer << ")";
    // Print python stack
    if (!line_info.python_stack.empty()) {
      buffer << "\n";
      buffer << "      ";
      buffer << line_info.python_stack;
    }
    buffer << "\n";
  }
}

void GenerateTupleGetItemLineInfo(std::vector<InputDataInfo> *input_data, size_t *serial_number,
                                  std::vector<DumpLineInfo> *dump_lines_info) {
  for (size_t i = 0; i < input_data->size(); ++i) {
    const auto &data = (*input_data)[i];
    if (data.output_index != -1) {
      std::vector<InputDataInfo> input_datas;
      (void)input_datas.emplace_back(data);
      auto index_value = std::make_shared<Int64Imm>(data.output_index);
      (void)input_datas.emplace_back(InputDataInfo(index_value, index_value->ToAbstract()->Broaden()));
      if (!data.abs->isa<abstract::AbstractSequence>()) {
        MS_LOG(EXCEPTION) << "For operator: " << data.node_name << " should be multi output but got "
                          << data.abs->ToString();
      }
      auto abs_seq = data.abs->cast<abstract::AbstractSequencePtr>();
      if (data.output_index >= static_cast<int64_t>(abs_seq->size())) {
        MS_LOG(EXCEPTION) << "For operator: " << data.node_name
                          << "abs size should be less than output index: " << data.abs->ToString() << data.output_index;
      }
      auto out_abs = abs_seq->elements()[data.output_index];
      DumpLineInfo info(kTupleGetItemOpName, ++(*serial_number), input_datas, {out_abs});
      (*input_data)[i] = InputDataInfo(nullptr, out_abs, info.serial_number, info.node_name, true);
      (void)dump_lines_info->emplace_back(info);
    }
  }
}

void GenerateReturnOperator(const mindspore::HashMap<BackwardNode *, std::vector<InputDataInfo>> &input_buffer,
                            const std::vector<std::pair<ValuePtr, FuncVariablePtr>> &cell_inputs,
                            const tensor::BaseTensorPtrList &weights, const std::vector<size_t> &grad_position,
                            const GradAttr &grad_attr, std::vector<DumpLineInfo> *dump_lines_info,
                            size_t *serial_number) {
  auto input_data_info =
    GenerateGradInputsLineInfo(input_buffer, cell_inputs, grad_position, grad_attr, dump_lines_info, serial_number);
  auto grad_data_info = GenerateGradWeightsLineInfo(input_buffer, weights, grad_attr, dump_lines_info, serial_number);
  if (input_data_info.has_value() && grad_data_info.has_value()) {
    std::vector<InputDataInfo> input_data{input_data_info.value(), grad_data_info.value()};
    auto return_data_info = GenerateMakeTupleDataInfo(input_data, ++(*serial_number), dump_lines_info);
    GenerateReturnDumpLineInfo(return_data_info, ++(*serial_number), dump_lines_info);
    return;
  }
  // Gradients wrt inputs.
  if (input_data_info.has_value()) {
    GenerateReturnDumpLineInfo(input_data_info.value(), ++(*serial_number), dump_lines_info);
    return;
  }
  // Gradients wrt weights.
  if (grad_data_info.has_value()) {
    GenerateReturnDumpLineInfo(grad_data_info.value(), ++(*serial_number), dump_lines_info);
    return;
  }
  // grad_all_inputs, grad_weights and get_by_position are all false.
  if (cell_inputs.empty()) {
    // If no input nodes, return empty tuple.
    GenerateEmptyDumpLineInfo(++(*serial_number), dump_lines_info);
  } else {
    GenerateZerosLikeNode(cell_inputs[kIndex0].first, ++(*serial_number),
                          cell_inputs[kIndex0].first->ToAbstract()->Broaden(), dump_lines_info, nullptr);
  }
}

std::optional<InputDataInfo> GenerateGradInputsLineInfo(
  const mindspore::HashMap<BackwardNode *, std::vector<InputDataInfo>> &input_buffer,
  const std::vector<std::pair<ValuePtr, FuncVariablePtr>> &cell_inputs, const std::vector<size_t> &grad_position,
  const GradAttr &grad_attr, std::vector<DumpLineInfo> *dump_lines_info, size_t *serial_number) {
  std::vector<size_t> grad_pos_list;
  if (grad_attr.get_by_position) {
    grad_pos_list = grad_position;
  } else if (grad_attr.grad_all_inputs) {
    grad_pos_list.resize(cell_inputs.size());
    iota(grad_pos_list.begin(), grad_pos_list.end(), 0);
  } else {
    return std::nullopt;
  }
  std::vector<InputDataInfo> input_grads;
  input_grads.reserve(cell_inputs.size());
  if (!cell_inputs.empty()) {
    for (size_t index : grad_pos_list) {
      if (index >= cell_inputs.size()) {
        MS_LOG(EXCEPTION) << "Position index " << index << " is exceed input size.";
      }
      // Tuple, List, scalar will be ignore
      if (!cell_inputs[index].first->isa<tensor::Tensor>() &&
          !cell_inputs[index].first->isa<tensor::MetaSparseTensor>()) {
        MS_LOG(DEBUG) << cell_inputs[index].first->ToString() << "is no tensor";
        continue;
      }
      const auto &func = cell_inputs[index].second->func_node();
      if (input_buffer.find(func.get()) != input_buffer.end()) {
        (void)input_grads.emplace_back(input_buffer.at(func.get())[0]);
      } else {
        auto abs = cell_inputs[index].first->ToAbstract()->Broaden();
        DumpLineInfo dump_line_info(kZerosLikeOpName, ++(*serial_number),
                                    {InputDataInfo(cell_inputs[index].first, abs)}, {abs});
        dump_lines_info->emplace_back(dump_line_info);
        (void)input_grads.emplace_back(InputDataInfo(nullptr, abs, *serial_number, kZerosLikeOpName, true));
      }
    }
    if (grad_attr.get_by_position && input_grads.size() == kSizeOne) {
      return input_grads[kIndex0];
    }
  }
  return GenerateMakeTupleDataInfo(input_grads, ++(*serial_number), dump_lines_info);
}

std::optional<InputDataInfo> GenerateGradWeightsLineInfo(
  const mindspore::HashMap<BackwardNode *, std::vector<InputDataInfo>> &input_buffer,
  const tensor::BaseTensorPtrList &weights, const GradAttr &grad_attr, std::vector<DumpLineInfo> *dump_lines_info,
  size_t *serial_number) {
  if (!grad_attr.grad_weights) {
    return std::nullopt;
  }
  std::vector<InputDataInfo> weight_grads;
  weight_grads.reserve(weights.size());
  if (grad_attr.weight_param_is_tuple) {
    for (const auto &weight : weights) {
      MS_EXCEPTION_IF_NULL(weight);
      auto auto_grad_meta_data = weight->auto_grad_meta_data();
      auto abs = weight->ToAbstract()->Broaden();
      if (auto_grad_meta_data == nullptr) {
        GenerateZerosLikeNode(weight, ++(*serial_number), abs, dump_lines_info, &weight_grads);
        continue;
      }
      auto variable = auto_grad_meta_data->variable();
      if (variable != nullptr && variable->is_need_grad()) {
        auto fn = variable->func_node();
        if (input_buffer.find(fn.get()) == input_buffer.end() ||
            (weight->param_info() != nullptr && !weight->param_info()->requires_grad())) {
          MS_LOG(INFO) << "weight participate in forward calculation, but requires_grad is false";
          GenerateZerosLikeNode(weight, ++(*serial_number), abs, dump_lines_info, &weight_grads);
          continue;
        }
        (void)weight_grads.emplace_back(input_buffer.at(fn.get())[0]);
      }
      MS_LOG(INFO) << "parameter does not need grad, tensor: " << weight->ToString();
      GenerateZerosLikeNode(weight, ++(*serial_number), abs, dump_lines_info, &weight_grads);
    }
    return GenerateMakeTupleDataInfo(weight_grads, ++(*serial_number), dump_lines_info);
  } else {
    GenerateZerosLikeNode(weights[0], ++(*serial_number), weights[0]->ToAbstract()->Broaden(), dump_lines_info,
                          &weight_grads);
    return weight_grads[0];
  }
}

void DumpSubGraphs(std::ostringstream &buffer, const std::vector<DumpLineInfo> &dump_lines_info) {
  std::unordered_set<std::string> graph_is_dump;
  for (size_t i = 0; i < dump_lines_info.size(); ++i) {
    const auto &line_info = dump_lines_info[i];
    const auto &key = line_info.graph_with_key.first;
    const auto &graph = line_info.graph_with_key.second;
    if (graph_is_dump.find(key) != graph_is_dump.end() || key.empty()) {
      continue;
    }
    buffer << "# @" << key << "\n";
    DumpIR(buffer, graph);
    graph_is_dump.insert(key);
  }
}

void GenerateGraphRootDumpLineInfo(const ValuePtrList &root_gradient, size_t serial_number,
                                   std::vector<DumpLineInfo> *dump_lines_info) {
  ValuePtr gradient;
  if (root_gradient.size() == kSizeOne) {
    gradient = root_gradient[kIndex0];
  } else {
    gradient = std::make_shared<ValueTuple>(root_gradient);
  }
  auto input_data = {InputDataInfo(gradient, gradient->ToAbstract()->Broaden())};
  auto output_abs = {gradient->ToAbstract()->Broaden()};
  DumpLineInfo line_info("GraphRoot", serial_number, input_data, output_abs);
  (void)dump_lines_info->emplace_back(line_info);
}

void GenerateDumpLineInfo(const FuncVariablePtr &variable, const abstract::AbstractBasePtr &output_abs,
                          const InputDataInfo &dout_data, size_t serial_number,
                          std::vector<DumpLineInfo> *dump_lines_info) {
  DumpLineInfo line_info;
  MS_EXCEPTION_IF_NULL(variable->func_node()->debug_info());
  const auto &func = variable->func_node();
  MS_EXCEPTION_IF_NULL(func);
  const auto &debug_info = func->debug_info();
  line_info.node_name = debug_info->node_name;
  line_info.serial_number = serial_number;
  line_info.is_bprop = true;
  line_info.output_abs = {output_abs};
  line_info.python_stack =
    RegularPythonStack(PyNativeAlgo::Debug::GetOperatorLocation(func->debug_info()->python_stack));
  line_info.trace_id = "TraceId" + std::to_string(variable->trace_id());
  if (debug_info->input_abs.size() >= debug_info->bprop_inputs.size()) {
    MS_LOG(EXCEPTION) << "For node: " << debug_info->node_name << ", input abs size should less than inputs size"
                      << "but got " << debug_info->input_abs.size() << " vs " << debug_info->bprop_inputs.size();
  }
  size_t output_index = debug_info->input_abs.size();
  for (size_t i = 0; i < debug_info->input_abs.size(); ++i) {
    line_info.input_data.emplace_back(InputDataInfo(debug_info->bprop_inputs[i], debug_info->input_abs[i]));
  }
  // Get output index, recompute node may not has output.
  if (output_index < debug_info->bprop_inputs.size()) {
    (void)line_info.input_data.emplace_back(
      InputDataInfo(debug_info->bprop_inputs[output_index], debug_info->output_abs));
  }
  (void)line_info.input_data.emplace_back(dout_data);
  if (isa<GraphBackwardNode>(func)) {
    auto graph_func_node = std::dynamic_pointer_cast<GraphBackwardNode>(func);
    auto key = "GraphNode_BpropGraph_" + std::to_string(serial_number);
    line_info.graph_with_key = {key, graph_func_node->func_graph()};
  } else if (isa<FuncBackwardNode>(func)) {
    auto func_node = std::dynamic_pointer_cast<FuncBackwardNode>(func);
    abstract::AbstractBasePtrList bprop_abs_inputs(func_node->debug_info()->input_abs);
    // Add output abs
    (void)bprop_abs_inputs.emplace_back(func_node->debug_info()->output_abs);
    // Add dout abs
    (void)bprop_abs_inputs.emplace_back(func_node->debug_info()->output_abs);
    line_info.graph_with_key = GenerateBpropSubGraph(func_node->debug_info()->prim, bprop_abs_inputs);
  }
  (void)dump_lines_info->emplace_back(line_info);
}

void GenerateAddDumpLineInfo(const std::vector<InputDataInfo> &input_data, size_t serial_number,
                             std::vector<DumpLineInfo> *dump_lines_info) {
  DumpLineInfo line_info;
  line_info.node_name = kAddOpName;
  line_info.serial_number = serial_number;
  line_info.is_bprop = false;
  for (const auto &data : input_data) {
    (void)line_info.input_data.emplace_back(data);
  }
  line_info.output_abs = {input_data[kIndex0].abs};
  (void)dump_lines_info->emplace_back(line_info);
}

std::pair<std::string, FuncGraphPtr> GenerateBpropSubGraph(const PrimitivePtr &prim,
                                                           abstract::AbstractBasePtrList &input_abs) {
  MS_EXCEPTION_IF_NULL(prim);
  if (sub_bprop_graphs_map.find(prim->name()) != sub_bprop_graphs_map.end()) {
    auto &bprop_map = sub_bprop_graphs_map[prim->name()];
    if (bprop_map.find(input_abs) != bprop_map.end()) {
      return bprop_map[input_abs];
    }
  } else {
    sub_bprop_graphs_map[prim->name()] = {};
  }
  const expander::bprop::BpropHandle *handle =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim->name());
  MS_EXCEPTION_IF_NULL(handle);
  auto meta_graph = std::make_shared<expander::bprop::BpropMetaFuncGraph>(prim, handle);
  auto bprop_graph = meta_graph->GenerateFuncGraph(input_abs);
  std::string key =
    prim->name() + "_BpropGraph_" + std::to_string(sub_bprop_graphs_map[prim->name()].size() + kSizeOne);
  std::pair<std::string, FuncGraphPtr> graph_with_key = {key, bprop_graph};
  ;
  sub_bprop_graphs_map[prim->name()][input_abs] = graph_with_key;
  return graph_with_key;
}
}  // namespace mindspore::pynative::autograd