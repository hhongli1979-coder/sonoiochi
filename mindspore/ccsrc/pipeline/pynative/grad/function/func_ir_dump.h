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

#include <utility>
#include "pipeline/pynative/grad/variable.h"
#include "include/common/debug/anf_ir_dump.h"

namespace mindspore::pynative::autograd {
struct FuncIRInfo {
  FuncIRInfo(const FuncVariablePtr &root_variable, const ValuePtrList &root_gradients,
             OrderedSet<FuncVariablePtr> &variable_set, std::vector<std::pair<ValuePtr, FuncVariablePtr>> &cell_inputs,
             const tensor::BaseTensorPtrList &weights, const std::vector<size_t> &grad_position,
             const GradAttr &grad_attr)
      : root_variable(root_variable),
        root_gradients(root_gradients),
        variable_set(variable_set),
        cell_inputs(cell_inputs),
        weights(weights),
        grad_position(grad_position),
        grad_attr(grad_attr) {}
  const FuncVariablePtr &root_variable;
  const ValuePtrList &root_gradients;
  OrderedSet<FuncVariablePtr> &variable_set;
  const std::vector<std::pair<ValuePtr, FuncVariablePtr>> &cell_inputs;
  const tensor::BaseTensorPtrList &weights;
  const std::vector<size_t> &grad_position;
  const GradAttr &grad_attr;
};

struct InputDataInfo {
  InputDataInfo(ValuePtr input, abstract::AbstractBasePtr abs, size_t serial_number = 0,
                std::string node_name = "Constant value", bool is_output = false, int64_t output_index = -1)
      : data(std::move(input)),
        abs(std::move(abs)),
        serial_number(serial_number),
        node_name(std::move(node_name)),
        is_output(is_output),
        output_index(output_index) {}
  ValuePtr data;
  abstract::AbstractBasePtr abs;
  size_t serial_number{0};
  std::string node_name;
  bool is_output{false};
  int64_t output_index{-1};
};

struct DumpLineInfo {
  DumpLineInfo() = default;
  DumpLineInfo(std::string node_name, size_t serial_number, std::vector<InputDataInfo> input_data,
               abstract::AbstractBasePtrList output_abs, bool is_bprop = false,
               std::pair<std::string, FuncGraphPtr> graph_with_key = {"", nullptr}, std::string python_stack = "",
               std::string trace_id = "")
      : node_name(std::move(node_name)),
        serial_number(serial_number),
        input_data(std::move(input_data)),
        output_abs(std::move(output_abs)),
        is_bprop(is_bprop),
        graph_with_key(std::move(graph_with_key)),
        python_stack(std::move(python_stack)),
        trace_id(trace_id) {}
  std::string node_name;
  size_t serial_number{0};
  std::vector<InputDataInfo> input_data;
  abstract::AbstractBasePtrList output_abs;
  bool is_bprop{false};
  std::pair<std::string, FuncGraphPtr> graph_with_key;
  std::string python_stack;
  std::string trace_id;
};

void DumpFuncIR(const FuncIRInfo &ir_info, const std::string &filename);
void DumpFuncIRData(const FuncIRInfo &ir_info, std::ostringstream &graph_buffer);
void DumpGradOperator(std::ostringstream &buffer, const std::vector<DumpLineInfo> &dump_lines_info);
void DumpSubGraphs(std::ostringstream &buffer, const std::vector<DumpLineInfo> &dump_lines_info);
void GenerateGraphRootDumpLineInfo(const ValuePtrList &root_gradient, size_t serial_number,
                                   std::vector<DumpLineInfo> *dump_lines_info);
void GenerateDumpLineInfo(const FuncVariablePtr &variable, const abstract::AbstractBasePtr &output_abs,
                          const InputDataInfo &dout_data, size_t serial_number,
                          std::vector<DumpLineInfo> *dump_lines_info);
void GenerateTupleGetItemLineInfo(std::vector<InputDataInfo> *input_data, size_t *serial_number,
                                  std::vector<DumpLineInfo> *dump_lines_info);
void GenerateReturnOperator(const mindspore::HashMap<BackwardNode *, std::vector<InputDataInfo>> &input_buffer,
                            const std::vector<std::pair<ValuePtr, FuncVariablePtr>> &cell_inputs,
                            const tensor::BaseTensorPtrList &weights, const std::vector<size_t> &grad_position,
                            const GradAttr &grad_attr, std::vector<DumpLineInfo> *dump_lines_info,
                            size_t *serial_number);
std::optional<InputDataInfo> GenerateGradInputsLineInfo(
  const mindspore::HashMap<BackwardNode *, std::vector<InputDataInfo>> &input_buffer,
  const std::vector<std::pair<ValuePtr, FuncVariablePtr>> &cell_inputs, const std::vector<size_t> &grad_position,
  const GradAttr &grad_attr, std::vector<DumpLineInfo> *dump_lines_info, size_t *serial_number);
std::optional<InputDataInfo> GenerateGradWeightsLineInfo(
  const mindspore::HashMap<BackwardNode *, std::vector<InputDataInfo>> &input_buffer,
  const tensor::BaseTensorPtrList &weights, const GradAttr &grad_attr, std::vector<DumpLineInfo> *dump_lines_info,
  size_t *serial_number);
void GenerateAddDumpLineInfo(const std::vector<InputDataInfo> &input_data, size_t serial_number,
                             std::vector<DumpLineInfo> *dump_lines_info);
std::pair<std::string, FuncGraphPtr> GenerateBpropSubGraph(const PrimitivePtr &prim,
                                                           abstract::AbstractBasePtrList &input_abs);
}  // namespace mindspore::pynative::autograd