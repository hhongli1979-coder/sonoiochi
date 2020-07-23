/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "runtime/device/ascend/kernel_select_ascend.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/device/kernel_info.h"
#include "ir/func_graph.h"
#include "backend/kernel_compiler/common_utils.h"
#include "backend/kernel_compiler/kernel_query.h"
#include "backend/kernel_compiler/kernel_build_info.h"
#include "common/trans.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace {
// sort format according the number of occurrences.
bool cmp_format_num(const std::pair<std::string, size_t> &a, const std::pair<std::string, size_t> &b) {
  if (a.second != b.second) {
    return a.second > b.second;
  } else if (b.first == kOpFormat_DEFAULT) {
    return a.second + 1 > b.second;
  } else if (a.first == kOpFormat_DEFAULT) {
    return a.second > b.second + 1;
  }
  return a.second > b.second;
}

TypeId GetPrimitivePrecision(const CNodePtr &cnode) {
  auto primitive = AnfAlgo::GetCNodePrimitive(cnode);
  MS_EXCEPTION_IF_NULL(primitive);

  TypeId except_type = kTypeUnknown;
  if (primitive->GetAttr(kAttrFixPrecision) != nullptr) {
    auto strExceptDtype = GetValue<std::string>(primitive->GetAttr(kAttrFixPrecision));
    if (strExceptDtype == "float16") {
      except_type = kNumberTypeFloat16;
    } else if (strExceptDtype == "float32") {
      except_type = kNumberTypeFloat32;
    } else {
      MS_LOG(EXCEPTION) << "The fix precision must be float16 or float32, but got" << strExceptDtype;
    }
  }

  return except_type;
}

bool CanDefaultToFracNZ(const std::vector<size_t> &shape) {
  if (shape.empty()) {
    return true;
  }

  if (shape.size() == 1) {
    return shape[0] == 1 || shape[0] % kCubeSize == 0;
  }

  // If last 2 dims of default shape is (1,x) or (x,1), it is equal to nz
  // Here x can be 1 or x % kCubeSize == 0
  int oneCount = 0;
  int cubeCount = 0;
  for (size_t i = 1; i <= shape.size(); ++i) {
    if (i > 2) {
      break;
    }
    if (shape[shape.size() - i] == 1) {
      ++oneCount;
    } else if (shape[shape.size() - i] % kCubeSize == 0) {
      ++cubeCount;
    }
  }
  return (oneCount == 1 && cubeCount == 1) || oneCount == 2;
}

bool CanFracNZToDefault(const std::vector<size_t> &shape) {
  return false;
}

bool CanDefaultTo5HD(const std::vector<size_t> &shape) {
  if (shape.empty()) {
    return true;
  }

  if (shape.size() == 1) {
    return shape[0] == 1;
  }

  return false;
}

bool Can5HDToDefault(const std::vector<size_t> &shape) {
  return false;
}

std::map<std::pair<std::string, std::string>, std::function<bool(const std::vector<size_t> &)>>
  equal_format_check_list = {{{kOpFormat_DEFAULT, kOpFormat_FRAC_NZ}, CanDefaultToFracNZ},
                             {{kOpFormat_FRAC_NZ, kOpFormat_DEFAULT}, CanFracNZToDefault},
                             {{kOpFormat_DEFAULT, kOpFormat_NC1HWC0}, CanDefaultTo5HD},
                             {{kOpFormat_NC1HWC0, kOpFormat_DEFAULT}, Can5HDToDefault}};
}  // namespace

void ResetKernelBuildInfo(const CNodePtr &kernel_node) {
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  for (size_t input_index = 0; input_index < input_num; ++input_index) {
    auto input_kernel_node = AnfAlgo::GetInputNode(kernel_node, input_index);
    MS_EXCEPTION_IF_NULL(input_kernel_node);
    auto kernel_with_index = AnfAlgo::VisitKernel(input_kernel_node, 0);
    if (!kernel::IsWeightBoundary(kernel_with_index.first)) {
      continue;
    }
    // reset format and dtype.
    kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
    builder.SetOutputsFormat(std::vector<std::string>{kOpFormat_DEFAULT});
    builder.SetOutputsDeviceType(std::vector<TypeId>{kTypeUnknown});
    AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), input_kernel_node.get());
  }
}

void UpdateKernelInfo(const std::vector<AnfNodePtr> &node_list) {
  for (size_t i = 0; i < node_list.size(); ++i) {
    // select nodes in subgraph.
    auto anf_node = node_list[i];
    MS_EXCEPTION_IF_NULL(anf_node);
    auto cnode = anf_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto fix_precision_type = GetPrimitivePrecision(cnode);
    if (fix_precision_type != kTypeUnknown) {
      std::vector<std::shared_ptr<kernel::KernelBuildInfo>> kernel_info_list;
      kernel::KernelQuery(cnode, &kernel_info_list, KernelType::AKG_KERNEL);

      for (size_t index = 0; index < kernel_info_list.size(); ++index)
        // only math the first input
        if (kernel_info_list[index]->GetInputDeviceType(0) == fix_precision_type &&
            kernel_info_list[index]->GetInputFormat(0) == AnfAlgo::GetPrevNodeOutputFormat(cnode, 0) &&
            AnfAlgo::GetInputDeviceDataType(cnode, 0) != fix_precision_type) {
          auto selected_kernel_info_ptr = kernel_info_list[index];
          ResetKernelBuildInfo(cnode);
          AnfAlgo::SetSelectKernelBuildInfo(selected_kernel_info_ptr, cnode.get());
          SetTensorDeviceInfo(*selected_kernel_info_ptr, cnode);
          break;
        }
    }
  }
}

std::vector<int> DefaultToFracNZAxis(const std::vector<size_t> &ori_shape, const std::vector<int> &axis) {
  std::vector<int> frac_nz_axis = axis;
  auto shape_len = ori_shape.size();
  for (size_t i = 0; i < axis.size(); ++i) {
    auto axis_idx = (frac_nz_axis[i] + shape_len) % shape_len;
    if (axis_idx == shape_len - 1) {
      frac_nz_axis[i] = axis_idx - 1;
      frac_nz_axis.push_back(axis_idx + 2);
    } else if (axis_idx == shape_len - 2) {
      frac_nz_axis[i] = axis_idx + 1;
      frac_nz_axis.push_back(axis_idx + 2);
    } else {
      frac_nz_axis[i] = axis_idx;
    }
  }
  return frac_nz_axis;
}

std::vector<size_t> GetReducedFracNZShape(const std::vector<size_t> &ori_shape, const std::vector<int> &axis,
                                          bool keep_dims) {
  std::vector<size_t> result;
  std::set<size_t> positive_idx;
  for (const auto &a : axis) {
    positive_idx.insert(a >= 0 ? a : ori_shape.size() + a);
  }
  for (size_t i = 0; i < ori_shape.size(); ++i) {
    if (positive_idx.count(i) == 0) {
      result.push_back(ori_shape[i]);
    } else if (keep_dims) {
      result.push_back(1);
    }
  }
  return result;
}

void UpdateFracNZReduceOp(const CNodePtr &cnode, const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &mng) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(mng);
  auto input_format = AnfAlgo::GetPrevNodeOutputFormat(cnode, 0);
  if (input_format == kOpFormat_FRAC_NZ) {
    // Clone primitive to modify it
    auto prim = GetCNodePrimitive(cnode);
    auto new_prim = std::make_shared<Primitive>(*prim);
    auto new_prim_node = NewValueNode(new_prim);
    cnode->set_input(0, new_prim_node);

    auto axis_value = new_prim->GetAttr(kAttrAxis);
    std::vector<int> default_axis;
    if (axis_value->isa<ValueList>()) {
      auto value_list = dyn_cast<ValueList>(axis_value);
      for (const auto &item : value_list->value()) {
        if (item->isa<Int32Imm>()) {
          default_axis.push_back(GetValue<int32_t>(item));
        }
      }
    } else if (axis_value->isa<ValueTuple>()) {
      auto value_tuple = dyn_cast<ValueTuple>(axis_value);
      for (const auto &item : value_tuple->value()) {
        if (item->isa<Int32Imm>()) {
          default_axis.push_back(GetValue<int32_t>(item));
        }
      }
    } else {
      MS_LOG(ERROR) << "Axis attr type is not correct!";
    }
    auto infer_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, 0);
    std::vector<int> frac_nz_axis = DefaultToFracNZAxis(infer_shape, default_axis);
    AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue<std::vector<int>>(frac_nz_axis), cnode);
    auto output_shape = AnfAlgo::GetOutputInferShape(cnode, 0);
    if (output_shape.size() == 1) {
      AnfAlgo::SetNodeAttr(kAttrOutputDefault, MakeValue<bool>(true), cnode);
    }
  }

  // If ReduceSum's output is 1d and not Default format, convert it to Default format
  auto out_format = AnfAlgo::GetOutputFormat(cnode, 0);
  if (out_format == kOpFormat_DEFAULT || !AnfAlgo::HasNodeAttr(kAttrOutputDefault, cnode)) {
    return;
  }
  auto infer_shape = AnfAlgo::GetOutputInferShape(cnode, 0);
  // Insert EquivFormat node, then select kernel info again
  std::vector<AnfNodePtr> trans_inputs;
  trans_inputs.push_back(NewValueNode(prim::kPrimEquivFormat));
  trans_inputs.push_back(cnode);
  CNodePtr trans_node = func_graph->NewCNode(trans_inputs);
  auto out_shape = AnfAlgo::GetOutputInferShape(cnode, 0);
  AnfAlgo::SetOutputInferTypeAndShape({AnfAlgo::GetPrevNodeOutputInferDataType(cnode, 0)},
                                      {out_shape}, trans_node.get());
  AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue<std::vector<std::string>>({"x"}), trans_node);
  AnfAlgo::SetNodeAttr(kAttrTargetShape, MakeValue<std::vector<size_t>>(out_shape), trans_node);

  if (trans_node->kernel_info() == nullptr) {
    trans_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  }
  SelectKernelInfo(trans_node, KernelType::AKG_KERNEL);
  mng->Replace(cnode, trans_node);
}

std::set<std::string> GetInputFormats(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  std::set<std::string> formats;
  for (size_t i = 0; i < AnfAlgo::GetInputTensorNum(cnode); ++i) {
    auto input_kernel_node = AnfAlgo::VisitKernel(cnode->input(i + 1), 0).first;
    MS_EXCEPTION_IF_NULL(input_kernel_node);
    if (input_kernel_node->isa<CNode>()) {
      formats.insert(AnfAlgo::GetPrevNodeOutputFormat(cnode, i));
    } else {
      formats.insert(AnfAlgo::GetOutputFormat(input_kernel_node, 0));
    }
  }
  return formats;
}

void GetDefaultFormat(const CNodePtr &kernel_node, std::string *default_format, bool *use_same_format) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  MS_EXCEPTION_IF_NULL(default_format);
  MS_EXCEPTION_IF_NULL(use_same_format);
  std::unordered_map<std::string, size_t> all_input_formats;
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  for (size_t i = 0; i < input_num; ++i) {
    auto input_kernel_node = AnfAlgo::VisitKernel(kernel_node->input(i + 1), 0).first;
    MS_EXCEPTION_IF_NULL(input_kernel_node);
    if (!input_kernel_node->isa<Parameter>()) {
      ++all_input_formats[AnfAlgo::GetPrevNodeOutputFormat(kernel_node, i)];
      continue;
    }
    auto para = input_kernel_node->cast<ParameterPtr>();
    if (AnfAlgo::GetOutputDeviceDataType(para, 0) != kTypeUnknown) {
      ++all_input_formats[AnfAlgo::GetOutputFormat(para, 0)];
      continue;
    }
    *use_same_format = false;
  }

  if (all_input_formats.empty()) {
    // all inputs are parameter.
    *default_format = kOpFormat_NC1HWC0;
  } else {
    std::vector<std::pair<std::string, size_t>> pairs;
    for (auto iter = all_input_formats.begin(); iter != all_input_formats.end(); ++iter) {
      pairs.push_back(std::make_pair(iter->first, iter->second));
    }

    std::sort(pairs.begin(), pairs.end(), cmp_format_num);
    *default_format = pairs.begin()->first;
  }

  for (size_t i = 0; i < input_num; ++i) {
    auto input_kernel_node = AnfAlgo::VisitKernel(kernel_node->input(i + 1), 0).first;
    MS_EXCEPTION_IF_NULL(input_kernel_node);
    if (!input_kernel_node->isa<Parameter>() ||
        AnfAlgo::GetOutputDeviceDataType(input_kernel_node, 0) != kTypeUnknown) {
      continue;
    }
    auto weight_infer_shape = AnfAlgo::GetOutputInferShape(input_kernel_node, 0);
    if (weight_infer_shape.size() < 2 && *default_format == kOpFormat_FRAC_NZ) {
      *default_format = kOpFormat_DEFAULT;
      *use_same_format = true;
      break;
    }
  }
}

void UpdateInputsKernelInfo(const CNodePtr &kernel_node, const std::vector<AnfNodePtr> &input_list,
                            std::vector<std::string> *graph_input_format, std::vector<TypeId> *graph_input_type) {
  MS_EXCEPTION_IF_NULL(graph_input_format);
  MS_EXCEPTION_IF_NULL(graph_input_type);
  // We set dtype to inputs of graph kernel subgraph same as infer dtypes.
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  for (size_t i = 0; i < input_num; ++i) {
    auto input_kernel_node = AnfAlgo::VisitKernel(kernel_node->input(i + 1), 0).first;
    MS_EXCEPTION_IF_NULL(input_kernel_node);

    if (!input_kernel_node->isa<Parameter>()) {
      // subgraph parameter from output of other nodes.
      graph_input_format->push_back(AnfAlgo::GetPrevNodeOutputFormat(kernel_node, i));
      graph_input_type->push_back(AnfAlgo::GetPrevNodeOutputDeviceDataType(kernel_node, i));
      continue;
    }

    auto para = input_kernel_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (AnfAlgo::GetOutputDeviceDataType(para, 0) != kTypeUnknown) {
      // parameter already selected.
      graph_input_format->push_back(AnfAlgo::GetOutputFormat(para, 0));
      graph_input_type->push_back(AnfAlgo::GetOutputDeviceDataType(para, 0));
      continue;
    }

    // weight parameter.
    graph_input_format->push_back(kOpFormat_DEFAULT);
    graph_input_type->push_back(AnfAlgo::GetOutputInferDataType(input_kernel_node, 0));
  }

  for (size_t i = 0; i < input_num; ++i) {
    kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
    std::vector<std::string> outputs_format = {(*graph_input_format)[i]};
    std::vector<TypeId> outputs_device_type = {(*graph_input_type)[i]};
    builder.SetOutputsFormat(outputs_format);
    builder.SetOutputsDeviceType(outputs_device_type);
    AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), input_list[i].get());
  }
}

void UpdateInputsKernelInfo(const CNodePtr &kernel_node, const std::vector<AnfNodePtr> &input_list,
                            const std::string &default_format, bool use_same_format,
                            std::vector<std::string> *graph_input_format, std::vector<TypeId> *graph_input_type) {
  MS_EXCEPTION_IF_NULL(graph_input_format);
  MS_EXCEPTION_IF_NULL(graph_input_type);
  // We set same format to all inputs of graph kernel subgraph, and process this latter.
  // We set dtype to inputs of graph kernel subgraph same as infer dtypes.
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  for (size_t i = 0; i < input_num; ++i) {
    auto input_kernel_node = AnfAlgo::VisitKernel(kernel_node->input(i + 1), 0).first;
    MS_EXCEPTION_IF_NULL(input_kernel_node);
    if (use_same_format) {
      graph_input_format->push_back(default_format);
      graph_input_type->push_back(AnfAlgo::GetPrevNodeOutputDeviceDataType(kernel_node, i));
      continue;
    }

    if (!input_kernel_node->isa<Parameter>()) {
      // subgraph parameter from output of other nodes.
      graph_input_format->push_back(AnfAlgo::GetPrevNodeOutputFormat(kernel_node, i));
      graph_input_type->push_back(AnfAlgo::GetPrevNodeOutputDeviceDataType(kernel_node, i));
      continue;
    }

    auto para = input_kernel_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (AnfAlgo::GetOutputDeviceDataType(para, 0) != kTypeUnknown) {
      // parameter already selected.
      graph_input_format->push_back(AnfAlgo::GetOutputFormat(para, 0));
      graph_input_type->push_back(AnfAlgo::GetOutputDeviceDataType(para, 0));
      continue;
    }

    // weight parameter.
    graph_input_format->push_back(default_format);
    graph_input_type->push_back(AnfAlgo::GetOutputInferDataType(input_kernel_node, 0));
  }

  for (size_t i = 0; i < input_num; ++i) {
    kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
    std::vector<std::string> outputs_format = {(*graph_input_format)[i]};
    std::vector<TypeId> outputs_device_type = {(*graph_input_type)[i]};
    builder.SetOutputsFormat(outputs_format);
    builder.SetOutputsDeviceType(outputs_device_type);
    AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), input_list[i].get());
  }
}

bool InferNodeForamt(const std::vector<std::pair<AnfNodePtr, size_t>> &output_index,
                     const std::vector<AnfNodePtr> &node_list, const FuncGraphPtr &func_graph,
                     const FuncGraphManagerPtr &mng) {
  MS_EXCEPTION_IF_NULL(mng);
  bool success = true;
  std::vector<CNodePtr> equiv_format_list;
  for (size_t i = 0; i < node_list.size(); ++i) {
    auto anf_node = node_list[i];
    MS_EXCEPTION_IF_NULL(anf_node);
    auto cnode = anf_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    std::vector<std::string> support_list = {kOpFormat_FRAC_NZ, kOpFormat_DEFAULT};
    auto input_formats = GetInputFormats(cnode);
    MS_LOG(INFO) << cnode->DebugString(1) << " input formats inculde " << input_formats.size() << std::endl;

    if (input_formats.size() == 0) {
      success = false;
      break;
    }
    bool all_input_format_support =
      std::all_of(input_formats.begin(), input_formats.end(), [support_list](std::string format)->bool {
        return find(support_list.begin(), support_list.end(), format) != support_list.end();
      });
    MS_LOG(INFO) << "Check condition " << all_input_format_support << std::endl;

    cnode->set_kernel_info(std::make_shared<device::KernelInfo>());

    if (input_formats.size() > 1) {
      if (!all_input_format_support) {
        MS_LOG(DEBUG) << "Some input format is not supported yet, rollback.";
        success = false;
        break;
      }

      std::string target_format;
      for (size_t i = 0; i < support_list.size(); ++i) {
        if (input_formats.count(support_list[i]) != 0) {
          target_format = support_list[i];
          break;
        }
      }
      MS_LOG(INFO) << "target format is " << target_format;

      // Handle different input
      size_t input_num = AnfAlgo::GetInputTensorNum(cnode);
      std::vector<size_t> convert_list;
      for (size_t i = 0; i < input_num; ++i) {
        auto input_kernel_node = AnfAlgo::VisitKernel(cnode->input(i + 1), 0).first;
        MS_EXCEPTION_IF_NULL(input_kernel_node);
        std::string current_format;
        if (!input_kernel_node->isa<Parameter>()) {
          current_format = AnfAlgo::GetPrevNodeOutputFormat(cnode, i);
        } else {
          auto para = input_kernel_node->cast<ParameterPtr>();
          if (AnfAlgo::GetOutputDeviceDataType(para, 0) != kTypeUnknown) {
            current_format = AnfAlgo::GetOutputFormat(para, 0);
          }
        }

        if (target_format != current_format) {
          auto infer_shape = AnfAlgo::GetPrevNodeOutputInferShape(cnode, i);
          auto can_conv = equal_format_check_list[make_pair(current_format, target_format)](infer_shape);
          if (can_conv) {
            convert_list.push_back(i);
          } else {
            MS_LOG(DEBUG) << "Some input format is not supported yet, rollback.";
            success = false;
            break;
          }
        }
      }

      // If not success, return
      if (success == false) {
        break;
      }

      for (size_t i: convert_list) {
        // Insert EquivFormat for each input
        auto input = cnode->input(i + 1);
        std::vector<AnfNodePtr> trans_inputs;
        trans_inputs.push_back(NewValueNode(std::make_shared<Primitive>("EquivFormat")));
        trans_inputs.push_back(input);
        CNodePtr trans_node = func_graph->NewCNode(trans_inputs);
        TypeId type;
        if (input->isa<Parameter>() || IsValueNode<tensor::Tensor>(input)) {
          type = AnfAlgo::GetOutputInferDataType(input, 0);
        } else {
          type = AnfAlgo::GetPrevNodeOutputInferDataType(input, 0);
        }
        auto out_shape = AnfAlgo::GetOutputInferShape(input, 0);
        AnfAlgo::SetOutputInferTypeAndShape({type},
                                            {out_shape}, trans_node.get());
        AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue<std::vector<std::string>>({"x"}), trans_node);
        auto target_shape = trans::TransShapeToDevice(out_shape, target_format);
        AnfAlgo::SetNodeAttr(kAttrTargetShape, MakeValue<std::vector<size_t>>(target_shape), trans_node);

        if (trans_node->kernel_info() == nullptr) {
          trans_node->set_kernel_info(std::make_shared<device::KernelInfo>());
        }
        SelectKernelInfo(trans_node, KernelType::AKG_KERNEL);
        mng->Replace(input, trans_node);
        equiv_format_list.push_back(trans_node);
      }
    }

    SelectKernelInfo(cnode, KernelType::AKG_KERNEL);
    // Update ReduceSum
    if (IsPrimitiveCNode(cnode, prim::kPrimReduceSum)) {
      UpdateFracNZReduceOp(cnode, func_graph, mng);
    }
  }

  if (!success) {
    auto node_users = mng->node_users();
    for (size_t i = 0; i < equiv_format_list.size(); ++i) {
      auto anf_node = equiv_format_list[i];
      MS_EXCEPTION_IF_NULL(anf_node);
      auto cnode = anf_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);

      if (IsPrimitiveCNode(cnode, prim::kPrimEquivFormat)) {
        // Remove EquivFormat for each input
        auto ori_input = cnode->input(1);
        auto user_idx = node_users[cnode].pop();
        auto user_cnode = user_idx.first->cast<CNodePtr>();
        MS_EXCEPTION_IF_NULL(user_cnode);
        std::vector<AnfNodePtr> ori_inputs = user_cnode->inputs();
        ori_inputs[user_idx.second] = ori_input;
        mng->Replace(cnode, ori_input);

        SelectKernelInfo(user_cnode, KernelType::AKG_KERNEL);
      }
    }
  }
  return success;
}

void CheckFormatsAndDtypes(const CNodePtr &kernel_node, const std::vector<AnfNodePtr> &input_list,
                           const FuncGraphManagerPtr &mng, const std::string &default_format,
                           std::vector<std::string> *graph_input_format, std::vector<TypeId> *graph_input_type,
                           std::vector<bool> *need_update) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  MS_EXCEPTION_IF_NULL(mng);
  MS_EXCEPTION_IF_NULL(graph_input_format);
  MS_EXCEPTION_IF_NULL(graph_input_type);
  MS_EXCEPTION_IF_NULL(need_update);
  // check graph input format and dtype use inner ops.
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (graph_input_format->size() != input_num || graph_input_type->size() != input_num ||
      need_update->size() != input_num) {
    MS_LOG(EXCEPTION) << "Graph input format size is not equal to input num of cnode[" << kernel_node->DebugString()
                      << "], [" << graph_input_format->size() << "] != [" << input_num << "]";
  }
  auto &node_users = mng->node_users();
  for (size_t i = 0; i < input_num; ++i) {
    auto &input = input_list[i];
    auto iter = node_users.find(input);
    if (iter == node_users.end() || iter->second.empty()) {
      continue;
    }
    for (auto &node_user : iter->second) {
      if (node_user.first->kernel_info() == nullptr || !node_user.first->kernel_info()->has_build_info()) {
        // maybe not a real kernel.
        continue;
      }
      auto user_format = AnfAlgo::GetInputFormat(node_user.first, IntToSize(node_user.second - 1));
      if (user_format != (*graph_input_format)[i]) {
        MS_LOG(WARNING) << "Users of input: [" << i << "][" << input->DebugString(2) << " of ["
                        << kernel_node->DebugString()
                        << "] selected different format. we use defult: " << default_format;
        (*graph_input_format)[i] = default_format;
        (*need_update)[i] = true;
      }

      if (kernel_node->input(i + 1)->isa<Parameter>() ||
          AnfAlgo::GetInputDeviceDataType(node_user.first, IntToSize(node_user.second - 1)) == (*graph_input_type)[i]) {
        continue;
      }

      TypeId default_dtype = AnfAlgo::GetOutputInferDataType(input, 0);
      MS_LOG(WARNING) << "Users of input: [" << i << "][" << input->DebugString(2) << " of ["
                      << kernel_node->DebugString()
                      << "] selected different dtype. we use default: " << TypeIdLabel(default_dtype);
      (*graph_input_type)[i] = default_dtype;
      (*need_update)[i] = true;
    }
  }
}

void UpdateFormatsAndDtypes(const CNodePtr &kernel_node, const std::vector<AnfNodePtr> &node_list,
                            const std::vector<AnfNodePtr> &input_list, const std::vector<bool> &need_update,
                            const std::vector<std::string> &graph_input_format,
                            const std::vector<TypeId> &graph_input_type) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  // update graph input format and dtype use inner ops.
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (graph_input_format.size() != input_num || graph_input_type.size() != input_num ||
      need_update.size() != input_num) {
    MS_LOG(EXCEPTION) << "Graph input format size is not equal to input num of cnode[" << kernel_node->DebugString()
                      << "], [" << graph_input_format.size() << "] != [" << input_num << "]";
  }
  for (size_t i = 0; i < input_num; ++i) {
    if (!need_update[i]) {
      continue;
    }

    kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
    std::vector<std::string> outputs_format = {graph_input_format[i]};
    std::vector<TypeId> outputs_device_type = {graph_input_type[i]};
    builder.SetOutputsFormat(outputs_format);
    builder.SetOutputsDeviceType(outputs_device_type);
    AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), input_list[i].get());
  }

  ResetKernelBuildInfo(kernel_node);
  // select nodes in subgraph again.
  for (size_t i = 0; i < node_list.size(); ++i) {
    auto anf_node = node_list[i];
    MS_EXCEPTION_IF_NULL(anf_node);
    auto cnode = anf_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
    size_t cnode_input_num = AnfAlgo::GetInputTensorNum(cnode);
    for (size_t j = 0; j < cnode_input_num; ++j) {
      auto input_node = cnode->input(j + 1);
      MS_EXCEPTION_IF_NULL(input_node);
      if (!IsValueNode<tensor::Tensor>(input_node)) {
        continue;
      }
      // reset format and dtype of const tensor.
      builder.SetOutputsFormat(std::vector<std::string>{kOpFormat_DEFAULT});
      builder.SetOutputsDeviceType(std::vector<TypeId>{kTypeUnknown});
      AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), input_node.get());
    }
    SelectKernelInfo(node_list[i]->cast<CNodePtr>(), KernelType::AKG_KERNEL);
  }
}

void SetGraphKernelInfo(const CNodePtr &kernel_node, const std::vector<std::pair<AnfNodePtr, size_t>> &output_index,
                        const std::vector<std::string> &graph_input_format,
                        const std::vector<TypeId> &graph_input_type) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<std::string> graph_output_format;
  std::vector<TypeId> graph_output_type;
  for (size_t i = 0; i < output_index.size(); ++i) {
    auto const &output = output_index[i];
    graph_output_format.push_back(AnfAlgo::GetOutputFormat(output.first, output.second));
    TypeId output_type(kTypeUnknown);
    if (output.first->isa<CNode>()) {
      output_type = AnfAlgo::GetCNodeOutputPrecision(output.first);
    }
    if (output_type == kTypeUnknown) {
      output_type = AnfAlgo::GetOutputDeviceDataType(output.first, output.second);
    }
    graph_output_type.push_back(output_type);
  }

  kernel::KernelBuildInfo::KernelBuildInfoBuilder graph_info_builder;
  graph_info_builder.SetInputsFormat(graph_input_format);
  graph_info_builder.SetInputsDeviceType(graph_input_type);
  graph_info_builder.SetOutputsFormat(graph_output_format);
  graph_info_builder.SetOutputsDeviceType(graph_output_type);
  graph_info_builder.SetProcessor(kernel::Processor::AICORE);
  graph_info_builder.SetKernelType(KernelType::AKG_KERNEL);
  graph_info_builder.SetFusionType(kernel::FusionType::OPAQUE);
  auto graph_selected_info = graph_info_builder.Build();
  MS_EXCEPTION_IF_NULL(graph_selected_info);
  AnfAlgo::SetSelectKernelBuildInfo(graph_selected_info, kernel_node.get());
  SetTensorDeviceInfo(*graph_selected_info, kernel_node);
}

void SelectGraphKernelInfo(const CNodePtr &kernel_node, const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  MS_EXCEPTION_IF_NULL(func_graph);

  // collect input info of funcgraph
  std::vector<AnfNodePtr> node_list;
  std::vector<AnfNodePtr> input_list;
  std::vector<AnfNodePtr> output_list;
  kernel::GetValidKernelNodes(func_graph, &node_list, &input_list, &output_list);
  if (input_list.size() != kernel_node->inputs().size() - 1) {
    MS_EXCEPTION(ArgumentError) << "Input num of funcgraph[" << func_graph->ToString() << "] not equal input of cnode["
                                << kernel_node->DebugString() << "], [%" << input_list.size() << "] != ["
                                << kernel_node->inputs().size() << "]";
  }

  auto mng = func_graph->manager();
  if (mng == nullptr) {
    mng = Manage(func_graph, true);
  }

  // First round, infer format with input's format even there are different input formats
  std::vector<std::string> graph_input_format;
  std::vector<TypeId> graph_input_type;
  UpdateInputsKernelInfo(kernel_node, input_list, &graph_input_format, &graph_input_type);

  auto output_index = kernel::GetOutputIndex(node_list, input_list, output_list);
  bool success = InferNodeForamt(output_index, node_list, func_graph, mng);

  std::string default_format;
  bool use_same_format = true;
  GetDefaultFormat(kernel_node, &default_format, &use_same_format);

  if (!success) {
    // If can't solve format conflict, insert TransData outside graph kernel
    graph_input_format.clear();
    graph_input_type.clear();
    UpdateInputsKernelInfo(kernel_node, input_list, default_format, use_same_format, &graph_input_format,
                          &graph_input_type);

    (void)InferNodeForamt(output_index, node_list, func_graph, mng);
  }

  node_list.clear();
  input_list.clear();
  output_list.clear();
  kernel::GetValidKernelNodes(func_graph, &node_list, &input_list, &output_list);

  // update graph input format and dtype use inner ops.
  std::vector<bool> need_update(AnfAlgo::GetInputTensorNum(kernel_node), false);
  CheckFormatsAndDtypes(kernel_node, input_list, mng, default_format, &graph_input_format, &graph_input_type,
                        &need_update);
  UpdateFormatsAndDtypes(kernel_node, node_list, input_list, need_update, graph_input_format, graph_input_type);

  // set fix_precision for kernel when the me prim has fix_precision attr
  UpdateKernelInfo(node_list);

  output_index = kernel::GetOutputIndex(node_list, input_list, output_list);
  SetGraphKernelInfo(kernel_node, output_index, graph_input_format, graph_input_type);
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
