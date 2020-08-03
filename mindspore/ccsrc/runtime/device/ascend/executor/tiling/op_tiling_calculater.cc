/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "op_tiling_calculater.h"

#include "dlfcn.h"
#include "register/op_tiling.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/device/ascend/dump/ge_dump.h"

namespace {
constexpr auto kLibTilingPath = "/usr/local/Ascend/opp/op_impl/built-in/liboptiling.so";
std::map<std::string, optiling::OpTilingFunc> tiling_func_map_;
}  // namespace

namespace mindspore {
namespace device {
namespace ascend {
void FeedTeOpTensorInputArg(NotNull<const CNodePtr &> cnode,
                            NotNull<std::vector<optiling::TeOpTensorArg> *> tensor_arg_list) {
  MS_LOG(INFO) << "FeedTeOpTensorInputArg start, node:" << cnode->fullname_with_scope();
  auto input_size = AnfAlgo::GetInputTensorNum(cnode.get());
  for (size_t i = 0; i < input_size; ++i) {
    auto input_node_with_index = AnfAlgo::GetPrevNodeOutput(cnode.get(), i);
    auto input_node = input_node_with_index.first;
    auto input_index = input_node_with_index.second;
    auto output_shape = AnfAlgo::GetOutputDeviceShape(input_node, input_index);
    auto output_format = AnfAlgo::GetOutputFormat(input_node, input_index);
    auto output_dtype = AnfAlgo::GetOutputDeviceDataType(input_node, input_index);
    auto iter = type_name_map.find(output_dtype);
    if (iter == type_name_map.end()) {
      MS_LOG(EXCEPTION) << "Cannot found typeId:" << output_dtype;
    }
    auto ge_output_dtype = iter->second;

    GetGeFormat(output_format, output_shape.size());

    optiling::TeOpTensorArg tensor_arg;
    optiling::TeOpTensor tensor;
    tensor_arg.arg_type = optiling::TA_SINGLE;
    tensor.dtype = ge_output_dtype;

    for (auto shape : output_shape) {
      if (shape == SIZE_MAX) {
        MS_LOG(INFO) << "Unknown Shape";
        tensor.shape.emplace_back(8192);
      } else {
        tensor.shape.emplace_back(shape);
      }
      MS_LOG(INFO) << "Debug tiling shape:" << shape;
    }
    tensor.format = "ND";
    tensor_arg.tensor.emplace_back(tensor);
    tensor_arg_list->emplace_back(tensor_arg);
  }
}

void FeedTeOpTensorOutputArg(NotNull<const CNodePtr &> cnode,
                             NotNull<std::vector<optiling::TeOpTensorArg> *> tensor_arg_list) {
  MS_LOG(INFO) << "FeedTeOpTensorOutputArg start, node:" << cnode->fullname_with_scope();
  auto output_size = AnfAlgo::GetOutputTensorNum(cnode.get());
  for (size_t i = 0; i < output_size; ++i) {
    auto output_shape = AnfAlgo::GetOutputDeviceShape(cnode.get(), i);
    auto output_format = AnfAlgo::GetOutputFormat(cnode.get(), i);
    GetGeFormat(output_format, output_shape.size());
    auto data_type = AnfAlgo::GetOutputDeviceDataType(cnode.get(), i);
    auto iter = type_name_map.find(data_type);
    if (iter == type_name_map.end()) {
      MS_LOG(EXCEPTION) << "Cannot found typeId:" << data_type;
    }

    // USE ge_dump.h
    GetGeDataType(data_type);

    optiling::TeOpTensorArg tensor_arg;
    optiling::TeOpTensor tensor;
    tensor_arg.arg_type = optiling::TA_SINGLE;
    tensor.dtype = iter->second;
    for (auto shape : output_shape) {
      if (shape == SIZE_MAX) {
        MS_LOG(INFO) << "Unknown Shape";
        tensor.shape.emplace_back(8192);
      } else {
        tensor.shape.emplace_back(shape);
      }
      MS_LOG(INFO) << "Debug tiling shape:" << shape;
    }
    tensor.format = "ND";
    tensor_arg.tensor.emplace_back(tensor);
    tensor_arg_list->emplace_back(tensor_arg);
  }
}

void OpTilingCalculater::Init() {
  MS_LOG(INFO) << "Start init OpTilingCalculater";
  dl_handle_ = dlopen(kLibTilingPath, RTLD_NOW | RTLD_GLOBAL);
  if (dl_handle_ == nullptr) {
    MS_LOG(EXCEPTION) << "dlopen liboptiling.so failed";
  }
  tiling_func_map_ = optiling::OpTilingInterf::RegisteredOpInterf();
  MS_LOG(INFO) << "tiling_func_map_ size:" << tiling_func_map_.size();
  for (const auto &iter : tiling_func_map_) {
    MS_LOG(INFO) << "Regist tiling func:" << iter.first;
  }
}

void OpTilingCalculater::CalculateTiling(const CNodePtr &cnode, NotNull<optiling::OpRunInfo *> op_run_info) {
  optiling::TeOpParas op_param;
  std::string op_type = AnfAlgo::GetCNodeName(cnode);
  MS_LOG(INFO) << "[DynamicShape] calculate tiling, op_type:" << op_type;

  FeedTeOpTensorInputArg(NOT_NULL(cnode), NOT_NULL(&op_param.inputs));
  FeedTeOpTensorOutputArg(NOT_NULL(cnode), NOT_NULL(&op_param.outputs));

  auto iter = tiling_func_map_.find(op_type);
  if (iter == tiling_func_map_.end()) {
    iter = tiling_func_map_.find("AutoTiling");
  }

  MS_LOG(INFO) << "Get tiling func:" << iter->first;
  // auto compile_info = AnfAlgo::GetNodeAttr<std::string>(cnode, "compile_info");
  auto compile_info = R"({"vars": {"ub_size": 131072, "core_num": 32, "dtype": "float32"}})";
  MS_LOG(INFO) << "Get compile_info:" << compile_info;

  if (iter != tiling_func_map_.end()) {
    bool ret = (iter->second)(op_type, op_param, compile_info, *op_run_info);
    if (!ret) {
      MS_LOG(EXCEPTION) << "Calculate tiling failed";
    }
  } else {
    MS_LOG(EXCEPTION) << "Tiling func not found";
  }
  MS_LOG(INFO) << "CalculateTiling success";
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
