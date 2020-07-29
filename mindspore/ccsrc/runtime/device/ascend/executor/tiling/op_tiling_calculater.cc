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

namespace {
constexpr auto kLibTilingPath = "/usr/local/Ascend/opp/op_impl/built-in/liboptiling.so";
std::map<std::string, optiling::OpTilingFunc> tiling_func_map_;
}

namespace mindspore {
namespace device {
namespace ascend {
void FeedTeOpTensorArg(std::vector<AnfNodePtr> &inputs, NotNull<std::vector<optiling::TeOpTensorArg> *> tensor_arg_list) {
  for (auto &input : inputs) {
    optiling::TeOpTensorArg tensor_arg;
    optiling::TeOpTensor tensor;
    tensor_arg.arg_type = optiling::TA_SINGLE;
    auto shapes = AnfAlgo::GetOutputInferShape(input, 0);
    for (auto shape : shapes) {
      tensor.shape.emplace_back(shape);
    }
    tensor.format = AnfAlgo::GetInputFormat(input, 0);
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
  for (const auto& iter : tiling_func_map_) {
    MS_LOG(INFO) << "Regist tiling func:" << iter.first;
  }
}

bool OpTilingCalculater::CalculateTiling(const CNodePtr &cnode, NotNull<optiling::OpRunInfo *> op_run_info) {
  optiling::TeOpParas op_param;
  std::string op_type = AnfAlgo::GetCNodeName(cnode);
  MS_LOG(INFO) << "[DynamicShape] calculate tiling, op_type:" << op_type;

  auto inputs = cnode->inputs();
  auto outputs = AnfAlgo::GetAllOutput(cnode);

  FeedTeOpTensorArg(inputs, NOT_NULL(&op_param.inputs));
  FeedTeOpTensorArg(outputs, NOT_NULL(&op_param.outputs));

  auto iter = tiling_func_map_.find(op_type);
  if (iter == tiling_func_map_.end()) {
    iter = tiling_func_map_.find("AutoTiling");
  }

  auto compile_info = AnfAlgo::GetNodeAttr<std::string>(cnode, "compile_info");

  if (iter != tiling_func_map_.end()) {
    bool ret = (iter->second)(op_type, op_param, compile_info, *op_run_info);
    if (!ret) {
      MS_LOG(EXCEPTION) << "Calculate tiling failed";
    }
  } else {
    MS_LOG(EXCEPTION) << "Tiling func not found";
  }
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
