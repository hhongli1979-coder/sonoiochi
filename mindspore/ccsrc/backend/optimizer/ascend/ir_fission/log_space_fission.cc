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
#include "backend/optimizer/ascend/ir_fission/log_space_fission.h"
#include <vector>
#include <memory>
#include <string>
#include "backend/session/anf_runtime_algorithm.h"
#include "frontend/optimizer/opt.h"
#include "backend/optimizer/common/helper.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kLogSpaceInputNum = 4;

tensor::TensorPtr CreateTensor(const AnfNodePtr &node) {
  // 1 create tensor
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  int64_t step = AnfAlgo::GetNodeAttr<int64_t>(cnode, "steps"); // 获取属性的值
  int64_t dtype_int = AnfAlgo::GetNodeAttr<int64_t>(cnode, "dtype"); // 获取属性的值

  // 2 set value of tensor
  if (dtype_int == 0){
    std::vector<float16> assist_data;
    auto out_shape = AnfAlgo::GetOutputInferShape(cnode, 0);
    std::vector<int64_t> output_shape = {SizeToLong(out_shape[0])};
    for (int index = 0; index < step; index++) {
      assist_data.push_back(float16(index));
    }
    auto output_dtype = kFloat16;
    auto assist_tensor = TensorConstructUtils::CreateTensor(output_dtype, output_shape, assist_data.data());
    return assist_tensor;
  } else{
    std::vector<float> assist_data;
    auto out_shape = AnfAlgo::GetOutputInferShape(cnode, 0);
    std::vector<int64_t> output_shape = {SizeToLong(out_shape[0])};
    for (int index = 0; index < step; index++) {
      assist_data.push_back(float(index));
    }
    auto output_dtype = kFloat32;
    auto assist_tensor = TensorConstructUtils::CreateTensor(output_dtype, output_shape, assist_data.data());
    return assist_tensor;
  }
}
}  // namespace

const BaseRef LOGSPACEFISSION::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  auto log_space_prim = std::make_shared<Primitive>(kLogSpaceOpName);
  return VectorRef({log_space_prim, Xs});
}

const AnfNodePtr LOGSPACEFISSION::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  if (cnode->size() != kLogSpaceInputNum + 1) {
    MS_LOG(INFO) << "The node " << cnode->DebugString() << " is not equal to " << kLogSpaceInputNum << " inputs";
    return nullptr;
  }

  std::vector<AnfNodePtr> new_inputs{NewValueNode(std::make_shared<Primitive>(kLogSpaceOpName))};
  auto assist_tensor = CreateTensor(cnode);
  MS_LOG(WARNING) << "file: " <<__FILE__ << " line:" <<__LINE__ << "tostring: " <<assist_tensor->ToString();
  auto assist_const = kernel_graph->NewValueNode(assist_tensor);
  new_inputs.insert(new_inputs.end(), cnode->inputs().begin() + 1, cnode->inputs().end());
  new_inputs.push_back(assist_const);

  CNodePtr new_cnode = graph->NewCNode(new_inputs);
  MS_EXCEPTION_IF_NULL(new_cnode);
  new_cnode->set_abstract(cnode->abstract());
  new_cnode->set_scope(cnode->scope());
  AnfAlgo::CopyNodeAttrs(cnode, new_cnode);
  return new_cnode;
}
}  // namespace opt
}  // namespace mindspore