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

#include "csrc/operator/npu/npu_activation_pass.h"
#include "csrc/operator/npu/npu_activation.h"

namespace mindspore {
namespace predict_c {
int NPUActivationPass::Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx) {
  if (subGraphDef == nullptr || graph == nullptr) {
    MS_LOGE("param is null");
    return RET_ERROR;
  }

  uint32_t opCount = subGraphDef->nodes()->size();
  for (uint32_t i = 0; i < opCount; i++) {
    auto nodeDef = subGraphDef->nodes()->GetAs<OpDef>(i);
    ActivationType activationType = ActivationType_NO_ACTIVATION;
    auto opType = GetOpType(*nodeDef);
    switch (opType) {
      case OpT_Conv2D: {
        auto conv2Dparams = nodeDef->attr_as_Conv2D();
        activationType = conv2Dparams->activationType();
        break;
      }
      case OpT_DeConv2D: {
        auto deconv2Dparams = nodeDef->attr_as_DeConv2D();
        activationType = deconv2Dparams->activationType();
        break;
      }
      default:
        break;
    }

    if (activationType == ActivationType::ActivationType_NO_ACTIVATION) {
      continue;
    }
    auto ret = AddActivationNode(graph, String(nodeDef->name()->c_str()), activationType);
    if (ret != RET_OK) {
      return ret;
    }
  }
  MS_LOGI("run npu activation pass succ");
  return RET_OK;
}

int NPUActivationPass::AddActivationNode(SubGraph *graph, const String &name, ActivationType activationType) {
  auto node = graph->GetNode(name);
  if (node == nullptr) {
    MS_LOGE("get node(%s) failed", name.c_str());
    return RET_ERROR;
  }
  if (node->OpArch() != kNPU) {
    return RET_OK;
  }

  String newNodeName = name + "_activation" + std::to_string(activationType);
  auto newNode = graph->InsertNodeAfter(node, newNodeName);
  if (newNode == nullptr) {
    MS_LOGE("add node fail,node name: %s", newNodeName.c_str());
    return RET_ERROR;
  }
  newNode->set_type("Activation");
  OpDesc desc;
  desc.type = OpT_Activation;
  desc.arch = kNPU;
  newNode->set_opdesc(desc);

  auto op = new NPUOpActivation(activationType, newNodeName);
  if (op == nullptr) {
    MS_LOGE("new NPUOpActivation fail,node name: %s", newNodeName.c_str());
    return RET_ERROR;
  }

  auto ret = op->InferShape(newNode->GetInputTensors(), newNode->GetOutputTensors());
  if (ret != RET_OK) {
    MS_LOGE("OpActivation InferShape Failed");
    return RET_ERROR;
  }
  ret = op->Init(newNode->GetInputTensors(), newNode->GetOutputTensors());
  if (ret != RET_OK) {
    MS_LOGE("OpActivation Init Failed");
    return RET_ERROR;
  }

  MS_LOGD("add npu activation succ,%s", newNodeName.c_str());
  newNode->set_op(op);

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
