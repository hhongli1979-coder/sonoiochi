/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#include "pipeline/jit/parse/auto_monad.h"
#include "utils/flags.h"
#include "base/core_ops.h"

namespace mindspore::parse {

static PrimitivePtr GetPrimitive(const CNodePtr &cnode) {
  auto prim = GetCNodePrimitive(cnode);
  if (prim != nullptr && prim->isa<mindspore::prim::DoSignaturePrimitive>()) {
    auto do_sig = prim->cast<mindspore::prim::DoSignaturePrimitivePtr>();
    auto prim_val = do_sig->function();
    if (prim_val != nullptr && prim_val->isa<Primitive>()) {
      return prim_val->cast<PrimitivePtr>();
    } else {
      return nullptr;
    }
  }
  return prim;
}

static bool GetPrimitiveFlag(const PrimitivePtr &prim, const std::string &attr) {
  if (prim != nullptr) {
    auto flag = prim->GetAttr(attr);
    if (flag && flag->isa<BoolImm>()) {
      return GetValue<bool>(flag);
    }
  }
  return false;
}

// Get EffectInfo for the given CNode.
EffectInfoPtr GetEffectInfo(const CNodePtr &cnode) {
  auto effect_info = cnode->user_data<EffectInfo>();
  if (effect_info != nullptr) {
    // Side effect info already determined, return it.
    return effect_info;
  }

  effect_info = std::make_shared<EffectInfo>();
  auto prim = GetPrimitive(cnode);
  if (prim) {
    // For primitive, get effect info from its attribute.
    effect_info->io = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_IO);
    effect_info->memory = GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_MEM);
  }

  // TODO: check inputs

  // Cache effect_info into cnode.
  cnode->set_user_data<EffectInfo>(effect_info);
  return effect_info;
}

class AutoMonadConverter {
 public:
  AutoMonadConverter(const FuncGraphPtr &func_graph) : func_graph_(func_graph) {}
  ~AutoMonadConverter() = default;
  void Run();

 private:
  const FuncGraphPtr &func_graph_;
};

bool AutoMonad(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);

  // Execute auto-monad convertion on all graphs.
  AutoMonadConverter converter(func_graph);
  converter.Run();
  for (auto fg : func_graph->func_graphs_used_total()) {
    AutoMonadConverter converter(fg);
    converter.Run();
  }

  // Clear isolate nodes after auto-monad finished.
  auto manager = func_graph->manager();
  if (manager) {
    for (auto &node : manager->isolate_nodes()) {
      std::cout << "isolated: " << node->DebugString() << std::endl;
    }
    manager->ClearIsolateNodes();
  }
  return true;
}

void AutoMonadConverter::Run() {
  for (auto &node : func_graph_->order_list()) {
    auto effect_info = GetEffectInfo(node);
    if (effect_info->io || effect_info->memory) {
      std::cout << "mem:" << effect_info->memory << " io:" << effect_info->io << " " << node->DebugString()
                << std::endl;
    }
  }
  // Clean up after conversion finished.
  func_graph_->ClearIsolateNodes();
  func_graph_->ClearOrderList();
}

}  // namespace mindspore::parse
