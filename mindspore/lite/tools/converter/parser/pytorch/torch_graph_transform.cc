/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/csrc/jit/passes/inliner.h>
#include <torch/csrc/jit/passes/peephole.h>
#include <torch/csrc/jit/passes/dead_code_elimination.h>
#include <torch/csrc/jit/passes/constant_pooling.h>
#include <torch/csrc/jit/passes/constant_propagation.h>
#include <torch/csrc/jit/passes/fold_conv_bn.h>
#include <torch/csrc/jit/passes/remove_dropout.h>
#include <torch/csrc/jit/passes/remove_inplace_ops.h>
#include <torch/csrc/jit/passes/remove_mutation.h>
#include <torch/csrc/jit/passes/normalize_ops.h>
#include <torch/csrc/jit/passes/graph_fuser.h>
#include <torch/csrc/jit/passes/erase_number_types.h>
#include "torch/script.h"

#include <memory>
#include <string>
#include <vector>
#include <map>

namespace torch {
namespace jit {

void OutputsUnpack(Graph *graph) {
  std::function<void(Node * tuple, std::vector<Node *> &, std::vector<Value *> &)> flattenTuple =
    [&flattenTuple](Node *tuple, std::vector<Node *> &tuples, std::vector<Value *> &values) -> void {
    tuples.push_back(tuple);
    for (auto input : tuple->inputs()) {
      auto node = input->node();
      if (node->kind() == prim::TupleConstruct) {
        flattenTuple(node, tuples, values);
      } else {
        values.push_back(input);
      }
    }
  };
  for (size_t i = 0; i < graph->outputs().size(); i++) {
    auto node = graph->outputs()[i]->node();
    // unpack output
    switch (node->kind()) {
      case prim::TupleConstruct: {
        std::vector<Node *> tuples;
        std::vector<Value *> values;
        flattenTuple(node, tuples, values);
        for (auto realOutput : values) {
          graph->registerOutput(realOutput);
        }
        graph->eraseOutput(i);
        for (auto tuple : tuples) {
          if (!tuple->hasUses()) {
            tuple->destroy();
          }
        }
        break;
      }
      case prim::DictConstruct: {
        graph->registerOutput(node->input(1));
        graph->eraseOutput(i);
        node->destroy();
        break;
      }
      case prim::ListConstruct: {
        for (size_t i = 0; i < node->inputs().size(); i++) {
          graph->registerOutput(node->input(i));
        }
        graph->eraseOutput(i);
        node->destroy();
        break;
      }
    }
  }
}

void FuseListUnpack(Block *block) {
  for (auto it = block->nodes().begin(); it != block->nodes().end();) {
    auto *node = *it;
    it++;

    for (Block *sub_block : node->blocks()) {
      FuseListUnpack(sub_block);
    }
    std::set<NodeKind> fusekind = {
      aten::split,
      aten::split_with_sizes,
      aten::split_with_sizes,
      aten::unsafe_split_with_sizes,
      aten::unbind,
      aten::chunk,
      aten::unsafe_chunk,
      aten::where,
    };
    if (fusekind.count(it->kind()) && it->outputs().size() == 1 && it->output()->uses().size() == 1) {
      const auto listunpack = it->output()->uses()[0].user;
      if (listunpack->kind() == prim::ListUnpack) {
        // it->i_(Symbol::fromQualString("attr::_outputs"),
        //         static_cast<int64_t>(listunpack->outputs().size()));
        for (size_t i = 0; i < listunpack->outputs().size(); ++i) {
          auto new_output = it->addOutput();
          new_output->copyMetadata(listunpack->output(i));
        }
        listunpack->removeAllInputs();
        it->eraseOutput(0);
        listunpack->replaceAllUsesWith(*it);
        listunpack->destroy();
      }
    }
  }
}

/*
   We remove all ListConstruct op with only one input and not used by aten::cat, like below:
        %116 : Tensor?[] = prim::ListConstruct(%115)
        %alpha0.1 : Tensor = aten::index_put_(%alpha.1, %116, %x.1, %16)
   ListConstruct used by aten::cat will be reserved like below:
        %features.2 : Tensor[] = prim::ListConstruct(%input3.4)
        %concated_features.380 : Tensor = aten::cat(%features.2, %5)
   Attention: Runing this pass after removeListAppend
 */
void removeListConstructOps(Block *block) {
  for (auto it = block->nodes().begin(), end = block->nodes().end(); it != end; ++it) {
    //    for (auto b : it->blocks()) {
    //      removeUselessOps(b);
    //    }
    if (it->kind() == prim::ListConstruct && it->inputs().size() == 1) {
      bool remove = true;
      for (auto use : it->output()->uses()) {
        if (use.user->kind() == aten::cat) {
          remove = false;
          break;
        }
      }
      if (remove) {
        it->output()->replaceAllUsesWith(it->input(0));
        it->removeInput(0);
        it.destroyCurrent();
      }
    }
  }
}

// void FlattenInputsTuple(const std::shared_ptr<Graph> &graph) {
//   for (size_t i = 0; i < graph->inputs().size(); i++) {
//     auto node = graph->inputs()[i]->node();
//     // unpack input tuple
//     // process tuple unpack input substute
//     switch (node->kind()) {
//       case prim::TupleUnpack: {
//         auto input_value = graph->inputs()[i];
//         auto input_tuple = toIValue(input_value).value().toTuple();
//         auto elements = input_tuple->elements().asArrayRef();
//         int idx = 0;
//         for (auto &&element : elements) {
//           auto new_input = graph->addInput(input_value->debugName() + "_" + std::to_string(idx));
//         }
//         break;
//       }
//     }
//   }
// }

std::shared_ptr<Graph> TorchGraphTransform(Module &module) {
  module.eval();                               // eval to expand function call
  module = torch::jit::freeze_module(module);  // freeze module
  auto torch_graph = module.get_method("forward").graph();
  // TODO: fix CHECK_NULL_RETURN(torch_graph);
  // TODO: process ListConstruct python prim
  // parse submodules in graph
  torch::jit::Inline(*torch_graph);
  torch::jit::NormalizeOps(torch_graph);

  removeListConstructOps(torch_graph->block());
  //  FlattenInputsTuple(torch_graph);
  FuseListUnpack(torch_graph->block());

  OutputsUnpack(torch_graph.get());
//  torch_graph->dump();
  return torch_graph;
}

}  // namespace jit
}  // namespace torch
