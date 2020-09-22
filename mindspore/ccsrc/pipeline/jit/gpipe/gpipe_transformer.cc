#include "pipeline/jit/gpipe/gpipe_transformer.h"

namespace mindspore {
namespace pipeline {
void GpipeTransformer::Coloring() {
    for (auto &fg : manager_->func_graphs()) {
        auto value_nodes = fg->value_nodes();
        for (const auto &value_pair : value_nodes) {
            auto node = value_pair.first;
            if (!IsValueNode<FuncGraph>(node)) {
                continue;
            }
            const auto graph = GetValueNode(node)->cast<FuncGraphPtr>();
            auto &users = manager_->node_users()[node];
            for (auto &kv : users) {
                auto &user = kv.first;
                user->set_rank(graph->stage());
            }
        }
    }
    return;
}

void GpipeTransformer::BroadCastColoring() {
    for (auto &fg : manager_->func_graphs()) {
        DoBroadCast(fg);
    }
}

void GpipeTransformer::DoBroadCast(const FuncGraphPtr & func) {
    auto need_coloring = true;
    while (need_coloring) {
        need_coloring = false;
        for (auto &node : func->nodes()) {
            if (node->isa<CNode>()) {
                auto cnode = node->cast<CNodePtr>();
                // Should not broadcast across borders
                if (cnode->rank() == -1) {
                    // Broadcast from inputs to outputs
                    for (auto &input : cnode->inputs()) {
                        if (input->rank() == stage_ && !IsStageBorder(cnode)) {
                            cnode->set_rank(input->rank());
                            need_coloring = true;
                        }
                    }
                } else if (cnode->rank() == stage_) {
                    // Broadcast from outputs to inputs
                    for (auto &input : cnode->inputs()) {
                        // Should not broadcast across borders
                        if (input->rank() == -1 && !IsStageBorder(input)) {
                            input->set_rank(cnode->rank());
                            need_coloring = true;
                        }
                    }
                }
            }
        }
    }
}

bool GpipeTransformer::IsStageBorder(const AnfNodePtr &node) {
    if (node->rank() == stage_) {
        return false;
    }
    if (node->isa<CNode>()) {
        auto cnode = node->cast<CNodePtr>();
        for (auto &input : cnode->inputs()) {
            if (input->rank() != -1 && input->rank() != stage_) {
                borders_.push_back(cnode);
                return true;
            }
        }
    }
    return false;
}

void GpipeTransformer::CutBorders() {
    for (auto &node : borders_) {
        manager_->Replace(node, NewValueNode(1));
    }
}
}  // namespace pipeline
}  // namespace mindspore