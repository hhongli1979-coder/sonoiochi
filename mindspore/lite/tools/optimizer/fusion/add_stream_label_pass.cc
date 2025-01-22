#include "tools/optimizer/fusion/add_stream_label_pass.h"
#include <memory>
#include <vector>
#include "infer/resize.h"
#include "ops_utils/op_utils.h"
#include "mindspore/lite/tools/common/tensor_util.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"

namespace mindspore {
namespace opt {

bool AddStreamLabelPass::AddStreamLabel(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  for (auto it:label_node_map_) {
    MS_LOG(ERROR) << "key:" << it.first << ", value:" << it.second;
  }
  MS_LOG(ERROR) << "cnode name:" << cnode->fullname_with_scope();
  auto it = label_node_map_.find(cnode->fullname_with_scope());
  if (it != label_node_map_.end()) {
    MS_LOG(ERROR) << "add attr name stream label";
    // auto prim = cnode->input(0)->cast<ValueNodePtr>()->value()->cast<PrimitivePtr>();
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    // auto prim_c = prim->GetPrim();
    prim->AddAttr("_stream_label", MakeValue<std::string>(it->second));
  }
  return true;
}

bool AddStreamLabelPass::Run(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  MS_LOG(INFO) << "AddStreamLabelPass start.";
  auto node_list = TopoSort(func_graph->get_return());
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "Manager is nullptr!";
    return false;
  }
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(cnode != nullptr, false);
    if (!AddStreamLabel(func_graph, cnode)) {
      MS_LOG(ERROR) << "This node run AddStreamLabelPass failed! Node_name is: " << cnode->fullname_with_scope();
      return false;
    }
    MS_LOG(INFO) << "This node run AddStreamLabelPass success : " << cnode->fullname_with_scope();
  }
  MS_LOG(INFO) << "AddStreamLabelPass end.";
  return true;
}
}  // namespace opt
}  // namespace mindspore