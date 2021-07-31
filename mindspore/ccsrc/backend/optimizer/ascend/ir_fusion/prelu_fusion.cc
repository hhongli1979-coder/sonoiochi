#include "backend/optimizer/ascend/ir_fusion/prelu_fusion.h"

#include <memory>
#include <vector>

#include "backend/session/anf_runtime_algorithm.h"
#include "ir/primitive.h"
#include "utils/utils.h"
//#include "runtime/device/ascend/lic_manager.h"
#include "backend/optimizer/common/helper.h"

namespace mindspore {
    namespace opt {
        const BaseRef PReluFusion::DefinePattern() const {
            auto mul = std::make_shared<Primitive>(kMulOpName);
            MS_EXCEPTION_IF_NULL(mul);
            //auto add = std::make_shared<Primitive>(kAddNOpName);
            //MS_EXCEPTION_IF_NULL(add);

            VectorRef pattern(
                { prim::kPrimAdd,
                 VectorRef({prim::kPrimRelu, x_}),
                            VectorRef({mul, VectorRef({prim::kPrimNeg,weight_}), VectorRef({prim::kPrimRelu, VectorRef({prim::kPrimNeg,x_})}) })
                });
            return pattern;
        }

        const AnfNodePtr PReluFusion::Process(const FuncGraphPtr& graph, const AnfNodePtr& node,
            const EquivPtr& equiv) const {
            MS_EXCEPTION_IF_NULL(graph);
            MS_EXCEPTION_IF_NULL(node);
            MS_EXCEPTION_IF_NULL(equiv);

          //  if (!LicManager::GetInstance().GetPassSwitch(OptPassEnum::PreluFusion)) {
          //      return node;
          //  }

            BaseRef& x_gnode = (*equiv)[x_];
            BaseRef& weight_gnode = (*equiv)[weight_];
          
            auto x = utils::cast<AnfNodePtr>(x_gnode);
            auto weight = utils::cast<AnfNodePtr>(weight_gnode);
            
            MS_EXCEPTION_IF_NULL(x);
            MS_EXCEPTION_IF_NULL(weight);
           

            auto prim = std::make_shared<Primitive>(kPReluOpName);
            MS_EXCEPTION_IF_NULL(prim);
            std::vector<AnfNodePtr> inputs = { NewValueNode(prim), x,weight};
            auto fusion_node = graph->NewCNode(inputs);
            MS_EXCEPTION_IF_NULL(fusion_node);
            auto types = { AnfAlgo::GetOutputInferDataType(node, 0) };
            auto shapes = { AnfAlgo::GetOutputInferShape(node, 0) };
            AnfAlgo::SetOutputInferTypeAndShape(types, shapes, fusion_node.get());
            fusion_node->set_scope(node->scope());
            return fusion_node;
        }
    }  // namespace opt
}  // namespace mindspore
