#pragma once
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_PRELU_FUSION_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_PRELU_FUSION_H_

#include <vector>
#include <memory>
#include "backend/optimizer/common/optimizer.h"

namespace mindspore {
namespace opt {
constexpr auto kXVarName = "x";	
constexpr auto kWeightVarName = "weight";
       
class PReluFusion : public PatternProcessPass {
        public:
            explicit PReluFusion(bool multigraph = true)
                : PatternProcessPass("prelu_fusion", multigraph) {
                x_ = std::make_shared<Var>(kXVarName);
                weight_ = std::make_shared<Var>(kWeightVarName);
        
            }
            ~PReluFusion() override = default;
            const BaseRef DefinePattern() const override;
            const AnfNodePtr Process(const FuncGraphPtr&, const AnfNodePtr&, const EquivPtr&) const override;

        private:
            VarPtr x_;
            VarPtr weight_;
        };
    }  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_IR_FUSION_CLIP_BY_NORM_NO_DIV_SQUARE_SUM_H_