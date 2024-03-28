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

#include "backend/common/expander/fallback/fallback_irbuilder.h"
#include "include/common/utils/utils.h"
#include "utils/shape_utils.h"
#include "ops/op_utils.h"
#include "mindspore/core/utils/convert_utils_base.h"

namespace mindspore {
namespace expander {
namespace {
bool IsLastAxis(const ShapeVector &shape, int64_t axis) {
  if (axis == -1) {
    return true;
  }
  if (IsDynamicRank(shape)) {
    return false;
  }
  auto rank = SizeToLong(shape.size());
  if (axis < 0) {
    axis += rank;
  }
  return (axis == (rank - 1));
}

std::vector<int64_t> GetTransposeAxis(const std::vector<int64_t> &x_shape, int64_t axis) {
  std::vector<int64_t> reverse_axis;
  if (x_shape.empty()) {
    return reverse_axis;
  }
  auto rk = static_cast<int64_t>(x_shape.size());
  if (axis < 0) {
    axis += rk;
  }
  reverse_axis.reserve(x_shape.size());
  for (int64_t i = 0; i < rk; ++i) {
    (void)reverse_axis.emplace_back(i);
  }
  reverse_axis[LongToSize(axis)] = rk - 1;
  reverse_axis[LongToSize(rk - 1)] = axis;
  return reverse_axis;
}
}  // namespace
REG_FALLBACK_BUILDER("AddExt").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex0);
  auto y = ib->GetInput(kIndex1);
  auto alpha = ib->GetInput(kIndex2);
  auto alpha_tensor = ib->Cast(ib->ScalarToTensor(alpha), y->dtype());
  return {x + y * alpha_tensor};
});

REG_FALLBACK_BUILDER("SubExt").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex0);
  auto y = ib->GetInput(kIndex1);
  auto alpha = ib->GetInput(kIndex2);
  auto alpha_tensor = ib->Cast(ib->ScalarToTensor(alpha), y->dtype());
  return {x - y * alpha_tensor};
});

REG_FALLBACK_BUILDER("SiLU").SetBody(BODYFUNC(ib) {
  auto input_x = ib->GetInput(kIndex0);
  auto s = ib->Emit("Sigmoid", {ib->GetInput(kIndex0)});
  return {ib->Mul(input_x, s)};
});

REG_FALLBACK_BUILDER("SiLUGrad").SetBody(BODYFUNC(ib) {
  auto dout = ib->GetInput(kIndex0);
  auto x = ib->GetInput(kIndex1);
  auto sigmoid_input = ib->Emit("Sigmoid", {x});
  auto bc_dx = ib->Mul(x, dout);
  auto bc_dy = ib->Mul(sigmoid_input, dout);
  auto dx = ib->Emit("SigmoidGrad", {sigmoid_input, bc_dx});
  return {ib->Add(dx, bc_dy)};
});

REG_FALLBACK_BUILDER("Baddbmm").SetBody(BODYFUNC(ib) {
  // baddbmm equation: output = beta * input + alpha * matmul(batch1, batch2)
  auto input = ib->GetInput(kIndex0);
  auto batch1 = ib->GetInput(kIndex1);
  auto batch2 = ib->GetInput(kIndex2);
  auto beta = ib->GetInput(kIndex3);
  auto alpha = ib->GetInput(kIndex4);

  auto mm_output = ib->BatchMatMul(batch1, batch2);
  auto alpha_output = ib->Mul(mm_output, alpha);
  auto beta_output = ib->Mul(input, beta);
  return {ib->Add(beta_output, alpha_output)};
});

DEF_PURE_SHAPE_CALC(g_dense_shapecalc)
  .SetCalc([](const ShapeArray &inputs) -> ShapeArray {
    auto &x_shape = inputs.at(kIndex0);
    auto &w_shape = inputs.at(kIndex1);
    ShapeVector reshape_x_shape = {-1, x_shape.back()};
    ShapeVector reshape_w_shape = {-1, w_shape.back()};
    ShapeVector reshape_ret_shape;
    bool is_empty = std::any_of(x_shape.begin(), x_shape.end(), [](const int64_t shape) { return shape == 0; });
    if (is_empty) {
      reshape_x_shape[0] = 1;
      reshape_w_shape[0] = 1;
      return {reshape_x_shape, reshape_w_shape, reshape_ret_shape};
    }
    if (x_shape.size() != 1) {
      reshape_ret_shape = x_shape;
      reshape_ret_shape.back() = -1;
    }
    return {reshape_x_shape, reshape_w_shape, reshape_ret_shape};
  })
  .SetInfer([](const ShapeArray &inputs, const HashSet<size_t> &) -> std::vector<int64_t> {
    constexpr const int64_t kRank2 = 2;
    int64_t ret_size = -1LL;
    if (!IsDynamicRank(inputs[0])) {
      if (inputs[0].size() == 1) {
        ret_size = 0;
      } else {
        ret_size = inputs[0].size();
      }
    }
    return {kRank2, kRank2, ret_size};
  });

REG_FALLBACK_BUILDER("Dense").SetBody(BODYFUNC(ib) {
  constexpr const size_t kRank2 = 2;
  auto x = ib->GetInput(kIndex0);
  auto w = ib->GetInput(kIndex1);
  NodePtrList reshape_shapes;
  auto has_bias = ib->GetAttr<bool>("has_bias");
  auto x_shape = x->shape();
  auto w_shape = w->shape();
  bool is_empty_tensor = x_shape.size() == 1 && w_shape.size() == 1 && x_shape[0] == 0 && w_shape[0] == 0;
  if (is_empty_tensor) {
    if (has_bias) {
      return {ib->GetInput(kIndex2)};
    }
    return {ib->Tensor(0, x->dtype())};
  }
  bool is_dynamic_rank = IsDynamicRank(x_shape) || IsDynamicRank(w_shape);
  bool need_reshape = (is_dynamic_rank || x_shape.size() != kRank2 || w_shape.size() != kRank2);
  if (need_reshape) {
    reshape_shapes = ib->ShapeCalc(g_dense_shapecalc, {x, w});
    x = ib->Reshape(x, reshape_shapes[kIndex0]);
    w = ib->Reshape(w, reshape_shapes[kIndex1]);
  }
  auto ret = ib->MatMul(x, w, false, true);
  ret = ib->Cast(ret, x->dtype());
  if (has_bias) {
    auto b = ib->GetInput(kIndex2);
    ret = ib->Add(ret, b);
  }
  if (need_reshape) {
    ret = ib->Reshape(ret, reshape_shapes[kIndex2]);
  }
  return {ret};
});

class SoftmaxShapeCalc : public ShapeCalcFunctor {
 public:
  SoftmaxShapeCalc() : ShapeCalcFunctor("ShapeCalc_Softmax") {}
  ~SoftmaxShapeCalc() override = default;
  MS_DECLARE_PARENT(SoftmaxShapeCalc, ShapeCalcFunctor)

  ValuePtr ToValue() const override { return nullptr; }
  void FromValue(const ValuePtr &value) override {}
  ShapeArray Calc(const ShapeArray &inputs) const override {
    // inputs: {dout_shape, dim}
    auto dim = inputs.at(1)[0];
    return {GetTransposeAxis(inputs.at(0), dim)};
  }
  std::vector<int64_t> Infer(const ShapeArray &inputs, const HashSet<size_t> &) const override {
    int64_t dout_rank = IsDynamicRank(inputs.at(0)) ? -1 : SizeToLong(inputs.at(0).size());
    return {dout_rank};
  }
};
REG_FUNCTOR("ShapeCalc_Softmax", SoftmaxShapeCalc);

REG_FALLBACK_BUILDER("SoftmaxBackward").SetBody(BODYFUNC(ib) {
  auto dout = ib->GetInput(kIndex0);
  auto out = ib->GetInput(kIndex1);
  auto dim = ib->GetInput(kIndex2);

  auto shp = out->shape();
  auto dim_value_ptr = dim->BuildValue();
  int64_t dim_value{0};
  bool success = false;
  if (!(dim_value_ptr->isa<ValueAny>() || dim_value_ptr->isa<None>())) {
    dim_value = GetValue<int64_t>(dim_value_ptr);
    success = true;
  }
  if (success && IsLastAxis(shp, dim_value)) {
    auto dx = ib->Mul(out, ib->Sub(dout, ib->ReduceSum(ib->Mul(out, dout), ShapeVector{-1}, true)));
    return {dx};
  }
  auto reverse_axis = (IsDynamicRank(shp) || !success)
                        ? ib->ShapeCalc(std::make_shared<SoftmaxShapeCalc>(), {dout, dim}, {1})[0]
                        : ib->Value(GetTransposeAxis(shp, dim_value));
  out = ib->Transpose(out, reverse_axis);
  dout = ib->Transpose(dout, reverse_axis);
  auto dx = ib->Mul(out, ib->Sub(dout, ib->ReduceSum(ib->Mul(out, dout), ShapeVector{-1}, true)));
  dx = ib->Transpose(dx, reverse_axis);
  return {dx};
});

// It is just a temporary modification. If the attributes of the `TensorScatterElements`
// operator are changed to input, the `Scatter` operator can be directly replaced with `TensorScatterElements`.
REG_FALLBACK_BUILDER("Scatter").SetBody(BODYFUNC(ib) {
  auto input = ib->GetInput(kIndex0);
  auto dim = ib->GetInput(kIndex1);
  auto index = ib->GetInput(kIndex2);
  auto src = ib->GetInput(kIndex3);
  auto reduce = ib->GetInput(kIndex4);
  auto dim_val = dim->BuildValue();
  auto reduce_val = reduce->BuildValue();
  if (!ops::IsValueKnown(dim_val) || !ops::IsValueKnown(reduce_val)) {
    MS_EXCEPTION(ValueError) << "For `TensorScatterElements` op, the `dim` and `reduce` must currently be a constant!";
  }
  std::unordered_map<int64_t, std::string> reduce_val_string{{0, "none"}, {1, "add"}};
  auto reduce_val_int = GetValue<int64_t>(reduce_val);
  const auto iter = reduce_val_string.find(reduce_val_int);
  if (iter == reduce_val_string.end()) {
    MS_EXCEPTION(ValueError) << "For `Scatter` op, fail to convert `reduce` val `" << reduce_val_int << "` to string!";
  }
  auto reduce_string = iter->second;
  auto out = ib->Emit("TensorScatterElements", {input, index, src},
                      {{"reduction", MakeValue<string>(reduce_string)}, {"axis", dim_val}});
  return {out};
});

REG_FALLBACK_BUILDER("SplitTensor").SetBody(BODYFUNC(ib) {
  constexpr int64_t SPLIT_LOOP_SIZE = 32;
  auto input = ib->GetInput(kIndex0);
  auto split_int = ib->GetInput(kIndex1);
  auto axis = ib->GetInput(kIndex2);
  auto split_int_val = GetValue<int64_t>(split_int->BuildValue());
  auto axis_val = GetValue<int64_t>(axis->BuildValue());
  auto dimSize = input->shape()[axis_val];
  if (!ops::IsValueKnown(axis->BuildValue()) || !ops::IsValueKnown(split_int->BuildValue())) {
    MS_EXCEPTION(ValueError) << "For `SplitTensor` , the `split_int` and `axis` must currently be a constant!";
  }
  if (static_cast<int64_t>(split_int_val) == dimSize) {
    MS_LOG(WARNING) << "split_int_val == dimSize ";
    return {input};
  } else {
    int64_t numSplit = (split_int_val + dimSize - 1) / split_int_val;
    int64_t lastSplitSize = split_int_val - (static_cast<int64_t>(split_int_val) * numSplit - dimSize);
    std::vector<int64_t> splitVector(numSplit, static_cast<int64_t>(split_int_val));
    splitVector[numSplit - 1] = lastSplitSize;
    // 在SplitV算子的AiCore场景或者输出个数超过32个时,使用循环切分
    if (splitVector.size() > SPLIT_LOOP_SIZE) {
      MS_LOG(WARNING) << "splitVector: >32 ";
      std::vector<mindspore::expander::NodePtr> subTensors;
      const int64_t loopSize = (splitVector.size() + SPLIT_LOOP_SIZE - 1) / SPLIT_LOOP_SIZE;
      const int64_t lastSize = splitVector.size() % SPLIT_LOOP_SIZE;
      const size_t dim = input->shape().size();
      // 根据loopSize和lastSize, 将splitSize构造为新的SplitSize
      std::vector<int64_t> newSplitSize;
      std::vector<int64_t> splitTmp;
      std::vector<std::vector<int64_t>> splitList;
      for (int64_t loopIndex = 0; loopIndex < loopSize; loopIndex++) {
        int64_t newSplit = 0;
        int64_t currentSplitVal = 0;
        if (loopIndex != loopSize - 1) {
          for (int64_t noLastIndex = 0; noLastIndex < SPLIT_LOOP_SIZE; noLastIndex++) {
            currentSplitVal = *(splitVector.data() + loopIndex * SPLIT_LOOP_SIZE + noLastIndex);
            splitTmp.emplace_back(currentSplitVal);
            newSplit += currentSplitVal;
          }
        } else {
          for (int64_t lastIndex = 0; lastIndex < lastSize; lastIndex++) {
            currentSplitVal = *(splitVector.data() + loopIndex * SPLIT_LOOP_SIZE + lastIndex);
            splitTmp.emplace_back(currentSplitVal);
            newSplit += currentSplitVal;
          }
        }
        splitList.emplace_back(splitTmp);
        newSplitSize.emplace_back(newSplit);
        splitTmp.clear();
      }
      // 循环调用Slice将self切成N个大块, 并对每个大块使用SplitV再次切分
      int64_t offsetVal = 0;
      for (size_t sliceIndex = 0; sliceIndex < newSplitSize.size(); sliceIndex++) {
        // 计算offset, offset逐块递增
        std::vector<int64_t> offsetVector(dim, 0);
        offsetVal += sliceIndex == 0 ? 0 : newSplitSize[sliceIndex - 1];
        offsetVector[static_cast<size_t>(axis_val)] = offsetVal;
        // 计算size, size与输出块大小保持一致
        std::vector<int64_t> sizeVector;
        for (size_t selfIndex = 0; selfIndex < dim; selfIndex++) {
          int64_t sizeValue = selfIndex == static_cast<size_t>(axis_val) ? newSplitSize[sliceIndex] : input->shape()[selfIndex];
          sizeVector.emplace_back(sizeValue);
        }
        // 调用Slice对每一块进行处理
        auto slice = ib->Emit("Slice", {input, ib->Value(offsetVector), ib->Value(sizeVector)});

        // 调用SPlitV将slice进行切分
        auto out = ib->Emit("SplitV", {slice}, {{"size_splits", MakeValue(splitList[sliceIndex])},
                                                {"split_dim", axis->BuildValue()}, {"num_split", MakeValue<int64_t>(splitList[sliceIndex].size())}});
        for (size_t i = 0; i < splitList[sliceIndex].size(); i++) {
          subTensors.emplace_back(ib->TupleGetItem(out, i));
        }
      }
      return {ib->MakeTuple(subTensors)};
    } else {
      MS_LOG(WARNING) << "splitVector: <32 ";
      auto out = ib->Emit("SplitV", {input}, {{"size_splits", MakeValue(splitVector)},
                                              {"split_dim", axis->BuildValue()}, {"num_split", MakeValue<int64_t>(splitVector.size())}});
      return {out};
    }
  }
});

REG_FALLBACK_BUILDER("SplitWithSize").SetBody(BODYFUNC(ib) {
  constexpr int64_t SPLIT_LOOP_SIZE = 32;
  auto input = ib->GetInput(kIndex0);
  auto split_size = ib->GetInput(kIndex1);
  auto axis = ib->GetInput(kIndex2);
  auto split_size_shape = GetValue<std::vector<int64_t>>(split_size->BuildValue());
  auto axis_val = GetValue<int64_t>(axis->BuildValue());
  if (!ops::IsValueKnown(axis->BuildValue())) {
    MS_EXCEPTION(ValueError) << "For `SplitTensor` , the `split_int` and `axis` must currently be a constant!";
  }
  if (split_size_shape.size() == 1) {
    MS_LOG(WARNING) << "split_size_shape.size == 1 ";
    return {input};
  } else if (split_size_shape.size() > SPLIT_LOOP_SIZE) {
    MS_LOG(WARNING) << "split_size_shape.size > 32 ";
    std::vector<mindspore::expander::NodePtr> subTensors;
    const int64_t loopSize = (split_size_shape.size() + SPLIT_LOOP_SIZE - 1) / SPLIT_LOOP_SIZE;
    const int64_t lastSize = split_size_shape.size() % SPLIT_LOOP_SIZE;
    const size_t dim = input->shape().size();
    // 1. 根据loopSize和lastSize, 将splitSize构造为新的SplitSize
    std::vector<int64_t> newSplitSize;
    std::vector<int64_t> splitTmp;
    std::vector<std::vector<int64_t>> splitList;
    for (int64_t loopIndex = 0; loopIndex < loopSize; loopIndex++) {
      int64_t newSplit = 0;
      int64_t currentSplitVal = 0;
      if (loopIndex != loopSize - 1) {
        for (int64_t noLastIndex = 0; noLastIndex < SPLIT_LOOP_SIZE; noLastIndex++) {
          currentSplitVal = *(split_size_shape.data() + loopIndex * SPLIT_LOOP_SIZE + noLastIndex);
          splitTmp.emplace_back(currentSplitVal);
          newSplit += currentSplitVal;
        }
      } else {
        for (int64_t lastIndex = 0; lastIndex < lastSize; lastIndex++) {
          currentSplitVal = *(split_size_shape.data() + loopIndex * SPLIT_LOOP_SIZE + lastIndex);
          splitTmp.emplace_back(currentSplitVal);
          newSplit += currentSplitVal;
        }
      }
      splitList.emplace_back(splitTmp);
      newSplitSize.emplace_back(newSplit);
      splitTmp.clear();
    }
    // 2. 循环调用Slice将self切成N个大块, 并对每个大块使用SplitV再次切分
    int64_t offsetVal = 0;
    for (size_t sliceIndex = 0; sliceIndex < newSplitSize.size(); sliceIndex++) {
      // 计算offset, offset逐块递增
      std::vector<int64_t> offsetVector(dim, 0);
      offsetVal += sliceIndex == 0 ? 0 : newSplitSize[sliceIndex - 1];
      offsetVector[static_cast<size_t>(axis_val)] = offsetVal;
      MS_LOG(WARNING) << "offsetVector: " << offsetVector;
      // 计算size, size与输出块大小保持一致
      std::vector<int64_t> sizeVector;
      for (size_t selfIndex = 0; selfIndex < dim; selfIndex++) {
        int64_t sizeValue = selfIndex == static_cast<size_t>(axis_val) ? newSplitSize[sliceIndex] : input->shape()[selfIndex];
        sizeVector.emplace_back(sizeValue);
      }
      MS_LOG(WARNING) << "sizeVector: " << sizeVector;
      // 调用Slice对每一块进行处理
      auto slice = ib->Emit("Slice", {input, ib->Value(offsetVector), ib->Value(sizeVector)});
      MS_LOG(WARNING) << "size_splits: " << splitList[sliceIndex];
      // 调用SPlitV将slice进行切分
      auto out = ib->Emit("SplitV", {slice}, {{"size_splits", MakeValue(splitList[sliceIndex])},
                                              {"split_dim", axis->BuildValue()}, {"num_split", MakeValue<int64_t>(splitList[sliceIndex].size())}});
      MS_LOG(WARNING) << "finish to SplitV ";
      for (size_t i = 0; i < splitList[sliceIndex].size(); i++) {
        subTensors.emplace_back(ib->TupleGetItem(out, i));
      }
    }
    return {ib->MakeTuple(subTensors)};
  } else {
    MS_LOG(WARNING) << "split_size_shape.size < 32 ";
    auto out = ib->Emit("SplitV", {input}, {{"size_splits", MakeValue(split_size->BuildValue())},
                                            {"split_dim", axis->BuildValue()}, {"num_split", MakeValue<int64_t>(split_size_shape.size())}});
    return {out};
  }
});

}  // namespace expander
}  // namespace mindspore