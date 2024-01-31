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

constexpr double m_sqrt2 = 1.41421356237309504880; /* sqrt(2) */

REG_FALLBACK_BUILDER("GeLU").SetBody(BODYFUNC(ib) {
  auto input_x = ib->GetInput(kIndex0);
  auto approximate = ib->GetInput(kIndex1)->get<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(approximate);
  auto approximate_imm = GetValue<string>(approximate->value());
  const auto dtype = input_x->dtype();

  if (approximate_imm == "tanh") {
    auto ret = ib->Emit("GeLU", {input_x});
    return {ret};
  } else {
    auto sqrt2_tensor = ib->Tensor(m_sqrt2, dtype);
    auto one_tensor = ib->Tensor(1, dtype);
    auto half_tensor = ib->Tensor(0.5, dtype);
    auto div_result = ib->Div(input_x, sqrt2_tensor);
    auto erf_result = ib->Emit("Erf", {div_result});
    auto add_result = ib->Add(erf_result, one_tensor);
    auto mul_a_result = ib->Mul(input_x, add_result);
    auto result = ib->Mul(mul_a_result, half_tensor);
    return {result};
  }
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

DEF_PURE_SHAPE_CALC(g_matmulext_shapecalc)
  .SetCalc([](const ShapeArray &inputs) -> ShapeArray {
    auto &x_shape = inputs.at(kIndex0);
    auto &target_shape = inputs.at(kIndex1);
    ShapeVector reshape_x_shape(x_shape);
    for(size_t i = 0; i < target_shape.size() - x_shape.size(); ++i) {
      reshape_x_shape.insert(reshape_x_shape.begin(), 1);
    }
    return {reshape_x_shape};
  })
  .SetInfer([](const ShapeArray &inputs, const HashSet<size_t> &) -> std::vector<int64_t> {
    auto &target_shape = inputs.at(kIndex1);
    if (IsDynamicRank(inputs[0])) {
      return {-1};
    }
    return {(long)target_shape.size()};
  });

REG_FALLBACK_BUILDER("Linear").SetBody(BODYFUNC(ib) {
  constexpr const size_t kRank2 = 2;
  auto x = ib->GetInput(kIndex0);
  auto w = ib->GetInput(kIndex1);
  NodePtrList reshape_shapes;
  auto x_shape = x->shape();
  auto w_shape = w->shape();
  bool is_empty_tensor = x_shape.size() == 1 && w_shape.size() == 1 && x_shape[0] == 0 && w_shape[0] == 0;
  if (is_empty_tensor) {
    return {ib->GetInput(kIndex2)};
  }
  bool is_dynamic_rank = IsDynamicRank(x_shape) || IsDynamicRank(w_shape);
  bool need_reshape = (is_dynamic_rank || x_shape.size() != kRank2 || w_shape.size() != kRank2);
  if (need_reshape) {
    reshape_shapes = ib->ShapeCalc(g_dense_shapecalc, {x, w});
    x = ib->Reshape(x, reshape_shapes[kIndex0]);
    w = ib->Reshape(w, reshape_shapes[kIndex1]);
  }
  auto ret = ib->MatMul(x, w, false, true);
  auto b = ib->GetInput(kIndex2);
  ret = ib->Add(ret, b);
  if (need_reshape) {
    ret = ib->Reshape(ret, reshape_shapes[kIndex2]);
  }
  return {ret};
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
  if (has_bias) {
    auto b = ib->GetInput(kIndex2);
    ret = ib->Add(ret, b);
  }
  if (need_reshape) {
    ret = ib->Reshape(ret, reshape_shapes[kIndex2]);
  }
  return {ret};
});

namespace {
size_t Rank(NodePtr &x) { return x->shape().size(); }

ShapeVector CheckMatMulShapes(const ShapeVector &shape1, const ShapeVector &shape2) {
  ShapeVector shape_out;

  int max_len = (int)std::max(shape1.size() - 2, shape2.size() - 2);

  for (int i = 0; i < max_len; ++i) {
    int dim1 = i < (int)shape1.size() - 2 ? (int)shape1[i] : 1;
    int dim2 = i < (int)shape2.size() - 2 ? (int)shape2[i] : 1;
    if (dim1 != 1 && dim2 != 1 && dim1 != dim2) {
      throw std::runtime_error("Shape mismatch for broadcasting.");
    }
    shape_out.push_back(std::max(dim1, dim2));
  }

  return shape_out;
}

ShapeVector InferShapeRem(const ShapeVector &shape_backbone, const ShapeVector &shape1, const ShapeVector &shape2,
                          int ndim1, int ndim2, bool transpose_b) {
  ShapeVector shape_rem;
  for (long idx : shape_backbone) {
    shape_rem.push_back(idx);
  }
  if (ndim1 >= 2) {
    shape_rem.push_back(shape1[ndim1 - 2]);
  }
  if (transpose_b) {
    if (ndim2 >= 2) {
      shape_rem.push_back(shape2[ndim2 - 2]);
    }
  } else {
    if (ndim2 >= 1) {
      shape_rem.push_back(shape2.back());
    }
  }
  return shape_rem;
}

NodePtr Expand(FallbackIRBuilder *ib, NodePtr &tensor, size_t ndim) {
  while (Rank(tensor) < ndim) {
    tensor = ib->ExpandDims(tensor, 0);
  }
  return tensor;
}

ShapeVector TileSize(ShapeVector shape, ShapeVector out_shape, int ndim) {
  ShapeVector size(ndim, 1);
  for (size_t idx = 0; idx < std::min(shape.size(), out_shape.size()); ++idx) {
    if (shape[idx] != out_shape[idx]) {
      size[idx] = out_shape[idx];
    }
  }
  return size;
}
}  // namespace

REG_FALLBACK_BUILDER("MatMulExt").SetBody(BODYFUNC(ib) {
  auto input = ib->GetInput(kIndex0);
  auto other = ib->GetInput(kIndex1);

  auto input_rank = input->shape().size();
  auto other_rank = other->shape().size();

  if (input_rank == 2 && other_rank == 2) {
    auto ret = ib->MatMul(input, other);

    return {ret};
  }

  ShapeVector shape1_orig = input->shape();
  ShapeVector shape2_orig = other->shape();
  bool transpose_b = other_rank == 1;

  ShapeVector shape_backbone = CheckMatMulShapes(shape1_orig, shape2_orig);
  ShapeVector shape_out = InferShapeRem(shape_backbone, shape1_orig, shape2_orig, input_rank, other_rank, transpose_b);

  input = Expand(ib, input, 2);
  other = Expand(ib, other, 2);

  NodePtr ret;
  if (Rank(other) == 2) {
    if (Rank(input) > 2) {
      int64_t new_shape_dim0 = 1;
      for (size_t i = 0; i < shape1_orig.size() - 1; ++i) {
        new_shape_dim0 *= shape1_orig[i];
      }
      std::vector<int64_t> new_shape_vector = {new_shape_dim0, shape1_orig.back()};
      input = ib->Reshape(input, ib->Value(new_shape_vector));
    }
    ret = ib->MatMul(input, other, false, transpose_b);
  } else {
    int ndim_aligned = std::max(input_rank, other_rank);
    input = Expand(ib, input, ndim_aligned);
    other = Expand(ib, other, ndim_aligned);

    ShapeVector shape1_aligned = input->shape();
    ShapeVector shape2_aligned = other->shape();

    ShapeVector shape_cur1(shape1_aligned.begin(), shape1_aligned.end() - 2);
    ShapeVector shape_cur2(shape2_aligned.begin(), shape2_aligned.end() - 2);

    input = ib->Tile(input, ib->Value(TileSize(shape_cur1, shape_backbone, ndim_aligned)));
    other = ib->Tile(other, ib->Value(TileSize(shape_cur2, shape_backbone, ndim_aligned)));

    ret = ib->BatchMatMul(input, other, false, transpose_b);
  }
  ret = ib->Reshape(ret, ib->Value(shape_out));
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
}  // namespace expander
}  // namespace mindspore
