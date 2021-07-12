/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "parser/caffe_innerproduct_parser.h"
#include <memory>
#include "ops/fusion/full_connection.h"

namespace mindspore {
namespace lite {
namespace {
int GetNext(int idx, int row, int col) {  // compute after transpose the position that current element will move to
  return (idx % col) * row +
         idx / col;  // (idx / col, idx % col) -> (idx % col, idx / col) -> (idx % col) * row + idx / col
}
int GetPre(int idx, int row, int col) {  // computer before transpose the position that current element was
  return (idx % row) * col + idx / row;
}
void MoveData(float *matrix, int idx, int row, int col) {  // idx is from the new matrix
  float tmp = matrix[idx];
  int cur = idx;
  int pre = GetPre(idx, row, col);
  while (pre != idx) {
    matrix[cur] = matrix[pre];
    cur = pre;
    pre = GetPre(cur, row, col);
  }
  matrix[cur] = tmp;
}
void TransformBlob(float *matrix, int row, int col) {
  for (int i = 0; i < row * col; i++) {
    int next = GetNext(i, row, col);
    while (next > i) {
      next = GetNext(next, row, col);
    }
    if (next == i) {  // otherwise, current element has been moved.
      MoveData(matrix, i, row, col);
    }
  }
}
void TransformShape(caffe::BlobShape *shape) {
  auto origin_row = shape->dim(0);
  auto origin_col = shape->dim(1);
  shape->clear_dim();
  shape->add_dim(origin_col);
  shape->add_dim(origin_row);
}
}  // namespace
ops::PrimitiveC *CaffeInnerProductParser::Parse(const caffe::LayerParameter &proto,
                                                const caffe::LayerParameter &weight) {
  auto prim = std::make_unique<ops::FullConnection>();
  prim->set_activation_type(mindspore::ActivationType::NO_ACTIVATION);
  const caffe::InnerProductParameter &innerProductParam = proto.inner_product_param();

  if (innerProductParam.has_transpose() && innerProductParam.transpose()) {
    auto *mutable_weight = const_cast<caffe::LayerParameter *>(&weight);
    auto blob = mutable_weight->mutable_blobs(0);
    auto shape = blob->mutable_shape();
    (void)TransformBlob(blob->mutable_data()->mutable_data(), shape->dim(0), shape->dim(1));
    (void)TransformShape(shape);
  }

  if (!innerProductParam.has_num_output()) {
    MS_LOG(ERROR) << "InnerProduct Parse num_output for " << proto.name().c_str() << " failed.";
    return nullptr;
  } else {
    prim->AddAttr("num_output", MakeValue(static_cast<uint32_t>(innerProductParam.num_output())));
  }

  if (innerProductParam.axis() == 1 || innerProductParam.axis() == 2) {
    prim->set_axis(innerProductParam.axis());
    prim->set_use_axis(true);
  } else {
    MS_LOG(ERROR) << "InnerProduct Parse axis only support default 1 OR 2, but actually " << innerProductParam.axis();
    return nullptr;
  }
  if (innerProductParam.bias_term()) {
    prim->set_has_bias(true);
  }

  return prim.release();
}

CaffeNodeRegistrar g_caffeInnerProductParser("InnerProduct", new CaffeInnerProductParser());
}  // namespace lite
}  // namespace mindspore
