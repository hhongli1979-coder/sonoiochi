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

#include "dataset/kernels/image/resize_with_bbox_op.h"
#include "dataset/kernels/image/resize_op.h"
#include "dataset/kernels/image/image_utils.h"
#include "dataset/util/status.h"
#include "dataset/core/cv_tensor.h"
#include "dataset/core/pybind_support.h"
#include <stdint.h>
#include <stdint-gcc.h>
#include <cstdint>
#include "./jpeglib.h"
#include "./jerror.h"
#include <opencv2/imgproc/imgproc.hpp>
#include "dataset/core/tensor.h"
#include "dataset/kernels/tensor_op.h"
#include "dataset/util/status.h"

namespace mindspore {
namespace dataset {


Status ResizeWithBBoxOp::Compute(const std::vector<std::shared_ptr<Tensor>> &input, std::vector<std::shared_ptr<Tensor>> *output) {


  IO_CHECK_VECTOR(input, output);
  BOUNDING_BOX_CHECK(input);

  int32_t input_h=input[0]->shape()[0];
  int32_t input_w=input[0]->shape()[1];

  (*output).push_back(nullptr);
  (*output).push_back(nullptr);

  std::shared_ptr<CVTensor> input_cv=CVTensor::AsCVTensor(std::move(input[0]));

  Status stat = ResizeOp::Compute(std::static_pointer_cast<Tensor>(input_cv), &(*output)[0]);

  int32_t output_h=(*output)[0]->shape()[0]; //output height if ResizeWithBBox
  int32_t output_w=(*output)[0]->shape()[1]; //output height if ResizeWithBBox

  /*
  size_t numOfBBoxes = input[1]->shape()[0];
  typedef unsigned int unit32_t;


  for (int i = 0; i < numOfBBoxes; i++) {
    unit32_t bbox_height = 0;
    unit32_t bbox_width = 0;
    unit32_t bbox_xmin = 0;
    unit32_t bbox_ymin = 0;

    input[1]->GetItemAt<unit32_t>(&bbox_xmin, {i, 0});
    input[1]->GetItemAt<unit32_t>(&bbox_ymin, {i, 1});
    input[1]->GetItemAt<unit32_t>(&bbox_width, {i, 2});
    input[1]->GetItemAt<unit32_t>(&bbox_height, {i, 3});

    unit32_t new_bbox_xmin = bbox_xmin * output_w / input_w;
    unit32_t new_bbox_ymin = bbox_ymin * output_h / input_h;
    unit32_t new_bbox_width = bbox_width * output_w / input_w;
    unit32_t new_bbox_height = bbox_height * output_h / input_h;


    input[1]->SetItemAt<unit32_t>({i, 0}, new_bbox_xmin);
    input[1]->SetItemAt<unit32_t>({i, 1}, new_bbox_ymin);
    input[1]->SetItemAt<unit32_t>({i, 2}, new_bbox_width);
    input[1]->SetItemAt<unit32_t>({i, 3}, new_bbox_height);
  }
  */

  size_t bboxCount = input[1] -> shape()[0]; // number of rows in bbox tensor
  UpdateBBoxesForResize(input[1], bboxCount, output_w, output_h, input_w, input_h);

  (*output)[1]=std::move(input[1]); //moves boxes over to output

  return stat;


}

}  // namespace dataset
}  // namespace mindspore
