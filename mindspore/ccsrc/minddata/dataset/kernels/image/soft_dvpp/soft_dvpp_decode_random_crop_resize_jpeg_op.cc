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
#include "minddata/dataset/kernels/image/soft_dvpp/soft_dvpp_decode_random_crop_resize_jpeg_op.h"
#include <string>

#include "opencv2/opencv.hpp"

#include "minddata/dataset/core/cv_tensor.h"
#include "minddata/dataset/kernels/image/image_utils.h"
#include "minddata/dataset/util/random.h"

namespace mindspore {
namespace dataset {
SoftDvppDecodeRandomCropResizeJpegOp::SoftDvppDecodeRandomCropResizeJpegOp(int32_t crop_width, int32_t crop_height)
    : crop_width_(crop_width), crop_height_(crop_height) {
  rnd_.seed(GetSeed());
}

Status SoftDvppDecodeRandomCropResizeJpegOp::GenRandomDvppCropInfo(const int32_t &image_w, const int32_t &image_h,
                                                                   SoftDpCropInfo *crop_info) {
  if (crop_width_ > image_w || crop_height_ > image_h) {
    RETURN_STATUS_UNEXPECTED("Target image width or length is greater than original image width or height.");
  }
  // GenCropPoints for cropping
  crop_info->left = std::uniform_int_distribution<int>(0, image_w - crop_width_)(rnd_);
  crop_info->up = std::uniform_int_distribution<int>(0, image_h - crop_height_)(rnd_);
  crop_info->right = crop_info->left + crop_width_;
  crop_info->down = crop_info->up + crop_height_;
  return Status::OK();
}

Status SoftDvppDecodeRandomCropResizeJpegOp::Compute(const std::shared_ptr<Tensor> &input,
                                                     std::shared_ptr<Tensor> *output) {
  IO_CHECK(input, output);
  if (!IsNonEmptyJPEG(input)) {
    RETURN_STATUS_UNEXPECTED("SoftDvppDecodeRandomCropResizeJpeg only support process jpeg image.");
  }
  int img_width = 0;
  int img_height = 0;
  RETURN_IF_NOT_OK(GetJpegImageInfo(input, &img_width, &img_height));
  SoftDpCropInfo crop_info;
  RETURN_IF_NOT_OK(GenRandomDvppCropInfo(img_width, img_height, &crop_info));

  try {
    unsigned char *buffer = const_cast<unsigned char *>(input->GetBuffer());
    CHECK_FAIL_RETURN_UNEXPECTED(buffer != nullptr, "The input image buffer is empty.");
    SoftDpProcsessInfo info;
    info.input_buffer = static_cast<uint8_t *>(buffer);
    info.input_buffer_size = input->SizeInBytes();
    info.output_width = crop_width_;
    info.output_height = crop_height_;
    cv::Mat out_rgb_img(crop_height_, crop_width_, CV_8UC3);
    info.output_buffer = out_rgb_img.data;
    info.output_buffer_size = crop_width_ * crop_height_ * 3;
    info.is_v_before_u = true;
    int ret = DecodeAndCropAndResizeJpeg(&info, crop_info);
    std::string error_info("Soft dvpp DecodeAndResizeJpeg failed with return code: ");
    error_info += std::to_string(ret);
    CHECK_FAIL_RETURN_UNEXPECTED(ret == 0, error_info);
    // std::shared_ptr<CVTensor> cv_tensor = std::make_shared<CVTensor>(out_rgb_img);
    // *output = std::static_pointer_cast<Tensor>(cv_tensor);
    *output = nullptr;
  } catch (const cv::Exception &e) {
    RETURN_STATUS_UNEXPECTED("Error in soft dvpp image decode and resize.");
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
