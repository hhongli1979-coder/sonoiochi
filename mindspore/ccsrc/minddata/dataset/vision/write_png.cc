/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/vision/write_png.h"
#include "minddata/dataset/core/cv_tensor.h"

namespace mindspore {
namespace dataset {

Status write_png(const std::shared_ptr<Tensor> &image, const std::string &filename, int compression_level) {
  if ( compression_level < 0 || compression_level > 9 ) {
    RETURN_STATUS_UNEXPECTED("Invalid compression_level " + std::to_string(compression_level) + ", should be from 0 to 9.");
  }
  
  std::vector<int> params;
  params.resize(2,0);
  params[0] = cv::IMWRITE_PNG_COMPRESSION;
  params[1] = compression_level;
  
  std::vector<unsigned char> buffer ;
  cv::Mat image_matrix ;
  
  std::shared_ptr<CVTensor> input_cv = CVTensor::AsCVTensor(image);
  image_matrix = input_cv->mat();
  if (!image_matrix.data) {
    RETURN_STATUS_UNEXPECTED("[Internal ERROR] encode_jpeg: load the image tensor failed.");
  }
  
  cv::imencode(".PNG", image_matrix, buffer, params);
  
  Path file(filename);
  if (file.IsDirectory()) {
    RETURN_STATUS_UNEXPECTED("Invalid file found: " + filename + ", should be file, but got directory.");
  }
  
  std::ofstream fs;
  
  fs.open(filename, std::ios::binary | std::ios::out);
  CHECK_FAIL_RETURN_UNEXPECTED(!fs.fail(), "Failed to open file: " + filename + " for writing.");

  fs.write((const char*)buffer.data(), (long int) buffer.size() );
  CHECK_FAIL_RETURN_UNEXPECTED(!fs.fail(), "Failed to write file: " + filename );

  fs.close();  
  
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
