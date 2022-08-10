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

#include "minddata/dataset/vision/read_image.h"

namespace mindspore {
namespace dataset {

Status read_image(const std::string &filename, int mode, TensorPtr *out) {
  RETURN_UNEXPECTED_IF_NULL(out);
  
  Path file(filename);
  if (file.IsDirectory()) {
    RETURN_STATUS_UNEXPECTED("Invalid file found: " + filename + ", should be file, but got directory.");
  }
  
  if (file.Exists() == 0 ) {
    RETURN_STATUS_UNEXPECTED("Can not find: " + filename + ", make sure the file is exist.");
  }

  cv::Mat image ;

  image = cv::imread(filename, mode);
  
  if( image.data == NULL )
      RETURN_STATUS_UNEXPECTED("Can not read file: " + filename );
      
  TensorShape img_tensor_shape = TensorShape({image.size[0], image.size[1], image.channels()});
  DataType pixel_type = DataType(DataType::DE_UINT8) ;
  
  RETURN_IF_NOT_OK(Tensor::CreateFromMemory(img_tensor_shape, pixel_type, image.data, out));

  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
