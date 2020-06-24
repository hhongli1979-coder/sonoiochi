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
#include "dataset/include/utils/tensor_utils.h"
#include <fstream>
#include <memory>
#include <opencv2/opencv.hpp>
#include "dataset/core/cv_tensor.h"
#include "dataset/kernels/image/image_utils.h"

namespace mindspore {
namespace dataset {

const std::shared_ptr<Tensor> GetImageTensor(std::string filename) {
    std::shared_ptr<Tensor> input;
    try {
        cv::Mat raw_cv_image_ = cv::imread(filename, cv::ImreadModes::IMREAD_COLOR);
        input = std::dynamic_pointer_cast<Tensor>(std::make_shared<CVTensor>(raw_cv_image_));
        SwapRedAndBlue(input, &input);
        if (raw_cv_image_.data) {
            MS_LOG(INFO) << "Reading was successful. Height:" << raw_cv_image_.rows << " Width: " << raw_cv_image_.cols
                        << " Channels:" << raw_cv_image_.channels() << ".";
        }
    } catch (...) {
        MS_LOG(ERROR) << "Error in GetImageTensor.";
    }
    return input;
}

const std::shared_ptr<Tensor> GetRawTensor(std::string filename) {
    std::shared_ptr<Tensor> input;
    try {
        Tensor::CreateTensor(&input, filename);
    } catch (...) {
        MS_LOG(ERROR) << "Error in GetRawTensor.";
    }
    return input;
}

void SaveImageTensor(const std::shared_ptr<Tensor> &tensor, std::string filename) {
    if (tensor->Rank() != 3) {
        MS_LOG(ERROR) << "Tensor is not recognized as image";
        return;
    }
    std::shared_ptr<Tensor> output;
    SwapRedAndBlue(tensor, &output);
    cv::Mat output_image_CV = CVTensor::AsCVTensor(std::move(output))->mat();
    cv::imwrite(filename, output_image_CV);
}

void SaveRawTensor(const std::shared_ptr<Tensor> &tensor, std::string filename) {
    try {
        std::ofstream tmp(filename, std::ios::binary | std::ios::out);
        tmp.write(reinterpret_cast<const char*>(tensor->GetBuffer()), tensor->SizeInBytes());
        tmp.close();
    } catch (...) {
        MS_LOG(ERROR) << "Error in GetImageTensor.";
    }
}

bool CompareTensor(const std::shared_ptr<Tensor> &tensor1, const std::shared_ptr<Tensor> &tensor2) {
    if (tensor1 == nullptr && tensor2 == nullptr) {
        return true;
    }
    if (tensor1 == nullptr || tensor2 == nullptr) {
        return false;
    }
    if (tensor1->GetBuffer() == nullptr && tensor2->GetBuffer() == nullptr) {
        return true;
    }
    if ((tensor1->GetBuffer() == nullptr && tensor2->GetBuffer() != nullptr) || 
        (tensor1->GetBuffer() != nullptr && tensor2->GetBuffer() == nullptr) || 
        (tensor1->SizeInBytes() != tensor2->SizeInBytes())) {
        return false;
    }
    
    // use mem compare to compare the two data, size are already verified
    return memcmp(tensor1->GetBuffer(), tensor2->GetBuffer(), tensor1->SizeInBytes()) == 0;
}

void GetItemAt(const std::shared_ptr<Tensor> &tensor, int64_t *o, const std::vector<dsize_t> &index) {
    tensor->GetItemAt(o, index);
}


}  // namespace dataset
}  // namespace mindspore
