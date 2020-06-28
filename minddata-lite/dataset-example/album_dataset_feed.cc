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
#include <iostream>
#include "datasets.h"
#include "transforms.h"
#include "utils/tensor_utils.h"

using namespace std;
using namespace mindspore::dataset::api;
using mindspore::dataset::Tensor;

int main()
{
    // Create a Album Dataset
    string datasets_root_path_ = "./data";
    string folder_path = datasets_root_path_ + "/test_gen/images";
    string schema_file = datasets_root_path_ + "/test_gen/datasetSchema.json";
    vector<string> column_names = {"image", "label", "id"};
    shared_ptr<Dataset> ds = Dataset::Album(folder_path, schema_file, column_names, true);

    // Create a Repeat operation on ds
    int32_t repeat_num = 2;
    ds = ds->Repeat(repeat_num);

    // Create objects for the tensor ops
    shared_ptr<TensorOperation> resize_op = vision::Resize({256});

    shared_ptr<TensorOperation> center_crop_op = vision::CenterCrop({224});

    // Create a Map operation on ds
    ds = ds->Map({resize_op, center_crop_op});

    // Create a Batch operation on ds
    int32_t batch_size = 1;
    //ds = ds->Batch(batch_size);


    // Create an iterator over the result of the above dataset
    // This will trigger the creation of the Execution Tree and launch it.
    shared_ptr<Iterator> iter = ds->CreateIterator();

    // Iterate the dataset and get the each row

    uint64_t i = 0;
    for (auto &row: *iter) {
        i++;
        // 'auto' will work too, using explicit type to make it clear.
        shared_ptr<Tensor> image = row["image"];
        cout << "Image shape: " << image->shape() << endl;
        string tensor_name = "./image_" + to_string(i) + ".JPEG";
        SaveImageTensor(image, tensor_name);
        int64_t id=3;
        GetItemAt(row["id"], &id, {});
        //row["id"]->GetItemAt(&id, vector<dsize_t>(0));
        cout << "Tensor_" << i << "(id=" << id << ")" << endl;
        Eigen::Tensor<uint8_t, 3> image_tensor = ConverToEigenTensor(image, 224, 224, 3);
        for (int ind = 0; ind < 9; ++ind) {
           cout << (int)image_tensor(ind,0,0) << ", "; 
        }
        cout << (int)image_tensor(9,0,0) << endl;
    }

    // Manually terminate the pipeline
    iter->Stop();
}
