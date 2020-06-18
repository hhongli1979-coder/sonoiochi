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
#include "dataset/core/config_manager.h"
#include "example-utils/tensor_validators.h"

using namespace std;
using namespace mindspore::dataset;

int main()
{
    int32_t original_seed = GlobalContext::config_manager()->seed();
    GlobalContext::config_manager()->set_seed(0);
    // Create a Album Dataset
    string datasets_root_path_ = "./data";                                                  
    string folder_path = datasets_root_path_ + "/test_gen/images";
    string schema_file = datasets_root_path_ + "/test_gen/datasetSchema.json";
    vector<string> column_names = {"image", "label", "id"};
    shared_ptr<Dataset> ds = Dataset::AlbumDataset(folder_path, schema_file, column_names, true);

    // Create a Repeat operation on ds
    int32_t repeat_num = 2;
    ds = ds->Repeat(repeat_num);

    // Create objects for the tensor ops
    shared_ptr<TensorOp> resize_op = vision::Resize({256});

    shared_ptr<TensorOp> center_crop_op = vision::CenterCrop({224});

    // Create a Map operation on ds
    ds = ds->Map({resize_op, center_crop_op});

    // Create a Batch operation on ds
    int32_t batch_size = 1;
    ds = ds->Batch(batch_size);
    

    // Create an iterator over the result of the above dataset
    // This will trigger the creation of the Execution Tree and launch it.
    shared_ptr<Iterator> iter = ds->CreateIterator();

    // Iterate the dataset and get the each row
    unordered_map<string, shared_ptr<Tensor>> row;
    iter->GetNextRow(&row);
    
    uint64_t i = 0;
    while (row.size() != 0) {
        i++;
        auto image = row["image"];
        string tensor_name = datasets_root_path_ + "/validation/test_gen/tensor_" + to_string(i) + ".ts";
        //SaveRawTensor(image, tensor_name);
        shared_ptr<Tensor> expected_tensor = GetRawTensor(tensor_name);
        if (!CompareTensor(expected_tensor, image)) {
            cout << "tensor are different, expected tensor is: " << tensor_name << endl;
            return 1;
        } 
        int64_t id;
        row["id"]->GetSignedIntAt(&id, vector<dsize_t>(0));
        cout << "Tensor_" << i << "(id=" << id << ") passed validation" << endl;
        iter->GetNextRow(&row);
    }

    // Manually terminate the pipeline
    iter->Stop();
}