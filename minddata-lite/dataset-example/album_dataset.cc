#include <iostream>
#include "datasets.h"
#include "transforms.h"

using namespace mindspore::dataset;
int main()
{
    // Create a Album Dataset
    std::string datasets_root_path_ = "./data";                                                  
    std::string folder_path = datasets_root_path_ + "/test_gen/images";
    std::string schema_file = datasets_root_path_ + "/test_gen/datasetSchema.json";
    std::vector<std::string> column_names = {"image", "label", "id"};
    std::shared_ptr<Dataset> ds = Dataset::AlbumDataset(folder_path, schema_file, column_names, true);

    // Create a Repeat operation on ds
    int32_t repeat_num = 2;
    ds = ds->Repeat(repeat_num);

    // Create objects for the tensor ops
    std::shared_ptr<TensorOp> resize_op = vision::Resize({32, 32});

    std::shared_ptr<TensorOp> center_crop_op = vision::CenterCrop({16, 16});

    // Create a Map operation on ds
    ds = ds->Map({resize_op, center_crop_op});

    // Create a Batch operation on ds
    int32_t batch_size = 1;
    ds = ds->Batch(batch_size);
    

    // Create an iterator over the result of the above dataset
    // This will trigger the creation of the Execution Tree and launch it.
    std::shared_ptr<Iterator> iter = ds->CreateIterator();

    // Iterate the dataset and get the each row
    std::unordered_map<std::string, std::shared_ptr<Tensor>> row;
    iter->GetNextRow(&row);

    uint64_t i = 0;
    while (row.size() != 0) {
        i++;
        auto image = row["image"];
        std::cout << "Tensor image shape: " << image->shape() << std::endl;
        iter->GetNextRow(&row);
    }

    // Manually terminate the pipeline
    iter->Stop();
}