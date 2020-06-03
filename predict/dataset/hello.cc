#include <jni.h>
#include <string>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "common/utils.h"
#include "common/common.h"
#include "dataset/core/client.h"
#include "dataset/core/global_context.h"
#include "dataset/engine/datasetops/source/mnist_op.h"
#include "dataset/engine/datasetops/source/sampler/distributed_sampler.h"
#include "dataset/engine/datasetops/source/sampler/pk_sampler.h"
#include "dataset/engine/datasetops/source/sampler/random_sampler.h"
#include "dataset/engine/datasetops/source/sampler/sampler.h"
#include "dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "dataset/engine/datasetops/source/sampler/subset_random_sampler.h"
#include "dataset/engine/datasetops/source/sampler/weighted_random_sampler.h"
#include "dataset/kernels/image/resize_op.h"
#include "dataset/kernels/image/center_crop_op.h"
#include "dataset/util/de_error.h"
#include "dataset/util/path.h"
#include "dataset/util/status.h"
#include "securec.h"
#include "assert.h"
#include "dataset/kernels/image/decode_op.h"
#include <opencv2/opencv.hpp>
#include "utils/log_adapter.h"

#if defined(__ANDROID__) || defined(ANDROID)
#include <android/log.h>
#include <android/asset_manager.h>
#endif

// namespace common = mindspore::common;
using namespace mindspore::dataset;
namespace de = mindspore::dataset;

using mindspore::MsLogLevel::ERROR;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::LogStream;


std::shared_ptr<de::BatchOp> Batch(int32_t batch_size = 1, bool drop = false, int rows_per_buf = 2) {
    Status rc;
    std::shared_ptr<de::BatchOp> op;
    rc = de::BatchOp::Builder(batch_size).SetDrop(drop).Build(&op);
    assert(rc.IsOk());
    return op;
}

std::shared_ptr<de::RepeatOp> Repeat(int repeat_cnt = 1) {
    de::RepeatOp::Builder builder(repeat_cnt);
    std::shared_ptr<de::RepeatOp> op;
    Status rc = builder.Build(&op);
    assert(rc.IsOk());
    return op;
}

std::shared_ptr<de::ExecutionTree> Build(std::vector<std::shared_ptr<de::DatasetOp>> ops) {
    std::shared_ptr<de::ExecutionTree> tree = std::make_shared<de::ExecutionTree>();
    for (int i = 0; i < ops.size(); i++) {
        tree->AssociateNode(ops[i]);
        if (i > 0) {
        ops[i]->AddChild(ops[i - 1]);
        }
        if (i == ops.size() - 1) {
        tree->AssignRoot(ops[i]);
        }
    }
    return tree;
}

Status Create1DTensor(std::shared_ptr<Tensor> *sample_ids, int64_t num_elements, unsigned char *data = nullptr,
                      DataType::Type data_type = DataType::DE_UINT32) {
    TensorShape shape(std::vector<int64_t>(1, num_elements));
    RETURN_IF_NOT_OK(
        Tensor::CreateTensor(sample_ids, TensorImpl::kFlexible, shape, DataType(data_type), data));
    if (data == nullptr) {
        (*sample_ids)->StartAddr();  // allocate memory in case user forgets!
    }
    return Status::OK();
}

std::shared_ptr<MnistOp> CreateMnist(int64_t num_wrks, int64_t rows, int64_t conns, std::string path,
                                     bool shuf = false, std::unique_ptr<Sampler> sampler = nullptr,
                                     int64_t num_samples = 0) {
    std::shared_ptr<MnistOp> so;
    MnistOp::Builder builder;
    Status rc = builder.SetNumWorkers(num_wrks).SetDir(path).SetRowsPerBuffer(rows)
                        .SetOpConnectorSize(conns).SetSampler(std::move(sampler))
                        .SetNumSamples(num_samples).Build(&so);
    return so;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_mindsporepredict_MainActivity_stringFromJNI(
        JNIEnv* env,
        jobject /* this */) {
    std::string hello = "Hello World!";
    MS_LOG(DEBUG) << "TESTING DEBUG LOG FROM DATASET_LITE" << std::endl;
    MS_LOG(WARNING) << "TESTING WARNING LOG FROM DATASET_LITE" << std::endl;
    MS_LOG(INFO) << "TESTING INFO LOG FROM DATASET_LITE" << std::endl;
    return env->NewStringUTF(hello.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_mindsporepredict_MainActivity_pathTest(
        JNIEnv* env,
        jobject /* this */,
        jstring path) {
    MS_LOG(WARNING) << env->GetStringUTFChars(path, 0);
    Path f(env->GetStringUTFChars(path, 0));
    MS_LOG(WARNING) << f.Exists() << f.IsDirectory() << f.ParentPath();
    // Print out the first few items in the directory
    auto dir_it = Path::DirIterator::OpenDirectory(&f);
    MS_LOG(WARNING) << dir_it.get();
    int i = 0;
    while (dir_it->hasNext()) {
        Path v = dir_it->next();
        MS_LOG(WARNING) << v.toString() << "\n";
        i++;
        if (i > 5)
            break;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_mindsporepredict_MainActivity_mnistTest1(
        JNIEnv* env,
        jobject /* this */) {
    __android_log_print(ANDROID_LOG_INFO, "ERVINTAG", "Start Mnist Test1");
    std::string folder_path = "/sdcard/data/testMnistData/";
    auto tree = Build({CreateMnist(16, 2, 32, folder_path, false, nullptr, 10), Repeat(2)});
    tree->Prepare();
    uint32_t res[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    Status rc = tree->Launch();
    if (rc.IsError()) {
        __android_log_print(ANDROID_LOG_ERROR, "ERVINTAG", "Return code error detected during tree launch: %s", rc.ToString().c_str());
    } else {
        DatasetIterator di(tree);
        TensorMap tensor_map;
        rc = di.GetNextAsMap(&tensor_map);
        assert(rc.IsOk() == true);
        uint64_t i = 0;
        uint32_t label = 0;
        TensorShape expected_shape({28, 28, 1});
        while (tensor_map.size() != 0) {
            tensor_map["label"]->GetItemAt<uint32_t>(&label, {});
            MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << label << "\n";
            assert(tensor_map["image"]->shape() == expected_shape);
            i++;
            di.GetNextAsMap(&tensor_map);
        }
        assert(i == 20);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_mindsporepredict_MainActivity_mnistTest2(
        JNIEnv* env,
        jobject /* this */) {
    __android_log_print(ANDROID_LOG_INFO, "ERVINTAG", "Start Mnist Test2");
    std::string folder_path = "/sdcard/data/testMnistData/";
    
    std::vector<std::shared_ptr<TensorOp>> augs;
    auto resize_op = std::make_shared<ResizeOp>(32, 32);
    auto center_crop_op = std::make_shared<CenterCropOp>(16, 16);
    augs.push_back(resize_op);
    augs.push_back(center_crop_op);

    std::shared_ptr<MapOp> map_op;
    MapOp::Builder map_op_builder;
    map_op_builder.SetTensorFuncs(augs).SetNumWorkers(6);
    Status rc = map_op_builder.Build(&map_op);
    assert(rc.IsOk());


    auto tree = Build({CreateMnist(16, 2, 32, folder_path, false, nullptr, 10), Repeat(2), map_op, Batch(5)});
    tree->Prepare();
    uint32_t res[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    rc = tree->Launch();
    if (rc.IsError()) {
        MS_LOG(ERROR) << "Return code error detected during tree launch: " << rc.ToString() << ".";
        assert(false);
    } else {
        DatasetIterator di(tree);
        TensorMap tensor_map;
        di.GetNextAsMap(&tensor_map);
        assert(rc.IsOk());
        uint64_t i = 0;
        uint32_t label = 0;
        TensorShape expected_shape({16, 16, 1});
        while (tensor_map.size() != 0) {
            std::shared_ptr<Tensor> label;
            Create1DTensor(&label, 5, reinterpret_cast<unsigned char *>(res[i % 4]));
            //assert((*label) == (*tensor_map["label"]));
            MS_LOG(DEBUG) << "row: " << i << "\t" << tensor_map["image"]->shape() << "label:" << *tensor_map["label"] << "\n";
            i++;
            di.GetNextAsMap(&tensor_map);
        }
        assert(i == 4);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_mindsporepredict_MainActivity_decodeTest(
        JNIEnv* env,
        jobject /* this */) {
    std::string filename = "/sdcard/data/apple.jpg";
    std::ifstream tmp(filename, std::ios::binary | std::ios::ate);
    dsize_t file_size = tmp.tellg();
    tmp.close();

    std::ifstream file(filename, std::ios::binary);
    TensorShape in_shape({file_size});
    std::shared_ptr<Tensor> raw_input_tensor_ = std::make_shared<Tensor>(in_shape, DataType(DataType::DE_UINT8));

    file.read(reinterpret_cast<char *>(raw_input_tensor_->StartAddr()), raw_input_tensor_->SizeInBytes());
    
    MS_LOG(INFO) << "Doing testDecode";
    TensorShape s = TensorShape({1});
    DecodeOp op(true);
    for (int i = 0; i<=1000; ++i) {
        std::shared_ptr<Tensor> output_tensor;
        op.Compute(raw_input_tensor_, &output_tensor);
    }
    std::shared_ptr<Tensor> output_tensor;
    op.Compute(raw_input_tensor_, &output_tensor);
    //CheckImageShapeAndData(output_tensor, kDecode);
}
