//
// Created by Mikhail Bobrikovich on 2/14/21.
//

#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <thread>
#include <chrono>
#include <jni.h>
#include <android/log.h>

#include <math.h>
#include <getopt.h>
#include <cstring>
#include <iostream>
#include <fstream>
#include <utility>
#include <Core/ToDAPI.h>
#include "include/context.h"
#include "include/train/loss_monitor.h"
#include "include/train/ckpt_saver.h"
#include "include/train/lr_scheduler.h"
#include "include/train/accuracy_metrics.h"
#include "include/train/classification_train_accuracy_monitor.h"
#include "include/datasets.h"
#include "include/vision_lite.h"
#include "include/transforms.h"

//static char* TAG = "ToD APP";

using mindspore::session::TrainLoopCallBack;
using mindspore::session::TrainLoopCallBackData;
using mindspore::session::RET_STOP_TRAINING;
using mindspore::lite::AccuracyMetrics;
using mindspore::dataset::Album;
using mindspore::dataset::Dataset;
using mindspore::dataset::TensorOperation;
using mindspore::dataset::vision::Normalize;
using mindspore::dataset::vision::Resize;
using mindspore::dataset::vision::Decode;
using mindspore::dataset::transforms::TypeCast;

class NetRunner {
public:
    ~NetRunner();
    NetRunner() { }

    void InitAndFigureInputs();
    int InitDB();
    int TrainLoop();
    float CalculateAccuracy(int max_tests = 0);
private:
    mindspore::session::TrainSession *session_ = nullptr;
    mindspore::session::TrainLoop *loop_ = nullptr;

    std::shared_ptr<Dataset> train_ds_;
    std::shared_ptr<Dataset> test_ds_;
    std::shared_ptr<AccuracyMetrics> acc_metrics_;

    std::string ms_file_ = "/data/local/tmp/package-arm64/emoji_train.ms";
    std::string data_dir_ = "/data/local/tmp/package-arm64/dataset";
    size_t data_size_ = 0;
    size_t batch_size_ = 0;
    unsigned int epochs_ = 150;
    int data_index_ = 0;
    int label_index_ = -1;
    int num_of_classes_ = 0;
    bool verbose_ = false;
    int save_checkpoint_ = 0;
};

int DataLoaderFunc(std::vector<mindspore::tensor::MSTensor *> inputs,  mindspore::dataset::MSTensorVec* row_vec) {
    auto num_of_inputs = inputs.size();
    if ((num_of_inputs == 0) || (row_vec == nullptr) || (num_of_inputs != row_vec->size())) {
        return RET_STOP_TRAINING;
    }
    unsigned int i = 0;
    {
        // copy only 1 channel from data input
        float *input_data = reinterpret_cast<float *>(inputs.at(i)->MutableData());
        const float *row_data = reinterpret_cast<const float *>(row_vec->at(i).MutableData());
        auto data_size = row_vec->at(i).DataSize();
        auto input_data_size = inputs.at(i)->Size();
        if (data_size != 3 * input_data_size) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Model Input tensor %d size (%ld) does not match dataset size (%ld)",
                    i,inputs.at(i)->Size(),data_size);
            std::cout << "Model Input tensor " << i << " size ("<< inputs.at(i)->Size() <<
                      ") does not match dataset size (" << data_size << ")\n";
            return RET_STOP_TRAINING;
        }
        for (int hw = 0; hw < inputs.at(i)->ElementsNum(); hw++) {
            input_data[hw] = row_data[hw*3] / 255.0;
        }
    }
    {
        //for labels i = 1;
        i = 1;
        unsigned char *input_data = reinterpret_cast<unsigned char *>(inputs.at(i)->MutableData());
        const unsigned char *row_data = reinterpret_cast<const unsigned char *>(row_vec->at(i).MutableData());
        auto data_size = row_vec->at(i).DataSize();
        if (data_size != inputs.at(i)->Size()) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Model labels tensor %d size (%ld) does not match dataset size (%ld)",
                                i,inputs.at(i)->Size(),data_size);
            std::cout << "Model Input tensor " << i << " size ("<< inputs.at(i)->Size() <<
                      ") does not match dataset size (" << data_size << ")\n";
            return RET_STOP_TRAINING;
        }
        std::copy(row_data, row_data + data_size, input_data);
    }
    return 0;
}

// Definition of verbose callback function after forwarding operator.
bool after_callback(const std::vector<mindspore::tensor::MSTensor *> &after_inputs,
                    const std::vector<mindspore::tensor::MSTensor *> &after_outputs,
                    const mindspore::CallBackParam &call_param) {
    printf("%s\n", call_param.node_name.c_str());
    for (size_t i = 0; i < after_inputs.size(); i++) {
        int num2p = (after_inputs.at(i)->ElementsNum());
        printf("in%zu(%d): ", i, num2p);
        if (num2p > 10) num2p = 10;
        if (after_inputs.at(i)->data_type() == mindspore::kNumberTypeInt32) {
            auto d = reinterpret_cast<int *>(after_inputs.at(i)->MutableData());
            for (int j = 0; j < num2p; j++) printf("%d, ", d[j]);
        } else {
            auto d = reinterpret_cast<float *>(after_inputs.at(i)->MutableData());
            for (int j = 0; j < num2p; j++) printf("%f, ", d[j]);
        }
        printf("\n");
    }
    for (size_t i = 0; i < after_outputs.size(); i++) {
        auto d = reinterpret_cast<float *>(after_outputs.at(i)->MutableData());
        int num2p = (after_outputs.at(i)->ElementsNum());
        printf("ou%zu(%d): ", i, num2p);
        if (num2p > 10) num2p = 10;
        for (int j = 0; j < num2p; j++) printf("%f, ", d[j]);
        printf("\n");
    }
    return true;
}

NetRunner::~NetRunner() {
    if (loop_ != nullptr) delete loop_;
}

void NetRunner::InitAndFigureInputs() {
    mindspore::lite::Context context;
    context.device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ = mindspore::lite::NO_BIND;
    context.device_list_[0].device_info_.cpu_device_info_.enable_float16_ = false;
    context.device_list_[0].device_type_ = mindspore::lite::DT_CPU;
    context.thread_num_ = 1;

    loop_ = mindspore::session::TrainLoop::CreateTrainLoop(ms_file_, &context);
    session_ = loop_->train_session();
    //session_->SetupVirtualBatch(9);
    assert(nullptr != session_);

    acc_metrics_ = std::shared_ptr<AccuracyMetrics>(new AccuracyMetrics);

    loop_->Init({acc_metrics_.get()});

    auto inputs = session_->GetInputs();
    assert(inputs.size() > 1);
}

float NetRunner::CalculateAccuracy(int max_tests) {
    test_ds_ = Album(data_dir_ + "/images_te", data_dir_ + "/dataset_schema.json",  std::vector<std::string>{"image", "label"}, true);
    // std::shared_ptr<TensorOperation> decode = Decode(false);
    std::shared_ptr<TensorOperation> resize = Resize({28, 28});
    // std::shared_ptr<TensorOperation> rescale_op = Normalize({0.0, 0.0, 0.0}, {255.0, 255.0, 255.0});
    std::shared_ptr<TensorOperation> typecast_f = TypeCast("float32");

    //test_ds_ = test_ds_->Map({decode, resize, typecast_f}, { "image" });
    test_ds_ = test_ds_->Map({resize, typecast_f}, { "image" });

    std::shared_ptr<TensorOperation> typecast = TypeCast("int32");
    std::shared_ptr<TensorOperation> one_hot = mindspore::dataset::transforms::OneHot(10);
    test_ds_ = test_ds_->Map({typecast, one_hot, typecast_f}, { "label" });
    auto inputs = session_->GetInputs();
    int batch_size = inputs.at(0)->shape().at(0);

    test_ds_ = test_ds_->Batch(batch_size, true);

    //Rescaler rescale(255.0);

    loop_->Eval(test_ds_.get(), {}, DataLoaderFunc);
    //loop_->Eval(test_ds_.get(), std::vector<TrainLoopCallBack *>{&rescale}, DataLoaderFunc);
    __android_log_print(ANDROID_LOG_INFO, TAG, "Eval Accuracy is %f",
                        acc_metrics_->Eval());

    std::cout << "Eval Accuracy is " << acc_metrics_->Eval() << std::endl;

    return acc_metrics_->Eval();
}

int NetRunner::InitDB() {
    std::string dataset = data_dir_ + std::string("/images_tr");
    std::string schema = data_dir_ + std::string("/dataset_schema.json");
    train_ds_ = Album(dataset, schema,  std::vector<std::string>{"image", "label"}, true);
    // std::shared_ptr<TensorOperation> decode = Decode(false);
    std::shared_ptr<TensorOperation> resize = Resize({28, 28});
    std::shared_ptr<TensorOperation> typecast_f = TypeCast("float32");
    // std::shared_ptr<TensorOperation> rescale_op = Normalize({0.0, 0.0, 0.0}, {255.0, 255.0, 255.0});
    // std::shared_ptr<TensorOperation> rescale_op = Rescale(255.0, 0.0);
    train_ds_ = train_ds_->Map({resize, typecast_f}, { "image" });

    std::shared_ptr<TensorOperation> typecast = TypeCast("int32");
    std::shared_ptr<TensorOperation> one_hot = mindspore::dataset::transforms::OneHot(10);
    train_ds_ = train_ds_->Map({typecast, one_hot, typecast_f}, { "label" });

    // train_ds_ = train_ds_->Shuffle(2);
    auto inputs = session_->GetInputs();
    int batch_size = inputs.at(0)->shape().at(0);
    std::cout << "batch size is " << batch_size << std::endl;
    train_ds_ = train_ds_->Batch(batch_size, true);

    if (verbose_) {
        std::cout << "DatasetSize is " << train_ds_->GetDatasetSize() << std::endl;
    }

    return 0;
}

int NetRunner::TrainLoop() {
    //struct mindspore::lite::StepLRLambda step_lr_lambda(1, 0.9);
    //mindspore::lite::LRScheduler step_lr_sched(mindspore::lite::StepLRLambda, static_cast<void *>(&step_lr_lambda), 100);

    mindspore::lite::LossMonitor lm(10);
    mindspore::lite::ClassificationTrainAccuracyMonitor am(10);
    //mindspore::lite::CkptSaver cs(1000, std::string("emoji"));
    //Rescaler rescale(255.0);

    loop_->Train(epochs_, train_ds_.get(), std::vector<TrainLoopCallBack *>{&lm, &am}, DataLoaderFunc);
    //loop_->Train(epochs_, train_ds_.get(), std::vector<TrainLoopCallBack *>{&rescale, &lm, &cs, &am, &step_lr_sched}, DataLoaderFunc);
    return 0;
}

const char *LETTERS_MODEL = "letters_model";
const char *EMOJI_MODEL = "emoji_model";
const char *TRAINING_MODEL = "training_model";

int getRandomValue(JNIEnv* env, jstring modelName) {

    const char *nativeString1 = env->GetStringUTFChars(modelName, 0);

    int result = -1;

    srand(time(nullptr));

    if (strcmp(nativeString1, LETTERS_MODEL) == 0) {
        result = rand() % 27;
    } else if (strcmp(nativeString1, EMOJI_MODEL) == 0) {
        result = rand() % 9;
    } else if (strcmp(nativeString1, TRAINING_MODEL) == 0) {
        result = rand() % 100 + 1;
    }

    env->ReleaseStringUTFChars(modelName, nativeString1);

    return result;

}

namespace {
    ToDAPI *g_todAPI;
}

static std::string Jstring2string(JNIEnv* env, jstring jStr)
{
    if (!jStr)
        return "";

    const jclass stringClass = env->GetObjectClass(jStr);
    const jmethodID getBytes = env->GetMethodID(stringClass, "getBytes", "(Ljava/lang/String;)[B");
    const auto stringJbytes = (jbyteArray)env->CallObjectMethod(jStr, getBytes, env->NewStringUTF("UTF-8"));

    auto length = (size_t)env->GetArrayLength(stringJbytes);
    jbyte* pBytes = env->GetByteArrayElements(stringJbytes, nullptr);

    std::string ret = std::string(reinterpret_cast<char *>(pBytes), length);
    env->ReleaseByteArrayElements(stringJbytes, pBytes, JNI_ABORT);

    env->DeleteLocalRef(stringJbytes);
    env->DeleteLocalRef(stringClass);
    return ret;
}

void ParseGeneral(const JNIEnv *env, const rapidjson::Document &document)
{
    Conf::GetInstance().SetInternalStoragePath(document["General"]["InternalStoragePath"].GetString());
    Conf::GetInstance().SetMaximumImageSize(document["General"]["MaximumImageSize"].GetInt());
    Conf::GetInstance().SetAffinity(document["General"]["Affinity"].GetInt());
    Conf::GetInstance().SetAffinity(document["General"]["CPU"].GetInt());
    Conf::GetInstance().SetMaxThreads(document["General"]["MaxThreads"].GetInt());

    Conf::GetInstance().SetModelDir(document["General"]["ModelDir"].GetString());
    Conf::GetInstance().SetModelInputDir(document["General"]["ModelInputDir"].GetString());
    Conf::GetInstance().SetModelOutputDir(document["General"]["ModelOutputDir"].GetString());
    Conf::GetInstance().SetMindDataJsonDir(document["General"]["MindDataJsonDir"].GetString());
    Conf::GetInstance().SetMindDataSchemaFile(document["General"]["MindDataSchemaFile"].GetString());

    std::string schemaContent = "{\"columns\":{\"image\":{\"type\":\"uint8\",\"rank\": "
                                "0},\"image_filename\":{\"type\": \"string\",\"rank\": 0},"
                                "\"label\":{\"type\":\"string\",\"rank\": 0},\"id\" : {\"type\": "
                                "\"int64\",\"rank\": 0},\"_faceFileNames\" : {\"type\": "
                                "\"string\",\"rank\": 0},"
                                "\"_embedding\" : {\"type\": \"float32\",\"rank\": 0},\"_isForTrain\" "
                                ": {\"type\" : \"int32\",\"rank\": 0},"
                                "\"_noOfFaces\" : {\"type\" : \"int32\",\"rank\": "
                                "0},\"_boundingBoxes\" : {\"type\":\"float32\",\"rank\": 0},"
                                "\"_confidences\" : {\"type\":\"float32\",\"rank\": 0},\"_landmarks\" "
                                ": {\"type\":\"float32\",\"rank\": 0},"
                                "\"_imageQualities\" : {\"type\":\"float32\",\"rank\": "
                                "0},\"_faceEmbeddings\": {\"type\":\"float32\",\"rank\": 0} } }";

    Conf::GetInstance().SetSchemaContent(schemaContent);
    Conf::GetInstance().SetJnienv(env);
}


extern "C" JNIEXPORT void JNICALL
Java_java_com_mindspore_MindSporeJNI_configure(JNIEnv* env, jclass thiz, jobject conf) {

    jclass jsonClass = env->FindClass("org/json/JSONObject");
    jmethodID methodToString = env->GetMethodID(jsonClass, "toString", "()Ljava/lang/String;");
    std::string jsonStr = Jstring2string(env, (jstring)(env->CallObjectMethod(conf, methodToString)));
    rapidjson::Document document;
    document.Parse(jsonStr.c_str());

    if (g_todAPI == nullptr) {
        ParseGeneral(env, document);

        // Create TOD API
        g_todAPI = new ToDAPI();
        g_todAPI->Init();

        //ParseChains(document);
    }

}

extern "C" JNIEXPORT jobject JNICALL
Java_java_com_mindspore_MindSporeJNI_eval(JNIEnv* env, jclass thiz, jstring modelName, jobject listFilePath) {
    auto net = new NetRunner();
    net->InitAndFigureInputs();
    net->InitDB();
    auto acc = net->CalculateAccuracy();
    __android_log_print(ANDROID_LOG_INFO, TAG, "pre train accurecy %f", acc);
    net->TrainLoop();
    acc = net->CalculateAccuracy();
    __android_log_print(ANDROID_LOG_INFO, TAG, "post train accurecy %f", acc);

    delete net;
    // TOD: call to eval of model name

    jclass mapClass = env->FindClass("java/util/HashMap");
    jmethodID initMapMethod = env->GetMethodID(mapClass, "<init>", "(I)V");
    jmethodID putMapMethod = env->GetMethodID(mapClass, "put","(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");

    jclass listClass = env->FindClass("java/util/ArrayList");
    jmethodID initArrayListMethod = env->GetMethodID(listClass, "<init>", "(I)V");
    jmethodID addItemListMethod = env->GetMethodID(listClass, "add", "(Ljava/lang/Object;)Z");

    jclass pairClass = env->FindClass("android/util/Pair");
    jmethodID initPairMethod = env->GetMethodID(pairClass, "<init>", "(Ljava/lang/Object;Ljava/lang/Object;)V");

    jclass integerClass = env->FindClass("java/lang/Integer");
    jmethodID initIntegerMethod = env->GetMethodID(integerClass, "<init>", "(I)V");

    jclass floatClass = env->FindClass("java/lang/Float");
    jmethodID initFloatMethod = env->GetMethodID(floatClass, "<init>", "(F)V");

    jobject randomLabel = env->NewObject(integerClass, initIntegerMethod, getRandomValue(env, modelName));
    jobject confidentValue = env->NewObject(floatClass, initFloatMethod, 1.0f);
    jobject pair = env->NewObject(pairClass, initPairMethod, randomLabel, confidentValue);
    jobject list = env->NewObject(listClass, initArrayListMethod, 1);
    jobject hashMap = env->NewObject(mapClass, initMapMethod, 1);

    env->CallBooleanMethod(list, addItemListMethod, pair);
    env->CallObjectMethod(hashMap, putMapMethod, modelName, list);

    return hashMap;
}

extern "C" JNIEXPORT void JNICALL
Java_java_com_mindspore_MindSporeJNI_buildDataAndTrain(JNIEnv* env, jclass thiz, jstring modelName, jobject filePathMap) {

    // TOD: build and train the model

    jmethodID stepMethod = env->GetStaticMethodID(thiz, "step", "(Ljava/lang/String;IFF)V");

    for (int i = 1; i <= 100; ++i) {
        std::this_thread::sleep_for (std::chrono::milliseconds (200));

        // callback to the java level
        env->CallStaticVoidMethod(thiz, stepMethod, modelName, i, (float) getRandomValue(env, modelName), (float) getRandomValue(env, modelName));
    }
}