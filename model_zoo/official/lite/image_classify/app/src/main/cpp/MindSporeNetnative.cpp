/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 */
#include <android/bitmap.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <jni.h>
#include <cstring>
#include <set>

#include <MindSpore/errorcode.h>
#include <MindSpore/ms_tensor.h>
#include "MindSporeNetnative.h"
#include "opencv2/core.hpp"
#include "opencv2/imgproc.hpp"
#include "MindSpore/MSNetWork.h"
#include "HMS/HMS_label_thres.h"

using namespace cv;
using namespace mindspore;
using namespace mindspore::tensor;

#define MS_PRINT(format, ...) __android_log_print(ANDROID_LOG_INFO, "MSJNI", format, ##__VA_ARGS__)


void BitmapToMat2(JNIEnv *env, jobject &bitmap, Mat &mat, jboolean needUnPremultiplyAlpha) {
    AndroidBitmapInfo info;
    void *pixels = nullptr;
    Mat &dst = mat;
    CV_Assert(AndroidBitmap_getInfo(env, bitmap, &info) >= 0);
    CV_Assert(info.format == ANDROID_BITMAP_FORMAT_RGBA_8888 ||
              info.format == ANDROID_BITMAP_FORMAT_RGB_565);
    CV_Assert(AndroidBitmap_lockPixels(env, bitmap, &pixels) >= 0);
    CV_Assert(pixels);

    dst.create(info.height, info.width, CV_8UC4);
    if (info.format == ANDROID_BITMAP_FORMAT_RGBA_8888) {
        Mat tmp(info.height, info.width, CV_8UC4, pixels);
        if (needUnPremultiplyAlpha) {
            cvtColor(tmp, dst, COLOR_RGBA2BGR);
        } else {

            tmp.copyTo(dst);
        }
    } else {
        Mat tmp(info.height, info.width, CV_8UC4, pixels);
        cvtColor(tmp, dst, COLOR_BGR5652RGBA);
    }
    AndroidBitmap_unlockPixels(env, bitmap);
    return;
}

void BitmapToMat(JNIEnv *env, jobject &bitmap, Mat &mat) {
    BitmapToMat2(env, bitmap, mat, true);
}

/**
 * Processing image with resize and normalize.
 */
cv::Mat PreProcessImageData(cv::Mat input) {
    cv::Mat imgFloatTmp, imgResized256, imgResized224;
    int resizeWidth = 256;
    int resizeHeight = 256;
    float normalizMin = 1.0;
    float normalizMax = 255.0;

    cv::resize(input, imgFloatTmp, cv::Size(resizeWidth, resizeHeight));


    imgFloatTmp.convertTo(imgResized256, CV_32FC3, normalizMin / normalizMax);

    int offsetX = 16; // 偏移量
    int offsetY = 16;
    int cropWidth = 224;
    int cropHeight = 224;

    // 标准化处理.
    float meanR = 0.485;
    float meanG = 0.456;
    float meanB = 0.406;
    float varR = 0.229;
    float varG = 0.224;
    float varB = 0.225;

    cv::Rect roi;
    roi.x = offsetX;
    roi.y = offsetY;
    roi.width = cropWidth;
    roi.height = cropHeight;

    // 最终传入模型的图片大小为 224*224.
    imgResized256(roi).copyTo(imgResized224);

    Scalar mean = Scalar(meanR, meanG, meanB);  // 均值处理
    Scalar var = Scalar(varR, varG, varB);  //
    cv::Mat imgResized1;
    cv::Mat imgResized2;
    Mat imgMean(imgResized224.size(), CV_32FC3, mean);  // imgMean 每个像素通道都是(0.485, 0.456, 0.406)
    Mat imgVar(imgResized224.size(), CV_32FC3, var); // imgVar 每个像素通道都是(0.229, 0.224, 0.225)
    imgResized1 = imgResized224 - imgMean;
    imgResized2 = imgResized1 / imgVar;
    return imgResized2;
}

void ConvertNHWC2NCHW(float *src, float *dst, ImgDims inputDims) {
    int size = inputDims.width * inputDims.height;

    for (int tmpSize = size; tmpSize > 0; tmpSize--) {
        for (int i = 0; i < inputDims.channel; i++) {
            dst[size * i] = src[i];
        }
        src += inputDims.channel;
        dst++;
    }
}

char *CreateLocalModelBuffer(JNIEnv *env, jobject modelBuffer) {
    jbyte *modelAddr = static_cast<jbyte *>(env->GetDirectBufferAddress(modelBuffer));
    int modelLen = static_cast<int>(env->GetDirectBufferCapacity(modelBuffer));
    char *buffer(new char[modelLen]);
    memcpy(buffer, modelAddr, modelLen);
    return buffer;
}

std::string ProcessRunnetResult(std::unordered_map<std::string,
        std::vector<mindspore::tensor::MSTensor *>> msOutputs,
        int runnetRet) {

    // 获取分支.
    // 使用迭代器获取map元素.
    std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>>::iterator iter;
    iter = msOutputs.begin();
    auto brach1_string = iter->first;
    auto branch1_tensor = iter->second;

    int OUTPUTS_LEN = branch1_tensor[0]->ElementsNum();


    MS_PRINT("OUTPUTS_LEN:%d",  OUTPUTS_LEN);

    float *temp_scores = static_cast<float * >(branch1_tensor[0]->MutableData());

    float scores[RET_CATEGORY_SUM];
    for (int i = 0; i < RET_CATEGORY_SUM; ++i) {
        if (temp_scores[i] > 0.5){
            MS_PRINT("MindSpore scores[%d] : [%f]",  i, temp_scores[i]);
        }
        scores[i] = temp_scores[i];
    }


    std::string retStr = "";
    if (runnetRet == 0) {
        for (int i = 0; i < RET_CATEGORY_SUM; ++i) {
            if (scores[i] > 0.3){
                retStr += g_labels_name_map[i];
                retStr += ":";
                std::string score_str = std::to_string(scores[i]);
                retStr += score_str;
                retStr += ";";
            }
        }
    } else {
        MS_PRINT("MindSpore run net failed!");
        for (int i = 0; i < RET_CATEGORY_SUM; ++i) {
            retStr += " :0.0;";
        }
    }

    return retStr;
}

// Java层将模型读成MappedByteBuffer或ByteBuffer的形式来加载模型
extern "C" JNIEXPORT jlong JNICALL
Java_com_huawei_himindsporedemo_gallery_classify_TrackingMobile_loadModel(JNIEnv *env, jobject thiz,
                                                                          jobject assetManager,
                                                                          jobject buffer,
                                                                          jint numThread) {
    if (nullptr == buffer) {
        MS_PRINT("error, buffer is nullptr!");
        return (jlong) nullptr;
    }
    jlong bufferLen = env->GetDirectBufferCapacity(buffer);

    if (0 == bufferLen) {
        MS_PRINT("error, bufferLen is 0!");
        return (jlong) nullptr;
    }

    char *modelBuffer = CreateLocalModelBuffer(env, buffer);
    if (modelBuffer == nullptr) {
        MS_PRINT("modelBuffer create failed!");
        return (jlong) nullptr;
    }
    AAssetManager *aAssetManager = AAssetManager_fromJava(env, assetManager);
    if (aAssetManager == nullptr) {
        MS_PRINT("AssetManager load failed!");
        return (jboolean) false;
    }

    void **labelEnv = new void *;
    MSNetWork *labelNet = new MSNetWork;
    *labelEnv = labelNet;

    lite::Context *context = new lite::Context;
    context->cpu_bind_mode_ = lite::NO_BIND;
    context->device_ctx_.type = lite::DT_CPU;
    context->thread_num_ = numThread;

    labelNet->CreateSessionMS(modelBuffer, bufferLen, "device label", context);
    delete(context);
    if (labelNet->session == nullptr) {
        MS_PRINT("MindSpore create session failed!.");
        return (jlong) nullptr;
    }

    if (buffer != nullptr) {
        env->DeleteLocalRef(buffer);
    }
    if (assetManager != nullptr) {
        env->DeleteLocalRef(assetManager);
    }

    return (jlong) labelEnv;
}

// 双分支模型前向接口
extern "C" JNIEXPORT jstring JNICALL
Java_com_huawei_himindsporedemo_gallery_classify_TrackingMobile_runNet(JNIEnv *env, jclass type,
                                                                       jlong netEnv,
                                                                       jobject srcBitmap) {

    Mat matImageSrc, matImgPreprocessed;
    BitmapToMat(env, srcBitmap, matImageSrc);
    matImgPreprocessed = PreProcessImageData(matImageSrc);

    int ret = lite::RET_OK; // 标识符.
    ImgDims inputDims;
    inputDims.channel = matImgPreprocessed.channels();
    inputDims.width = matImgPreprocessed.cols;
    inputDims.height = matImgPreprocessed.rows;

    void **labelEnv = reinterpret_cast<void **>(netEnv);
    if (labelEnv == nullptr) {
        MS_PRINT("MindSpore error, labelEnv is a nullptr.");
        ret = lite::RET_ERROR;
    }
    MSNetWork *labelNet = static_cast<MSNetWork *>(*labelEnv);

    auto mSession = labelNet->session;
    if (mSession == nullptr) {
        MS_PRINT("MindSpore error, Session is a nullptr.");
        ret = lite::RET_ERROR;
    }
    MS_PRINT("MindSpore get session.");

    auto msInputs = mSession->GetInputs();
    if (msInputs.size() == 0) {
        MS_PRINT("MindSpore error, msInputs.size() equals 0.");
        ret = lite::RET_ERROR;
    }
    auto inTensor = msInputs.front();

    // copy input Tensor
    float *dataHWC = new float[inputDims.channel * inputDims.width * inputDims.height];

    float *ptrTmp = reinterpret_cast<float *>(matImgPreprocessed.data);
    for (int i = 0; i < inputDims.channel * inputDims.width * inputDims.height; ++i) {
        dataHWC[i] = ptrTmp[i];
    }
    memcpy(inTensor->MutableData(), dataHWC,
           inputDims.channel * inputDims.width * inputDims.height * sizeof(float));
    //  WriteToBin("/data/local/tmp/test.bin",inTensor->MutableData(),inputDims.channel * inputDims.width * inputDims.height*sizeof(float));
    delete[] (dataHWC);
    auto status = mSession->RunGraph();
    if (status != lite::RET_OK) {
        MS_PRINT("MindSpore runnet error.");
        ret = lite::RET_ERROR;
        //return "";
    }

    auto msOutputs = mSession->GetOutputs();
    std::string retStr = ProcessRunnetResult(msOutputs, ret);

    const char *resultChardata = retStr.c_str();
    return (env)->NewStringUTF(resultChardata);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_huawei_himindsporedemo_gallery_classify_TrackingMobile_unloadModel(JNIEnv *env,
                                                                            jclass type,
                                                                            jlong netEnv) {
    MS_PRINT("MindSpore release net.");
    void **labelEnv = reinterpret_cast<void **>(netEnv);
    if (labelEnv == nullptr) {
        MS_PRINT("MindSpore error, labelEnv is a nullptr.");
    }
    MSNetWork *labelNet = static_cast<MSNetWork *>(*labelEnv);

    labelNet->ReleaseNets();

    return (jboolean) true;
}