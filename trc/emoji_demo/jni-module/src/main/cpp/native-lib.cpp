/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include <dlfcn.h>
#include <jni.h>
#include <unistd.h>

#include <list>
#include <sstream>
#include <string>

#include "Algorithms/Embeddings.h"
#include "Algorithms/FaceDetection.h"
#include "Algorithms/FaceEmbedding.h"
#include "Algorithms/FewShotPredefinedCategories.h"
#include "Core/CategoryHelper.h"
#include "Core/Common.h"
#include "Core/ImageItem.h"
#include "Core/ToDAPI.h"

namespace {
    ToDAPI* g_todAPI;
    bool g_resetIsRunning;
    bool g_executeIsRunning;
    bool g_initIsRunning;
} // namespace

struct JavaObjects {
    JNIEnv *env;
    jclass listClass;
    jmethodID listGet;
    jmethodID listSize;
    jclass hashMapClass;
    jmethodID hashMapInit;
    jmethodID hashMapPut;
    jmethodID hashMapGet;
    jmethodID hashMapContainsKey;
    jclass javaVectorClass;
    jmethodID javaVectorConstructor;
    jmethodID addToVectorMethodID;
    jclass javaTodResultClass;
    jclass javaLabelDistanceClass;
    jmethodID javaLabelDistanceConstructor;
    jclass javaFaceInfoClass;
    jmethodID javaFaceInfoConstructor;
    jclass javaFloatClass;
    jmethodID floatConstructorID;
};

static void ParseGeneral(const JNIEnv *env, const rapidjson::Document &document);

static void ParseChains(const rapidjson::Document &document);

static void DefineJavaObjects(JNIEnv *env, struct JavaObjects *javaObjects);

static void ParseExecuteResults(const JavaObjects &javaobjects, jobject hashMapObj,
    const std::string &chainName, const std::vector<ToDResults *> &todResults);

static void InitFilenamesInMap(const JavaObjects &javaobjects, jobject hashMapObj,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> &fileToLabelsResults);

static void ParseEventChainResults(const JavaObjects &javaobjects, jobject hashMapObj,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> &fileToLabelsResults,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>>::iterator &fileToLabelIterator);

static void ParseFaceChainResults(const JavaObjects &javaobjects, jobject hashMapObj,
    std::map<std::string, std::list<std::unique_ptr<ImageItem>>>  &faceDetectionResults,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> &fileToLabelsResults,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>>::iterator &fileToLabelIterator);

static void ParseLabelDistance(const JavaObjects &javaobjects, jobject faceInfoObj,
    const std::tuple<std::string, std::string, float> &tuple);

static void ParseFaceInfo(const JavaObjects &javaobjects,
    std::map<std::string, std::list<std::unique_ptr<ImageItem>>> &faceDetectionResults,
    const std::string &filename, int j, jobject faceInfoObj);

void DeleteToDResultAllocation(std::vector<ToDResults *> &todResults);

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

extern "C" JNIEXPORT jboolean JNICALL Java_com_huawei_tod_TodJniAdapter_init(JNIEnv* env, jobject thiz, jobject conf)
{
    if (g_resetIsRunning) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "Attention: Reset is running, please wait till finish");
        return false;
    }

    g_initIsRunning = true;

    jclass jsonClass = env->FindClass("org/json/JSONObject");
    jmethodID methodToString = env->GetMethodID(jsonClass, "toString", "()Ljava/lang/String;");
    std::string jsonStr = Jstring2string(env, (jstring)(env->CallObjectMethod(conf, methodToString)));
    std::replace(jsonStr.begin(), jsonStr.end(), '\/', '/');
    rapidjson::Document document;
    document.Parse(jsonStr.c_str());

    if (g_todAPI == nullptr) {
        ParseGeneral(env, document);

        // Create TOD API
        g_todAPI = new ToDAPI();
        g_todAPI->Init();

        ParseChains(document);
    }

    g_initIsRunning = false;

    return true;
}

void ParseChains(const rapidjson::Document &document)
{
    const rapidjson::Value& chainJson = document["Chains"];
    for (rapidjson::SizeType i = 0; i < chainJson.Size(); i++) {
        for (rapidjson::Value::ConstMemberIterator itr2 = chainJson[i].MemberBegin();
             itr2 != chainJson[i].MemberEnd(); ++itr2) {
            std::string chainName = itr2->name.GetString();
            g_todAPI->CreateChain(chainName);

            const rapidjson::Value& item = itr2->value;
            for (rapidjson::SizeType j = 0; j < item.Size(); j++) {
                auto todConf = std::make_unique<ToDConf>();
                if (todConf == nullptr) {
                    __android_log_print(ANDROID_LOG_ERROR, TAG, "ParseChains - Failed to create todConf, return");
                    return;
                }
                auto& params = todConf->params;
                params["HasInference"] =
                    std::make_unique<ToDGenericValue<bool>>(item[j]["HasInference"].GetBool());
                params["HasTrain"] = std::make_unique<ToDGenericValue<bool>>(item[j]["HasTrain"].GetBool());
                params["HasCalc"] = std::make_unique<ToDGenericValue<bool>>(item[j]["HasCalc"].GetBool());
                params["chainDataPath"] =
                    std::make_unique<ToDGenericValue<std::string>>(item[j]["chainDataPath"].GetString());

                if (item[j].HasMember("CategoriesMappingPath")) {
                    params["categoriesMappingPath"] = std::make_unique<ToDGenericValue<std::string>>(
                        item[j]["CategoriesMappingPath"].GetString());
                }

                if (item[j].HasMember("Model")) {
                    params["modelPath"] =
                        std::make_unique<ToDGenericValue<std::string>>(item[j]["Model"].GetString());
                }

                if (item[j].HasMember("ModelOutputTensorNames")) {
                    params["modelOutputTensorNames"] = std::make_unique<ToDGenericValue<std::string>>(
                        item[j]["ModelOutputTensorNames"].GetString());
                }

                // ToD Chain creation
                g_todAPI->CreateChain(chainName);
                std::string todAlgoName = item[j]["Name"].GetString();

                std::unique_ptr<ToDAlgorithm> todAlgorithm = ToDAlgorithm::Factory(todAlgoName, todConf.release());
                g_todAPI->AddTodAlgorithm(chainName, todAlgorithm);
            }
        }
    }
}

void ParseGeneral(const JNIEnv *env, const rapidjson::Document &document)
{
    Conf::GetInstance().SetMaxThreads(document["General"]["MaxThreads"].GetInt());
    Conf::GetInstance().SetInternalStoragePath(document["General"]["InternalStoragePath"].GetString());
    Conf::GetInstance().SetFaceMatchingDefaultThreshold(
        document["General"]["FaceMatchingDefaultThreshold"].GetFloat());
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

    Conf::GetInstance().SetMaximumImageSize(document["General"]["MaximumImageSize"].GetInt());
}

extern "C" JNIEXPORT void JNICALL Java_com_huawei_tod_TodJniAdapter_buildCategory(JNIEnv* env, jobject thiz,
                                                                                  jstring categoryFilePath,
                                                                                  jfloat threshold, jstring label,
                                                                                  jstring folder)
{
    std::string chainName = "EventCategoryChain";

    std::vector<ToDResults *> todResults =
        g_todAPI->Execute(chainName, Jstring2string(env, folder), "");

    auto condition = std::find_if(
            todResults.begin(), todResults.end(),
            [](const auto& x) { return x->modelOutputKey == "EmbeddingsResults"; });

    std::vector<std::string> fileNames;
    if (condition != todResults.end()) {
        auto &chainResults = (*condition)->params;
        typedef std::map<std::string, float*> stringToFloatMap;  // must define this typedef since GenericValue does
        auto fileToEmbedding = GENERIC_VAL(chainResults["EmbeddingsResults"], stringToFloatMap);
        std::vector<std::string> fileNames;
        auto it = fileToEmbedding.begin();
        while (it != fileToEmbedding.end()) {
            fileNames.push_back(it->first);
            it++;
        }
    }

    DeleteToDResultAllocation(todResults);

    std::vector<float> sumEmbeddings =
        FewShotLearning::SumEmbeddings(Conf::GetInstance().GetInternalStoragePath() + "/Events", fileNames);
    std::stringstream sum;
    for (int j = 0; j < sumEmbeddings.size(); j++) {
        sum << sumEmbeddings[j];
        sum << (j < sumEmbeddings.size() - 1 ? "," : "");
    }
    
    std::map<std::string, std::unique_ptr<ValueBase>> categoryParams;
    categoryParams["categoryFilePath"] = std::make_unique<ToDGenericValue<std::string>>(
            Jstring2string(env, categoryFilePath));
    categoryParams["sumEmbeddings"] = std::make_unique<ToDGenericValue<std::string>>(sum.str());
    categoryParams["numberOfFiles"] = std::make_unique<ToDGenericValue<int>>(fileNames.size());
    categoryParams["threshold"] = std::make_unique<ToDGenericValue<float>>(threshold);
    categoryParams["label"] = std::make_unique<ToDGenericValue<std::string>>(Jstring2string(env, label));
    FileHelper::GetInstance().AddCategory(categoryParams);
}

void DefineJavaObjects(JNIEnv *env, struct JavaObjects *javaObjects)
{
    javaObjects->env = env;
    javaObjects->listClass = env->FindClass("java/util/List");
    javaObjects->listGet = env->GetMethodID(javaObjects->listClass, "get", "(I)Ljava/lang/Object;");
    javaObjects->listSize = env->GetMethodID(javaObjects->listClass, "size", "()I");
    javaObjects->hashMapClass = env->FindClass("java/util/HashMap");
    javaObjects->hashMapInit = env->GetMethodID(javaObjects->hashMapClass, "<init>", "()V");
    javaObjects->hashMapPut = env->GetMethodID(javaObjects->hashMapClass, "put",
        "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    javaObjects->hashMapGet = env->GetMethodID(javaObjects->hashMapClass, "get",
        "(Ljava/lang/Object;)Ljava/lang/Object;");
    javaObjects->hashMapContainsKey = env->GetMethodID(javaObjects->hashMapClass,
        "containsKey", "(Ljava/lang/Object;)Z");
    javaObjects->javaVectorClass = env->FindClass("java/util/Vector");
    javaObjects->javaVectorConstructor = env->GetMethodID(javaObjects->javaVectorClass, "<init>", "()V");
    javaObjects->addToVectorMethodID = env->GetMethodID(javaObjects->javaVectorClass, "add", "(Ljava/lang/Object;)Z");
    javaObjects->javaTodResultClass = env->FindClass("com/huawei/tod/MsTodResult");
    javaObjects->javaLabelDistanceClass = env->FindClass("com/huawei/tod/LabelDistance");
    javaObjects->javaLabelDistanceConstructor = env->GetMethodID(javaObjects->javaLabelDistanceClass, "<init>", "()V");
    javaObjects->javaFaceInfoClass = env->FindClass("com/huawei/tod/FaceInfo");
    javaObjects->javaFaceInfoConstructor = env->GetMethodID(javaObjects->javaFaceInfoClass, "<init>", "()V");
    javaObjects->javaFloatClass = env->FindClass("java/lang/Float");
    javaObjects->floatConstructorID = env->GetMethodID(javaObjects->javaFloatClass, "<init>", "(F)V");
}

extern "C" JNIEXPORT jobject JNICALL Java_com_huawei_tod_TodJniAdapter_execute(JNIEnv* env, jobject thiz,
                                                                               jobject chain_names, jstring folder,
                                                                               jstring filename)
{
    g_executeIsRunning = true;

    struct JavaObjects javaobjects;
    DefineJavaObjects(env, &javaobjects);

    int length = static_cast<int>(env->CallIntMethod(chain_names, javaobjects.listSize));
    jobject hashMapObj = env->NewObject(javaobjects.hashMapClass, javaobjects.hashMapInit);

    if (g_preemptiveModeFlag) {
        g_executeIsRunning = false;
        return hashMapObj;
    }

    for (int i = 0; i < length; ++i) {
        std::string chainName = env->GetStringUTFChars(static_cast<jstring>(env->CallObjectMethod(
                chain_names, javaobjects.listGet, i)), nullptr);

        __android_log_print(ANDROID_LOG_DEBUG, TAG, "### Start running: %s %d/%d", chainName.c_str(), i + 1, length);

        if (g_resetIsRunning) {
            break;
        }

        std::vector<ToDResults *> todResults =
            g_todAPI->Execute(chainName, Jstring2string(env, folder), Jstring2string(env, filename));

        if (!g_resetIsRunning) {
            ParseExecuteResults(javaobjects, hashMapObj, chainName, todResults);
            DeleteToDResultAllocation(todResults);
        } else {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "ATTENTION: RESET MODE IS RUNNING !!!");
            DeleteToDResultAllocation(todResults);
            break;
        }
    }

    g_executeIsRunning = false;

    return hashMapObj;
}

void DeleteToDResultAllocation(std::vector<ToDResults *> &todResults)
{
    for (auto p : todResults) {
        if (nullptr != p) {
            delete p;
        }
    }
    todResults.clear();
}

void ParseExecuteResults(const JavaObjects &javaobjects, jobject hashMapObj,
    const std::string &chainName, const std::vector<ToDResults *> &todResults)
{
    JNIEnv *env = javaobjects.env;
    typedef std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>>
        fewShotPredefinedCategoriesMap;
    fewShotPredefinedCategoriesMap fileToLabelsResults;

    if (chainName == "EventDetectionChain" || chainName == "FaceRecognitionChain") {
        auto condition = std::find_if(todResults.begin(), todResults.end(),
            [](const auto &x) { return x->modelOutputKey == "FewShotPredefinedCategoriesResults"; });

        if (condition != todResults.end()) {
            auto &chainResults = (*condition)->params;
            fileToLabelsResults =
                    GENERIC_VAL(chainResults["FewShotPredefinedCategoriesResults"],
                                fewShotPredefinedCategoriesMap);
        }

        // Prepare the results for Java - insert tod result instance per filename
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>>::iterator fileToLabelIterator;
        InitFilenamesInMap(javaobjects, hashMapObj, fileToLabelsResults);

        if (chainName == "EventDetectionChain") {
            ParseEventChainResults(javaobjects, hashMapObj, fileToLabelsResults,
                                   fileToLabelIterator);
        } else if (chainName == "FaceRecognitionChain") {
            auto condition = std::find_if(todResults.begin(), todResults.end(),
                                          [](const auto &x) { return x->modelOutputKey == "FaceDetectionResults"; });
            if (condition != todResults.end()) {
                ParseFaceChainResults(javaobjects, hashMapObj, (*condition)->modelOutput,
                                      fileToLabelsResults, fileToLabelIterator);
            }
        }
    }
}

void ParseFaceChainResults(const JavaObjects &javaobjects, jobject hashMapObj,
    std::map<std::string, std::list<std::unique_ptr<ImageItem>>>  &faceDetectionResults,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> &fileToLabelsResults,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>>::iterator &fileToLabelIterator)
{
    JNIEnv *env = javaobjects.env;
    fileToLabelIterator = fileToLabelsResults.begin();
    while (fileToLabelIterator != fileToLabelsResults.end()) {
        std::string filename = fileToLabelIterator->first;
        jobject vectorObj = env->NewObject(javaobjects.javaVectorClass, javaobjects.javaVectorConstructor);
        for (int j = 0; j < fileToLabelsResults[filename].size(); j++) {
            jobject faceInfoObj = env->NewObject(javaobjects.javaFaceInfoClass, javaobjects.javaFaceInfoConstructor);

            auto tuple = fileToLabelsResults[filename].at(j);
            ParseLabelDistance(javaobjects, faceInfoObj, tuple);

            if (!faceDetectionResults[filename].empty()) {
                ParseFaceInfo(javaobjects, faceDetectionResults, filename, j, faceInfoObj);
            }

            env->CallBooleanMethod(vectorObj, javaobjects.addToVectorMethodID, faceInfoObj);
        }

        jobject javaTodResultObject =
            env->CallObjectMethod(hashMapObj, javaobjects.hashMapGet, env->NewStringUTF(filename.c_str()));
        env->CallVoidMethod(javaTodResultObject,
                            env->GetMethodID(javaobjects.javaTodResultClass, "setFileName", "(Ljava/lang/String;)V"),
                            env->NewStringUTF(fileToLabelIterator->first.c_str()));
        env->CallVoidMethod(javaTodResultObject,
                            env->GetMethodID(javaobjects.javaTodResultClass, "setFaceInfo", "(Ljava/util/Vector;)V"),
                            vectorObj);
        fileToLabelIterator++;
    }
}

void ParseFaceInfo(const JavaObjects &javaobjects,
                   std::map<std::string, std::list<std::unique_ptr<ImageItem>>> &faceDetectionResults,
                   const std::string &filename, int j, jobject faceInfoObj)
{
    JNIEnv *env = javaobjects.env;
    auto fdResult = std::next(faceDetectionResults[filename].begin(), j);

    const std::vector<float> bb = (*fdResult)->GetBoundingBox();
    jobject bbVectorObj = env->NewObject(javaobjects.javaVectorClass, javaobjects.javaVectorConstructor);
    for (auto value : bb) {
        jobject floatValue = env->NewObject(javaobjects.javaFloatClass, javaobjects.floatConstructorID, value);
        env->CallBooleanMethod(bbVectorObj, javaobjects.addToVectorMethodID, floatValue);
    }
    env->CallVoidMethod(
        faceInfoObj,
        env->GetMethodID(javaobjects.javaFaceInfoClass, "setBoundingBox", "(Ljava/util/Vector;)V"),
        bbVectorObj);

    const std::vector<float> landmarks = (*fdResult)->GetLandmark();
    jobject landmarkVectorObj = env->NewObject(javaobjects.javaVectorClass, javaobjects.javaVectorConstructor);
    for (auto value : landmarks) {
        jobject floatValue = env->NewObject(javaobjects.javaFloatClass, javaobjects.floatConstructorID, value);
        env->CallBooleanMethod(landmarkVectorObj, javaobjects.addToVectorMethodID, floatValue);
    }
    env->CallVoidMethod(
        faceInfoObj,
        env->GetMethodID(javaobjects.javaFaceInfoClass, "setLandmark", "(Ljava/util/Vector;)V"),
        landmarkVectorObj);

    float confidence = (*fdResult)->GetConfidence();
    env->CallVoidMethod(
        faceInfoObj, env->GetMethodID(javaobjects.javaFaceInfoClass, "setConfidence", "(F)V"), confidence);

    float qualityValue = (*fdResult)->GetQuality();
    env->CallVoidMethod(faceInfoObj, env->GetMethodID(javaobjects.javaFaceInfoClass, "setQuality", "(F)V"),
                        qualityValue);
}

void ParseLabelDistance(const JavaObjects &javaobjects, jobject faceInfoObj,
                        const std::tuple<std::string, std::string, float> &tuple)
{
    JNIEnv *env = javaobjects.env;
    jobject labelDistanceObj = env->NewObject(javaobjects.javaLabelDistanceClass,
        javaobjects.javaLabelDistanceConstructor);
    env->CallVoidMethod(
        labelDistanceObj,
        env->GetMethodID(javaobjects.javaLabelDistanceClass, "setPreviousLabel", "(Ljava/lang/String;)V"),
        env->NewStringUTF(std::get<0>(tuple).c_str()));
    env->CallVoidMethod(
        labelDistanceObj,
        env->GetMethodID(javaobjects.javaLabelDistanceClass, "setLabel", "(Ljava/lang/String;)V"),
        env->NewStringUTF(std::get<1>(tuple).c_str()));
    float dist = std::get<2>(tuple);  // 2 is the index of dist in tuple
    env->CallVoidMethod(labelDistanceObj,
                        env->GetMethodID(javaobjects.javaLabelDistanceClass, "setDistance", "(F)V"), dist);
    env->CallVoidMethod(faceInfoObj,
                        env->GetMethodID(javaobjects.javaFaceInfoClass, "setLabelDistance",
                                         "(Lcom/huawei/tod/LabelDistance;)V"),
                        labelDistanceObj);
}

void ParseEventChainResults(const JavaObjects &javaobjects, jobject hashMapObj,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> &fileToLabelsResults,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>>::iterator &fileToLabelIterator)
{
    JNIEnv *env = javaobjects.env;
    fileToLabelIterator = fileToLabelsResults.begin();
    while (fileToLabelIterator != fileToLabelsResults.end()) {
        jobject vectorObj = env->NewObject(javaobjects.javaVectorClass, javaobjects.javaVectorConstructor);
        for (auto tuple : fileToLabelIterator->second) {
            jobject labelDistanceObj = env->NewObject(javaobjects.javaLabelDistanceClass,
                javaobjects.javaLabelDistanceConstructor);
            env->CallVoidMethod(
                labelDistanceObj,
                env->GetMethodID(javaobjects.javaLabelDistanceClass, "setPreviousLabel", "(Ljava/lang/String;)V"),
                env->NewStringUTF(std::get<0>(tuple).c_str()));
            env->CallVoidMethod(
                labelDistanceObj,
                env->GetMethodID(javaobjects.javaLabelDistanceClass, "setLabel", "(Ljava/lang/String;)V"),
                env->NewStringUTF(std::get<1>(tuple).c_str()));
            float dist = std::get<2>(tuple);  // 2 is the index of dist in tuple
            env->CallVoidMethod(labelDistanceObj,
                                env->GetMethodID(javaobjects.javaLabelDistanceClass, "setDistance", "(F)V"), dist);
            env->CallBooleanMethod(vectorObj, javaobjects.addToVectorMethodID, labelDistanceObj);
        }

        jobject javaTodResultObject = env->CallObjectMethod(
            hashMapObj, javaobjects.hashMapGet, env->NewStringUTF(fileToLabelIterator->first.c_str()));
        env->CallVoidMethod(javaTodResultObject,
                            env->GetMethodID(javaobjects.javaTodResultClass, "setFileName", "(Ljava/lang/String;)V"),
                            env->NewStringUTF(fileToLabelIterator->first.c_str()));
        env->CallVoidMethod(javaTodResultObject,
                            env->GetMethodID(javaobjects.javaTodResultClass, "setCategories", "(Ljava/util/Vector;)V"),
                            vectorObj);
        fileToLabelIterator++;
    }
}

void InitFilenamesInMap(const JavaObjects &javaobjects, jobject hashMapObj,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> &fileToLabelsResults)
{
    JNIEnv *env = javaobjects.env;
    auto fileToLabelIterator = fileToLabelsResults.begin();
    while (fileToLabelIterator != fileToLabelsResults.end()) {
        jobject javaTodResultObject;
        jboolean hasKey = env->CallBooleanMethod(hashMapObj, javaobjects.hashMapContainsKey,
                                                 env->NewStringUTF(fileToLabelIterator->first.c_str()));
        if (!hasKey) {
            javaTodResultObject = env->NewObject(javaobjects.javaTodResultClass,
                (*env).GetMethodID(javaobjects.javaTodResultClass, "<init>", "()V"));
            env->CallObjectMethod(hashMapObj, javaobjects.hashMapPut,
                env->NewStringUTF(fileToLabelIterator->first.c_str()), javaTodResultObject);
        }
        fileToLabelIterator++;
    }
}

extern "C" JNIEXPORT jboolean JNICALL Java_com_huawei_tod_TodJniAdapter_reset(JNIEnv* env, jobject thiz)
{
    if (g_resetIsRunning) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "Attention: Reset is already running");
        return false;
    }

    __android_log_print(ANDROID_LOG_DEBUG, TAG, "====== Reset STARTED");
    g_resetIsRunning = true;
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "====== Preemptive STARTED");
    g_preemptiveModeFlag = true;  // starting to exit running loops
    do {
        usleep(1);
    } while (g_preemptiveModeFlag && (g_executeIsRunning || g_initIsRunning));

    g_preemptiveModeFlag = false;
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "====== Preemptive DONE");
    bool retVal = g_todAPI->Reset();
    delete g_todAPI;
    g_todAPI = nullptr;
    g_resetIsRunning = false;
    g_initIsRunning = false;
    g_executeIsRunning = false;
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "====== Reset FINISHED");
    return retVal;
}

extern "C" JNIEXPORT jboolean JNICALL Java_com_huawei_tod_TodJniAdapter_isResetModeRunning(JNIEnv* env, jobject thiz)
{
    return g_resetIsRunning;
}
