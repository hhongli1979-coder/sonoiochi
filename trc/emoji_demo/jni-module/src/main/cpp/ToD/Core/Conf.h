/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_CONF_H_
#define TOD_CORE_CONF_H_

#include <jni.h>

#include <list>
#include <memory>
#include <string>

class Conf {
public:
    static Conf& GetInstance()
    {
        static Conf instance;
        return instance;
    }

    void SetJnienv(const JNIEnv* jnienv);

    void SetInternalStoragePath(const std::string& internalStoragePath);

    void SetMaxThreads(int maxThreads);

    void SetSchemaContent(const std::string& schemaContent);

    void SetFaceMatchingDefaultThreshold(float faceMatchingDefaultThreshold);

    void SetMaximumImageSize(int maximumImageSize);

    const std::string& GetInternalStoragePath() const;

    int GetMaxThreads() const;

    const std::string& GetSchemaContent() const;

    float GetFaceMatchingDefaultThreshold() const;

    int GetMaximumImageSize() const;

    void SetAffinity(int affinity);
    void SetCpu(int cpu);
    void SetModelDir(const std::string &modelDir);
    void SetModelInputDir(const std::string &modelInputDir);
    void SetModelOutputDir(const std::string &modelOutputDir);
    void SetMindDataJsonDir(const std::string &mindDataJsonDir);
    void SetMindDataSchemaFile(const std::string &mindDataSchemaFile);
    int GetAffinity() const;
    int GetCpu() const;
    const std::string &GetModelDir() const;
    const std::string &GetModelInputDir() const;
    const std::string &GetModelOutputDir() const;
    const std::string &GetMindDataJsonDir() const;
    const std::string &GetMindDataSchemaFile() const;

private:
    Conf() = default;
    ~Conf() = default;
    Conf(const Conf&) = delete;
    Conf operator&(const Conf&) const = delete;
    const JNIEnv* jniEnv;
    std::string internalStoragePath;
    int maxThreads;
    std::string schemaContent;
    float faceMatchingDefaultThreshold;
    int maximumImageSize;
    int affinity;
    int cpu;
    std::string modelDir;
    std::string modelInputDir;
    std::string modelOutputDir;
    std::string mindDataJsonDir;
    std::string MindDataSchemaFile;
};

#endif  // TOD_CORE_CONF_H_
