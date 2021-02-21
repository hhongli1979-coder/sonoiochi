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
};

#endif  // TOD_CORE_CONF_H_
