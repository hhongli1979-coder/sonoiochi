/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "Conf.h"

void Conf::SetJnienv(const JNIEnv* jnienv)
{
    this->jniEnv = jnienv;
}

void Conf::SetInternalStoragePath(const std::string& internalStoragePath)
{
    this->internalStoragePath = internalStoragePath;
}

void Conf::SetMaxThreads(int maxThreads)
{
    this->maxThreads = maxThreads;
}

void Conf::SetSchemaContent(const std::string& schemaContent)
{
    this->schemaContent = schemaContent;
}

void Conf::SetFaceMatchingDefaultThreshold(float faceMatchingDefaultThreshold)
{
    this->faceMatchingDefaultThreshold = faceMatchingDefaultThreshold;
}

void Conf::SetMaximumImageSize(int maximumImageSize)
{
    this->maximumImageSize = maximumImageSize;
}

const std::string& Conf::GetInternalStoragePath() const
{
    return internalStoragePath;
}

int Conf::GetMaxThreads() const
{
    return maxThreads;
}

const std::string& Conf::GetSchemaContent() const
{
    return schemaContent;
}

float Conf::GetFaceMatchingDefaultThreshold() const
{
    return faceMatchingDefaultThreshold;
}

int Conf::GetMaximumImageSize() const
{
    return maximumImageSize;
}
