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

int Conf::GetAffinity() const {
    return affinity;
}

int Conf::GetCpu() const {
    return cpu;
}

const std::string &Conf::GetModelDir() const {
    return modelDir;
}

const std::string &Conf::GetModelInputDir() const {
    return modelInputDir;
}

const std::string &Conf::GetModelOutputDir() const {
    return modelOutputDir;
}

const std::string &Conf::GetMindDataJsonDir() const {
    return mindDataJsonDir;
}

const std::string &Conf::GetMindDataSchemaFile() const {
    return MindDataSchemaFile;
}

void Conf::SetAffinity(int affinity) {
    Conf::affinity = affinity;
}

void Conf::SetCpu(int cpu) {
    Conf::cpu = cpu;
}

void Conf::SetModelDir(const std::string &modelDir) {
    Conf::modelDir = modelDir;
}

void Conf::SetModelInputDir(const std::string &modelInputDir) {
    Conf::modelInputDir = modelInputDir;
}

void Conf::SetModelOutputDir(const std::string &modelOutputDir) {
    Conf::modelOutputDir = modelOutputDir;
}

void Conf::SetMindDataJsonDir(const std::string &mindDataJsonDir) {
    Conf::mindDataJsonDir = mindDataJsonDir;
}

void Conf::SetMindDataSchemaFile(const std::string &mindDataSchemaFile) {
    MindDataSchemaFile = mindDataSchemaFile;
}
