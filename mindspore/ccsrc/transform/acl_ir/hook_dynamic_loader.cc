/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "hook_dynamic_loader.h"

HookDynamicLoader& HookDynamicLoader::GetInstance() {
    static HookDynamicLoader instance;
    return instance;
}

bool HookDynamicLoader::loadFunction(void* handle, const std::string& functionName) {
    void* func = dlsym(handle, functionName.c_str());
    if (!func) {
        std::cerr << "Could not load function: " << functionName << std::endl;
        return false;
    }
    funcMap_[functionName] = func;
    return true;
}

bool HookDynamicLoader::LoadLibrary() {
    const char* libPath = std::getenv("Hook_TOOL_PATH");
    if (!libPath) {
        std::cerr << "Hook_TOOL_PATH is not set!" << std::endl;
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (handle_) {
        std::cerr << "Hook library already loaded!" << std::endl;
        return false;
    }
    handle_ = dlopen(libPath, RTLD_LAZY | RTLD_LOCAL);
    if (!handle_) {
        std::cerr << "Failed to load Hook library" << std::endl;
        return false;
    }

    for (const std::string& functionName : functionList_) {
        if (!loadFunction(handle_, functionName)) {
            std::cerr << "Failed to load so function" << std::endl;
            dlclose(handle_);
            return false;
        }
    }
    return true;
}

bool HookDynamicLoader::UnloadLibrary() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!handle_) {
        std::cerr << "Hook library hasn't been loaded" << std::endl;
        return false;
    }
    dlclose(handle_);
    handle_ = nullptr;
    funcMap_.clear();
    return true;
}

void* HookDynamicLoader::GetHooker(std::string funcName) {
    auto iter = funcMap_.find(funcName);
    if (iter == funcMap_.end()) {
        return nullptr;
    }
    return iter->second;
}