#include <bits/stdc++.h>
#include <mutex>
#include <dlfcn.h>
#include "acl/acl.h"


constexpr std::string kHookBegin = "MS_DbgOnStepBegin";
constexpr std::string kHookEnd = "MS_DbgOnStepEnd";

class HookDynamicLoader {
    public:
        static HookDynamicLoader& GetInstance();

        HookDynamicLoader(const HookDynamicLoader&) = delete;
        HookDynamicLoader& operator=(const HookDynamicLoader&) = delete;

        bool LoadLibrary();
        
        bool UnloadLibrary();

        void* GetHooker(std::string funcName);

    private:
        bool loadFunction(void* handle, const std::string& functionName);
        HookDynamicLoader();
        ~HookDynamicLoader();
        void *handle_;
        std::vector<std::string> functionList_ = {kHookBegin, kHookEnd};
        std::map<std::string, void*> funcMap_;
        std::mutex mutex_;
};
