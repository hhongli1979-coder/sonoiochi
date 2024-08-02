#include <bits/stdc++.h>
#include <mutex>
#include <dlfcn.h>
#include "acl/acl.h"


class MindStudioDynamicLoader {
    public:
        static MindStudioDynamicLoader& GetInstance();

        MindStudioDynamicLoader(const MindStudioDynamicLoader&) = delete;
        MindStudioDynamicLoader& operator=(const MindStudioDynamicLoader&) = delete;

        bool LoadLibrary();
        
        bool UnloadLibrary();

    private:
        bool loadFunction(void* handle, const std::string& functionName);
        MindStudioDynamicLoader();
        ~MindStudioDynamicLoader();
        void *handle_;
        std::vector<std::string> functionList_ = {"MS_DbgOnStepBegin, MS_DbgOnStepEnd"};
        std::map<std::string, void*> funcMap_;
        std::mutex mutex_;
};

void MS_DbgOnStepBegin(uint32_t device_id, int step_count_num, 
                       std::vector<std::string> all_kernel_names, bool is_kbyk) {
    
}

void MS_DbgOnStepEnd() {
    auto ret = aclmdlFinalizeDump();
    if (ret != ACL_ERROR_NONE) {
        std::cout << "Call aclmdlFinalizeDump failed." << std::endl;
    }
}