set(onednn_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2")
set(onednn_CFLAGS "-D_FORTIFY_SOURCE=2 -O2")
if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    mindspore_add_pkg(onednn
        VER 1.6
        LIBS dnnl mkldnn
        HEAD_ONLY ./include
        RELEASE on
        URL https://gitee.com/mirrors/MKL-DNN/repository/archive/v1.6.tar.gz
        MD5 44da423a3b6848990a907f99a65b26e7
        CMAKE_OPTION -DDNNL_ARCH_OPT_FLAGS='' -DDNNL_BUILD_EXAMPLES=OFF -DDNNL_CPU_RUNTIME=THREADPOOL
        -DDNNL_ENABLE_JIT_PROFILING=ON  -DDNNL_ENABLE_PRIMITIVE_CACHE=OFF -DDNNL_BUILD_TESTS=OFF)
else()
    if(ENABLE_GITEE)
        set(REQ_URL "https://gitee.com/mirrors/MKL-DNN/repository/archive/v1.6.tar.gz")
        set(MD5 "44da423a3b6848990a907f99a65b26e7")
    else()
        set(REQ_URL "https://github.com/oneapi-src/oneDNN/archive/v1.6.tar.gz")
        set(MD5 "7cf251209f774ae6d61489ad7c2c3bea")
    endif()
    mindspore_add_pkg(onednn
        VER 1.6
        LIBS dnnl mkldnn
        URL ${REQ_URL}
        MD5 ${MD5}
        CMAKE_OPTION -DDNNL_ARCH_OPT_FLAGS='' -DDNNL_BUILD_EXAMPLES=OFF -DDNNL_CPU_RUNTIME=THREADPOOL
        -DDNNL_ENABLE_JIT_PROFILING=ON  -DDNNL_ENABLE_PRIMITIVE_CACHE=OFF -DDNNL_BUILD_TESTS=OFF)
endif()

include_directories(${onednn_INC})
add_library(mindspore::dnnl ALIAS onednn::dnnl)
add_library(mindspore::mkldnn ALIAS onednn::mkldnn)