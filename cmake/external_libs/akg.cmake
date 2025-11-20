project(akg)

set(REQ_URL "https://gitee.com/mindspore/akg/archive/refs/tags/v2.4.0.tar.gz")
set(SHA256 "fb73b5f7f04bebd3df11708d7b9e32025981420b79bfc2f95abdf67205c07b39")

set(akg_cmake_option -DCMAKE_BUILD_TYPE:STRING=Release)

if(USE_CUDA)
    set(akg_cmake_option -DUSE_CUDA=ON ${akg_cmake_option})
elseif(ENABLE_D)
    set(akg_cmake_option -DENABLE_D=ON ${akg_cmake_option})
endif()

mindspore_add_pkg(akg
        URL ${REQ_URL}
        SHA256 ${SHA256}
        CMAKE_OPTION ${akg_cmake_option}
        )
