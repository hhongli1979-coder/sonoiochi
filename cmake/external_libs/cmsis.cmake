set(cmsis_pkg_name cmsis)

if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/CMSIS_5/repository/archive/5.7.0.tar.gz")
    set(MD5 "0eaa594b0c62dd72e41ec181c4689842")
else()
    set(REQ_URL "https://github.com/ARM-software/CMSIS_5/archive/5.7.0.tar.gz")
    set(MD5 "0eaa594b0c62dd72e41ec181c4689842")
endif()

mindspore_add_pkg(${cmsis_pkg_name}
        VER 5.7.0
        COPY_TO_BINARY_DIR CMSIS/
        URL ${REQ_URL}
        MD5 ${MD5}
        GEN_CMAKE_CONFIG)

message("micro get ${cmsis_pkg_name} config hash: ${${cmsis_pkg_name}_CONFIG_HASH}")
