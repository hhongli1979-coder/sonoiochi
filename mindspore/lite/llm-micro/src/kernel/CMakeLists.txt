# float32 kernel
file(GLOB KERNEL_SRC
)

add_library(kernel-obj OBJECT ${KERNEL_SRC})
target_include_directories(kernel-obj PUBLIC ${CMAKE_CURRENT_LIST_DIR})


# Build fp16 kernel. This in only available on Android-arm or Linux-aarch64!
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    file(GLOB FP16_SRC *_fp16.c)
    add_library(fp16-kernel-obj OBJECT  ${FP16_SRC} ${FP16_KERNEL_ASSEMBLY_SRC})
endif()
