set(FFMPEG_FLAGS
        --disable-programs
        --disable-doc
        --disable-debug
        --disable-hwaccels
        #--disable-x86asm
        --disable-static
        --enable-shared
        )

set(REQ_URL "https://ffmpeg.org/releases/ffmpeg-4.4.3.tar.gz")
set(SHA256 "f7ec99140aca68fa5ad706b67f5cebfefd18d7bb91e2ee2a28b837b85991fe38")

if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    message("ffmpeg thirdparty do not support windows currently.")
else()
    mindspore_add_pkg(ffmpeg
            VER 4.4.3
            LIBS avcodec avformat avutil swresample swscale
            URL ${REQ_URL}
            SHA256 ${SHA256}
            CONFIGURE_COMMAND ./configure ${FFMPEG_FLAGS}
            )

    include_directories(${ffmpeg_INC})
    add_library(mindspore::avcodec ALIAS ffmpeg::avcodec)
    add_library(mindspore::avformat ALIAS ffmpeg::avformat)
    add_library(mindspore::avutil ALIAS ffmpeg::avutil)
    add_library(mindspore::swresample ALIAS ffmpeg::swresample)
    add_library(mindspore::swscale ALIAS ffmpeg::swscale)
endif()
