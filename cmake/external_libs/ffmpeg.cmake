set(FFMPEG_FLAGS
        --disable-programs
        --disable-doc
        --disable-debug
        --disable-avdevice
        --disable-postproc
        --disable-avfilter
        --disable-network
        --disable-encoders
        --disable-hwaccels
        --disable-muxers
        --disable-bsfs
        --disable-protocols
        --enable-protocol=file
        --enable-protocol=pipe
        --disable-indevs
        --disable-outdevs
        --disable-devices
        --disable-filters
        --disable-bzlib
        --disable-iconv
        --disable-libxcb
        --disable-lzma
        --disable-sdl2
        --disable-xlib
        --disable-zlib)

set(REQ_URL "https://github.com/FFmpeg/FFmpeg/archive/n4.4.1.tar.gz")
set(SHA256 "82b43cc67296bcd01a59ae6b327cdb50121d3a9e35f41a30de1edd71bb4a6666")

if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    message("ffmpeg thirdparty do not support windows currently.")
else()
    mindspore_add_pkg(ffmpeg
            VER 4.4.1
            LIBS avcodec avformat avutil swresample swscale
            URL ${REQ_URL}
            SHA256 ${SHA256}
            CONFIGURE_COMMAND ./configure --disable-static --enable-shared --disable-x86asm ${FFMPEG_FLAGS}
            )

    include_directories(${ffmpeg_INC})
    add_library(mindspore::avcodec ALIAS ffmpeg::avcodec)
    add_library(mindspore::avformat ALIAS ffmpeg::avformat)
    add_library(mindspore::avutil ALIAS ffmpeg::avutil)
    add_library(mindspore::swresample ALIAS ffmpeg::swresample)
    add_library(mindspore::swscale ALIAS ffmpeg::swscale)
endif()
