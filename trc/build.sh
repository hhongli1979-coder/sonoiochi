base=`git rev-parse --show-toplevel`
ANDROID_NDK=/opt/tools/android-ndk-r21d \
HWHIAI_DDK=/opt/tools/hwhiai-ddk-100.500.010.010 \
MSLITE_ENABLE_TOOLS=on \
MSLITE_ENABLE_TESTCASES=on \
<<<<<<< HEAD
MSLITE_ENABLE_NPU=off \
MSLITE_GPU_BACKEND=off \
=======
MSLITE_ENABLE_NPU=on \
MSLITE_MINDDATA_IMPLEMENT=full \
>>>>>>> expr2
MSLIBS_SERVER=localHost \
${base}/build.sh $@
