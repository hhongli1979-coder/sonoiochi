base=`git rev-parse --show-toplevel`
ANDROID_NDK=/opt/tools/android-ndk-r21d \
HWHIAI_DDK=/opt/tools/hwhiai-ddk-100.500.010.010 \
MSLITE_ENABLE_TOOLS=on \
MSLITE_ENABLE_TESTCASES=on \
${base}/build.sh $@