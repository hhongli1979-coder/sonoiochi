base=`git rev-parse --show-toplevel`
MSLITE_ENABLE_TOOLS=on \
MSLITE_ENABLE_TESTCASES=on \
${base}/build.sh $@
mkdir -p trc/tools
cp mindspore/lite/build/tools/converter/converter_lite trc/tools