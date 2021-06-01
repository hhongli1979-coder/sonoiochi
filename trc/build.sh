base=`git rev-parse --show-toplevel`
MSLITE_ENABLE_TRAIN=on \
MSLITE_ENABLE_TOOLS=on \
MSLITE_ENABLE_TESTCASES=on \
${base}/build.sh $@