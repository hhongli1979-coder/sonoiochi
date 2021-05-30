#!/bin/bash
base=`git rev-parse --show-toplevel`
if [ "$1" = "" ]; then
 filter="*Grad*:*NetworkTest*:*SoftmaxCrossEntropy*"
else
 filter=$1
fi
pushd ${base}/mindspore/lite/test/ut/src/runtime/kernel/arm
valgrind --leak-check=full ${base}/mindspore/lite/build/test/lite-test --gtest_filter=${filter}
popd
