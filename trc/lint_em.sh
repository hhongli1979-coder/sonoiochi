#!/bin/bash
MYDIR=$(pwd)/..
pushd ../mindspore/lite/test/ut/src/runtime/kernel/arm
cpplint --linelength=120 ${MYDIR}/mindspore/lite/src/train/*
cpplint --linelength=120 ${MYDIR}/mindspore/lite/src/runtime/kernel/arm/fp32_grad/*
cpplint --linelength=120 ${MYDIR}/mindspore/lite/test/ut/src/runtime/kernel/arm/fp32_grad/*
popd
