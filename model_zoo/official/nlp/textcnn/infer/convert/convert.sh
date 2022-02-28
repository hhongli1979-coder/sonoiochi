#!/bin/bash
air_name=$1
om_name=$2

if [ -z "${air_name}" ]; then
    echo "please input AIR file name"
    exit 1
fi

if [ -z "${om_name}" ]; then
    echo "please input OM output name"
    exit 1
fi

atc --model=${air_name} \
    --framework=1 \
    --soc_version=Ascend310 \
    --output=${om_name}
