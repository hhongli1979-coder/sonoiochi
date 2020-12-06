#!/bin/bash

display_usage() {
	echo -e "\nUsage: prepare_and_run.sh dataset_path [mindspore_docker] [release.tar.gz]\n"
	}

TARGET="arm64"

if [ -n "$1" ]; then
  MNIST_DATA_PATH=$1
else
  echo "MNIST Dataset directory path was not provided"
  display_usage
  exit 0
fi

if [ -n "$2" ]; then
  DOCKER=$2
else
  DOCKER=""
  #echo "MindSpore docker was not provided"
  #display_usage
  #exit 0
fi

if [ -n "$3" ]; then
  TARBALL=$3
else 
  file=$(ls ../../../../output/mindspore-lite-*-runtime-${TARGET}-cpu-train.tar.gz)
  if [ -f ${file} ]; then
    TARBALL=${file}
  else
    echo "release.tar.gz was not found"
    display_usage
    exit 0
  fi
fi


# Prepare the model
cd model/ || exit 1
rm -f *.ms
./prepare_model.sh $DOCKER 
cd ../

# Copy the .ms model to the package folder
rm -rf package
mkdir -p package/model
cp model/*.ms package/model

# Copy the running script to the package
cp scripts/train.sh package/
cp scripts/eval.sh package/

# Copy the shared MindSpore ToD library
tar -xzf ${TARBALL} --wildcards --no-anchored libmindspore-lite.so
tar -xzf ${TARBALL} --wildcards --no-anchored include
mv mindspore-*/lib package/
rm -rf msl
mkdir msl
mv mindspore-*/* msl/
rm -rf mindspore-*

# Copy the dataset to the package
cp -r ${MNIST_DATA_PATH} package/dataset

# Compile program
make TARGET=arm64
 
# Copy the executable to the package
mv bin package/

# Push the folder to the device
adb push package /data/local/tmp/

echo "========Training on Device====="
adb shell "cd /data/local/tmp/package && /system/bin/sh train.sh"

echo
echo "===Evaluating trained Model====="
adb shell "cd /data/local/tmp/package && /system/bin/sh eval.sh"
echo


