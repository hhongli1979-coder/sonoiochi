#!/bin/bash
sudo apt-get install zip unzip

# data paths
MAIN_PATH=$(pwd)
OUT_PATH=$MAIN_PATH/data/SST
URL_PATH=https://nlp.stanford.edu/sentiment/trainDevTestTrees_PTB.zip

# wordvector paths
GLOVE_PATH=$MAIN_PATH/data/glove.42B
URL_GLOVE=https://nlp.stanford.edu/data/glove.42B.300d.zip

# download SST
if [ ! -d $OUT_PATH ]; then
    if [ ! -f $OUT_PATH/trainDevTestTrees_PTB.zip ]; then
        wget -c "${URL_PATH}" -P $OUT_PATH --no-check-certificate
    fi
    unzip $OUT_PATH/*trainDevTestTrees_PTB.zip* -d $OUT_PATH
    rm $OUT_PATH/*trainDevTestTrees_PTB.zip*
fi

# download wordvector
if [ ! -d $GLOVE_PATH ]; then
    if [ ! -f $GLOVE_PATH/glove.42B.300d.zip ]; then
        wget -c "${URL_GLOVE}" -P $GLOVE_PATH --no-check-certificate
    fi
    unzip $GLOVE_PATH/*glove.42B.300d.zip* -d $GLOVE_PATH
    rm $GLOVE_PATH/*glove.42B.300d.zip* 
fi

python process_data.py
