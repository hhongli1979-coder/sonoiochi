#!/bin/bash

mkdir -p pretrainModel
cd pretrainModel

# download pretrain model file to ./models/
MODEL_BERT_BASE="https://paddlenlp.bj.bcebos.com/models/transformers/bert-base-uncased.pdparams"
# wget --no-check-certificate ${MODEL_CNN}
wget --no-check-certificate ${MODEL_BERT_BASE}