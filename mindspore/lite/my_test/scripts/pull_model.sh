#!/usr/bin/env bash

model_name=ssd.pb
ssh test@114.116.222.215
ssh test@59.36.11.52
ssh jenkins@8.92.9.32
scp jenkins@8.92.9.32:/home/workspace/mindspore_dataset/mslite/models/hiai/ssd.pb ./
scp jenkins@8.92.9.32:/home/workspace/mindspore_dataset/mslite/models/hiai/input_output/input/ssd.pb.ms.bin ./
scp jenkins@8.92.9.32:/home/workspace/mindspore_dataset/mslite/models/hiai/input_output/output/ssd.pb.ms.out ./
scp test@59.36.11.52:/home/test/hgq/ssd.pb ./
scp test@59.36.11.52:/home/test/hgq/ssd.pb.ms.bin ./
scp test@59.36.11.52:/home/test/hgq/ssd.pb.ms.out ./
scp test@114.116.222.215:/home/test/hgq/ssd.pb ./
scp test@114.116.222.215:/home/test/hgq/ssd.pb.ms.bin ./
scp test@114.116.222.215:/home/test/hgq/ssd.pb.ms.out ./

detect-deeper-halfdeeper-mbv1-shortcut-400-400_nopostprocess_simplified.fp16