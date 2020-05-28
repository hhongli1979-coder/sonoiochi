#!/bin/bash

src_folder_path=$1  # source text folder path.

cd $src_folder_path || exit
cat *.txt | subword-nmt learn-bpe -s 46000 -o all.bpe.codes
