#!/bin/bash

src_folder_path=$1  # source text folder path.

echo "SRC: $src_folder_path"

cd $src_folder_path
cat *.txt | subword-nmt learn-bpe -s 46000 -o all.bpe.codes
