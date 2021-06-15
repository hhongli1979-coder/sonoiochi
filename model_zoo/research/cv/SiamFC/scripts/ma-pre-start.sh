#!/bin/bash
wget https://github.com/opencv/opencv/archive/3.4.5.zip
unzip 3.4.5.zip
cd opencv-3.4.5
mkdir build
cd build
cmake -D CMAKE_BUILD_TYPE=Release -D CMAKE_INSTALL_PREFIX=/usr/local ..
make
make install
pip install opencv-python
pip install numpy
pip install lmdb
pip install tqdm
