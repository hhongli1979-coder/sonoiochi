import random
from numpy.core.fromnumeric import shape
import tensorflow as tf
import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import tensorflow as tf

def fuzz_branch():
    with tf.Session() as sess:
        # set1=tf.constant([['a','b'],['c','d']],dtype=tf.string)
        set1_indices=tf.constant([[0,0]],dtype=tf.int64)
        set1_values=tf.constant([1],dtype=tf.int64)
        # set2_values=tf.constant(['e','f','g','h'],dtype=tf.string)
        set1_shape=tf.constant([3,3],dtype=tf.int64)

        set2_indices=tf.constant([[0,0],[1,1]],dtype=tf.int64)
        set2_values=tf.constant([2,100],dtype=tf.int64)
        # set2_values=tf.constant(['e','f','g','h'],dtype=tf.string)
        set2_shape=tf.constant([3,3],dtype=tf.int64)

        res=tf.compat.v1.raw_ops.SparseSparseMaximum(a_indices=set1_indices,a_values=set1_values,a_shape=set1_shape,b_indices=set2_indices,b_values=set2_values,b_shape=set2_shape)
        data = sess.run(res)
        print(data)

        dtod=P.SparseSparseMaximum()
        # print(dtod=P.SparseSparseMaximum(set1_indices,set1_values,set1_shape,set2_indices,set2_values,set2_shape))
        print(dtod(set1_indices,set1_values,set1_shape,set2_indices,set2_values,set2_shape))


    
    

fuzz_branch()
