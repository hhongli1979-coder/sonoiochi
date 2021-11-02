import tensorflow as tf
import numpy as np
tf.compat.v1.disable_eager_execution()
aa = np.array([1,2,3])
var = tf.Variable(np.array([1,2,3]),dtype=tf.float32)
mean_square = tf.Variable(np.array([1,2,3]),dtype=tf.float32)
moment = tf.Variable(np.array([1,2,3]),dtype=tf.float32)
grad = tf.constant(np.array([1,2,3]),dtype=tf.float32)

lr = tf.Variable(1.0)
rho = tf.Variable(1.0)
momentum = tf.Variable(1.0)
epsilon = tf.Variable(1.0)
# def apply_rms_prop(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking=False, name=None):
op = tf.raw_ops.ApplyRMSProp(ms=mean_square,var=var ,mom=moment,
                             lr=lr, rho=rho, momentum=momentum,epsilon=epsilon, grad=grad)
# init = tf.compat.v1.global_variables_initializer()
with tf.compat.v1.Session() as sess:
    # sess.run(init)

    out = sess.run(op)