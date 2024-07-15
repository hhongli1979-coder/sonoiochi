mindspore.mint
===============

<<<<<<< HEAD
Tensors
---------------

Creation Operations
^^^^^^^^^^^^^^^^^^^^
=======
mindpsore.mint provides a large number of functional, nn, optimizer interfaces. The API usages and functions are consistent with the mainstream usage in the industry for easy reference.
The mint interface is currently an experimental interface and performs better than ops in graph mode of O0 and PyNative mode. Currently, the graph sinking mode and CPU/GPU backend are not supported, and it will be gradually improved in the future.

The module import method is as follows:

.. code-block::

    from mindspore import mint

Tensor
---------------

Creation Operations
^^^^^^^^^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.arange
    mindspore.mint.eye
<<<<<<< HEAD
    mindspore.mint.ones_like
    mindspore.mint.zeros_like

Indexing, Slicing, Joining, Mutating Operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
=======
    mindspore.mint.full
    mindspore.mint.ones
    mindspore.mint.ones_like
    mindspore.mint.zeros
    mindspore.mint.zeros_like

Indexing, Slicing, Joining, Mutating Operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.cat
<<<<<<< HEAD
    mindspore.mint.index_select
    mindspore.mint.nonzero
    mindspore.mint.normal
    mindspore.mint.scatter_add
    mindspore.mint.searchsorted
    mindspore.mint.stack
    mindspore.mint.tile
=======
    mindspore.mint.gather
    mindspore.mint.index_select
    mindspore.mint.permute
    mindspore.mint.scatter_add
    mindspore.mint.split
    mindspore.mint.narrow
    mindspore.mint.nonzero
    mindspore.mint.tile
    mindspore.mint.stack
>>>>>>> upstream/br_base
    mindspore.mint.where

Random Sampling
-----------------

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

<<<<<<< HEAD
=======
    mindspore.mint.normal
>>>>>>> upstream/br_base
    mindspore.mint.rand_like
    mindspore.mint.rand

Math Operations
<<<<<<< HEAD
-----------------
=======
------------------
>>>>>>> upstream/br_base

Pointwise Operations
^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.abs
    mindspore.mint.add
<<<<<<< HEAD
    mindspore.mint.arctan2
    mindspore.mint.atan2
    mindspore.mint.ceil
    mindspore.mint.clamp
=======
    mindspore.mint.clamp
    mindspore.mint.atan2
    mindspore.mint.arctan2
    mindspore.mint.acos
    mindspore.mint.arccos
    mindspore.mint.acosh
    mindspore.mint.arccosh
    mindspore.mint.ceil
>>>>>>> upstream/br_base
    mindspore.mint.cos
    mindspore.mint.div
    mindspore.mint.divide
    mindspore.mint.erf
    mindspore.mint.erfinv
    mindspore.mint.exp
    mindspore.mint.floor
    mindspore.mint.log
    mindspore.mint.logical_and
    mindspore.mint.logical_not
    mindspore.mint.logical_or
    mindspore.mint.mul
    mindspore.mint.neg
    mindspore.mint.negative
    mindspore.mint.pow
    mindspore.mint.reciprocal
<<<<<<< HEAD
    mindspore.mint.rsqrt
=======
    mindspore.mint.roll
    mindspore.mint.rsqrt
    mindspore.mint.sigmoid
>>>>>>> upstream/br_base
    mindspore.mint.sin
    mindspore.mint.sqrt
    mindspore.mint.square
    mindspore.mint.sub
    mindspore.mint.tanh

Reduction Operations
^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

<<<<<<< HEAD
    mindspore.mint.all
    mindspore.mint.any
    mindspore.mint.argmax
    mindspore.mint.max
    mindspore.mint.mean
=======
    mindspore.mint.argmax
    mindspore.mint.all
    mindspore.mint.any
    mindspore.mint.max
    mindspore.mint.mean
    mindspore.mint.median
>>>>>>> upstream/br_base
    mindspore.mint.min
    mindspore.mint.prod
    mindspore.mint.sum
    mindspore.mint.unique
<<<<<<< HEAD
    mindspore.mint.cumsum
=======
>>>>>>> upstream/br_base

Comparison Operations
^^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.eq
<<<<<<< HEAD
    mindspore.mint.ne
=======
>>>>>>> upstream/br_base
    mindspore.mint.greater
    mindspore.mint.greater_equal
    mindspore.mint.gt
    mindspore.mint.isclose
    mindspore.mint.isfinite
    mindspore.mint.le
    mindspore.mint.less
    mindspore.mint.less_equal
    mindspore.mint.lt
    mindspore.mint.maximum
    mindspore.mint.minimum
<<<<<<< HEAD
    mindspore.mint.sort
    mindspore.mint.topk
=======
    mindspore.mint.ne
    mindspore.mint.topk
    mindspore.mint.sort
>>>>>>> upstream/br_base

BLAS and LAPACK Operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.bmm
<<<<<<< HEAD
    mindspore.mint.matmul

Other Operations
^^^^^^^^^^^^^^^^^^^^^
=======
    mindspore.mint.inverse
    mindspore.mint.matmul

Other Operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.broadcast_to
<<<<<<< HEAD
    mindspore.mint.flip

mindspore.mint.nn
---------------------

Convolution Layers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
=======
    mindspore.mint.cummax
    mindspore.mint.cummin
    mindspore.mint.cumsum
    mindspore.mint.flip
    mindspore.mint.searchsorted

mindspore.mint.nn
------------------

Convolution Layers
^^^^^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.Fold
    mindspore.mint.nn.Unfold

<<<<<<< HEAD
Loss Functions
^^^^^^^^^^^^^^^^^^^
=======
Non-linear Activations (weighted sum, nonlinearity)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

<<<<<<< HEAD
    mindspore.mint.nn.L1Loss
=======
    mindspore.mint.nn.Hardshrink

Linear Layers
^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.Linear
>>>>>>> upstream/br_base

Dropout Layers
^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.Dropout

<<<<<<< HEAD
Loss Functions
^^^^^^^^^^^^^^^
=======
Pooling Layers
^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

<<<<<<< HEAD
=======
    mindspore.mint.nn.AvgPool2d

Loss Functions
^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

>>>>>>> upstream/br_base
    mindspore.mint.nn.BCEWithLogitsLoss

mindspore.mint.nn.functional
------------------------------

Convolution Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.functional.fold
    mindspore.mint.nn.functional.unfold

<<<<<<< HEAD
Pooling Functions
^^^^^^^^^^^^^^^^^^^^^
=======
Pooling functions
^^^^^^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

<<<<<<< HEAD
    mindspore.mint.nn.functional.max_pool2d

Non-linear activation Functions
=======
    mindspore.mint.nn.functional.avg_pool2d
    mindspore.mint.nn.functional.max_pool2d

Non-linear activation functions
>>>>>>> upstream/br_base
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.functional.batch_norm
<<<<<<< HEAD
    mindspore.mint.nn.functional.binary_cross_entropy
    mindspore.mint.nn.functional.elu
    mindspore.mint.nn.functional.gelu
    mindspore.mint.nn.functional.group_norm
=======
    mindspore.mint.nn.functional.elu
    mindspore.mint.nn.functional.gelu
    mindspore.mint.nn.functional.group_norm
    mindspore.mint.nn.functional.hardshrink
>>>>>>> upstream/br_base
    mindspore.mint.nn.functional.layer_norm
    mindspore.mint.nn.functional.leaky_relu
    mindspore.mint.nn.functional.relu
    mindspore.mint.nn.functional.sigmoid
    mindspore.mint.nn.functional.silu
    mindspore.mint.nn.functional.softmax
    mindspore.mint.nn.functional.softplus
    mindspore.mint.nn.functional.tanh
<<<<<<< HEAD

Linear Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.functional.linear

Loss Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
=======
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

<<<<<<< HEAD
    mindspore.mint.nn.functional.l1_loss

Dropout Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
=======
.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.functional.linear

Dropout functions
^^^^^^^^^^^^^^^^^^^
>>>>>>> upstream/br_base

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.functional.dropout

<<<<<<< HEAD
=======
Sparse functions
^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.functional.embedding
    mindspore.mint.nn.functional.one_hot

>>>>>>> upstream/br_base
Loss Functions
^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

<<<<<<< HEAD
    mindspore.mint.nn.functional.binary_cross_entropy_with_logits

Sparse Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.one_hot

Vision Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

=======
    mindspore.mint.nn.functional.binary_cross_entropy
    mindspore.mint.nn.functional.binary_cross_entropy_with_logits

Vision functions
^^^^^^^^^^^^^^^^^^

>>>>>>> upstream/br_base
.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.nn.functional.grid_sample
    mindspore.mint.nn.functional.pad

mindspore.mint.optim
----------------------

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst
<<<<<<< HEAD

    mindspore.mint.optim.AdamW
=======
>>>>>>> upstream/br_base

    mindspore.mint.optim.AdamW

mindspore.mint.linalg
----------------------

Inverses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. msplatwarnautosummary::
    :toctree: mint
    :nosignatures:
    :template: classtemplate.rst

    mindspore.mint.linalg.inv
