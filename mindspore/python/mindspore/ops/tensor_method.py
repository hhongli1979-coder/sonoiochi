# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Tensor method for overload."""

from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops.composite.multitype_ops import _compile_utils as utils
from mindspore.ops.auto_generate import add, max_
from mindspore.ops.auto_generate import clamp_tensor, clamp_scalar
from mindspore.ops.function.math_func import mean, ceil, cos
from mindspore.ops.function.array_func import argmax
from mindspore.ops.function.array_func import max as max_func


# 0

# 1

# 2

# 3

# 4

# 5

# 6
def tensor_add(input, other, alpha=1):
    return add(input, other)


# 7

# 8

# 9

# 10

# 11
def tensor_argmax(input, dim=None, keepdim=False):
    return argmax(input, dim, keepdim)


def deprecated_tensor_argmax(input, axis=None, keepdims=False):
    return argmax(input, axis, keepdims)


# 12

# 13

# 14

# 15

# 16

# 17

# 18

# 19



# 20
def tensor_ceil(input):
    return ceil(input)


# 21

# 22
def tensor_clamp_tensor(input, min=None, max=None):
    return clamp_tensor(input, min, max)


def tensor_clamp_scalar(input, min=None, max=None):
    return clamp_scalar(input, min, max)


# 23

# 24
def tensor_cos(input):
    return cos(input)


# 25

# 26

# 27

# 28

# 29



# 30

# 31

# 32

# 33

# 34

# 35

# 36

# 37

# 38

# 39



# 40

# 41

# 42

# 43

# 44

# 45

# 46

# 47

# 48

# 49



# 50

# 51

# 52

# 53

# 54

# 55

# 56

# 57

# 58

# 59



# 60

# 61

# 62

# 63

# 64

# 65

# 66
def tensor_max(input):
    return max_(input)


def deprecated_tensor_max(input, axis=None, keepdims=False, *, initial=None, where=None, return_indices=False):
    if isinstance(axis, (list, tuple)):
        reduce_max = P.ReduceMax
        maximum = F.maximum
        return utils.reduce_(input, reduce_max(keepdims), cmp_fn=maximum, axis=axis, keepdims=keepdims,
                             initial=initial, where=where)
    values, indices = max_func(input, axis, keepdims, initial=initial, where=where)
    if not return_indices:
        return values
    return values, indices


# 67

# 68
def tensor_mean(x, axis=None, keep_dims=False, dtype=None):
    return mean(x, axis, keep_dims)


# 69



# 70

# 71

# 72

# 73

# 74

# 75

# 76

# 77

# 78

# 79



# 80

# 81

# 82

# 83

# 84

# 85

# 86

# 87

# 88

# 89



# 90

# 91

# 92

# 93

# 94

# 95

# 96

# 97

# 98

# 99



# 100

# 101

# 102

# 103

# 104

# 105

# 106

# 107

# 108

# 109



# 110

# 111

# 112

# 113

# 114
def tensor_trunc(input):
    return F.trunc(input)


# 115

# 116

# 117

# 118

# 119



# 120

# 121

# 122

# 123

# 124

# 125

# 126

# 127

# 128

# 129



# 130

# 131

# 132

# 133

# 134

# 135

# 136

# 137

# 138

# 139



# 140

# 141

# 142

# 143

# 144

# 145

# 146

# 147

# 148

# 149



# 150

# 151

# 152

# 153

# 154

# 155

# 156

# 157

# 158

# 159
