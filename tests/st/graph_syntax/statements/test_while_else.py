import mindspore as ms
<<<<<<< HEAD
=======
from mindspore import nn, set_context
>>>>>>> test while else
from mindspore.nn import Cell
from mindspore import Tensor
import numpy as np
from mindspore._extends.parse import compile_config

ms.set_context(mode=ms.GRAPH_MODE)
<<<<<<< HEAD
def test_while_else_basic_without_half_unroll():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """    
    compile_config.FOR_HALF_UNROLL = ' '
    class WhileLoopBasic(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output=x
            while self.i>0:
                output+=1
                self.i-=1
            else:
                output+=4
            return output

    net=WhileLoopBasic()
    x=1
    output=net(x)
    assert output==1+1+1+1+4


def test_while_else_basic_with_half_unroll():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """
    compile_config.FOR_HALF_UNROLL=1
    class WhileLoopBasic(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output=x
            while self.i>0:
                output+=1
                self.i-=1
            else:
                output+=4
            return output

    net=WhileLoopBasic()
    x=1
    output=net(x)
    assert output==1+1+1+1+4
 

def test_while_else_basic_without_half_unroll_with_break():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """
    compile_config.FOR_HALF_UNROLL = ' '
    class WhileLoopBasicAndBreak(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output=x
            while self.i>0:
                self.i-=1
                if self.i==2: break
                output+=self.i
            else:
                output+=Tensor(np.array(4).astype(np.int32))
            return output

    net=WhileLoopBasicAndBreak()
    x=Tensor(np.array(1).astype(np.int32))
    output=net(x)
    assert output.asnumpy()==1

def test_while_else_basic_with_half_unroll_with_break():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """
    compile_config.FOR_HALF_UNROLL = 1
    class WhileLoopBasicAndBreak(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output=x
            while self.i>0:
                self.i-=1
                if self.i == 2: break
                output+=self.i
            else:
                output+=Tensor(np.array(4).astype(np.int32))
            return output

    net=WhileLoopBasicAndBreak()
    x=Tensor(np.array(1).astype(np.int32))
    output=net(x)
    assert output.asnumpy()==1
        
def test_while_else_basic_without_half_unroll_with_continue():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """
    compile_config.FOR_HALF_UNROLL=' '
    class WhileLoopBasicAndContinue(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output = x
            while self.i>0:
                self.i-=1
                if self.i==2: continue
                output+=1
            else:
                output+=Tensor(np.array(4).astype(np.int32))
            return output
        
    net=WhileLoopBasicAndContinue()
    x=Tensor(np.array(1).astype(np.int32))
    output=net(x)
    assert output.asnumpy()==1+1+1+4

def test_while_else_basic_with_half_unroll_with_continue():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """
    compile_config.FOR_HALF_UNROLL = 1
    class WhileLoopBasicAndContinue(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output = x
            while self.i>0:
                self.i-=1
                if self.i==2: continue
                output+=1
            else:
                output+=Tensor(np.array(4).astype(np.int32))
            return output

    net=WhileLoopBasicAndContinue()
    x=Tensor(np.array(1).astype(np.int32))
    output=net(x)
    assert output.asnumpy()==1+1+1+4
  
def test_while_else_basic_without_half_unroll_with_nested_while():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """
    compile_config.FOR_HALF_UNROLL = ' '
    class WhileLoopBasicAndNestedWhile(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output=x
            x=self.i
            while x>1:
                j=1
                while j<x:
                    output+=x*j
                    j+=1
                else:
                    output+=Tensor(np.array(4).astype(np.int32))
                    x-=1
            else:
                output+=Tensor(np.array(4).astype(np.int32))
            return output

    net=WhileLoopBasicAndNestedWhile()
    x=Tensor(np.array(1).astype(np.int32))
    output=net(x)
    assert output.asnumpy()==1+1*3+2*3+4+1*2+4+4
   
def test_while_else_basic_with_half_unroll_with_nested_while():
    """
    Feature: while else.
    Description: test while else.
    Expectation: No exception.
    """
    compile_config.FOR_HALF_UNROLL = 1
    class WhileLoopBasicAndNestedWhile(Cell):
        def __init__(self):
            super().__init__()
            self.i=3

        def construct(self, x):
            output=x
            x=self.i
            while x>1:
                j=1
                while j<x:
                    output+=x*j
                    j+=1
                else:
                    output+=Tensor(np.array(4).astype(np.int32))
                    x-=1
            else:
                output+=Tensor(np.array(4).astype(np.int32))
            return output
    net=WhileLoopBasicAndNestedWhile()
    x=Tensor(np.array(1).astype(np.int32))
    output=net(x)
    assert output.asnumpy()==1+1*3+2*3+4+1*2+4+4
=======

def test_while_else_basic_without_half_unroll():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL=" "
  class WhileLoopBasic(Cell):
    def __init__(self):
      super().__init__()
      self.i=3

    def construct(self, x):
      output=x
      while self.i>0:
        output+=1 #pylint: disable=C0326
        self.i-=1 #pylint: disable=C0326
      else:
        output+=4
      return output

  net=WhileLoopBasic()
  x=1
  output=net(x)
  assert output==1+1+1+1+4
    
def test_while_else_basic_with_half_unroll():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL=1
  class WhileLoopBasic(Cell):
    def __init__(self):
      super().__init__()
      # self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))
      self.i=3

    def construct(self, x):
      output=x
      while self.i>0:
        output+=1
        self.i-=1
      else:
        output+=4
      return output

  net=WhileLoopBasic()
  x=1
  output=net(x)
  assert output==1+1+1+1+4
    
def test_while_else_basic_without_half_unroll_with_break():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL = ' '
  class WhileLoopBasicAndBreak(Cell):
    def __init__(self):
      super().__init__()
      # self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))
      self.i=3

    def construct(self, x):
      output=x
      while self.i>0:
        self.i-=1
        if self.i==2: break
        output+=self.i
      else:
        output+=Tensor(np.array(4).astype(np.int32))
      return output

  net=WhileLoopBasicAndBreak()
  x=Tensor(np.array(1).astype(np.int32))
  output=net(x)
  assert output.asnumpy()==1
    
def test_while_else_basic_with_half_unroll_with_break():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL = 1
  class WhileLoopBasicAndBreak(Cell):
    def __init__(self):
      super().__init__()
      # self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))
      self.i=3

    def construct(self, x):
      output=x
      while self.i>0:
        self.i-=1
        if self.i == 2: break
        output+=self.i
      else:
        output+=Tensor(np.array(4).astype(np.int32))
      return output

  net=WhileLoopBasicAndBreak()
  x=Tensor(np.array(1).astype(np.int32))
  output=net(x)
  assert output.asnumpy()==1
        
def test_while_else_basic_without_half_unroll_with_continue():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL=' '
  class WhileLoopBasicAndContinue(Cell):
    def __init__(self):
      super().__init__()
      # self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))
      self.i=3

    def construct(self, x):
      output = x
      while self.i>0:
        self.i-=1
        if self.i==2: continue
        output+=1
      else:
        output+=Tensor(np.array(4).astype(np.int32))
      return output
      
  net=WhileLoopBasicAndContinue()
  x=Tensor(np.array(1).astype(np.int32))
  output=net(x)
  assert output.asnumpy()==1+1+1+4

def test_while_else_basic_with_half_unroll_with_continue():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL = 1
  class WhileLoopBasicAndContinue(Cell):
    def __init__(self):
      super().__init__()
      self.i=3

    def construct(self, x):
      output = x
      while self.i>0:
        self.i-=1
        if self.i==2: continue
        output+=1
      else:
        output+=Tensor(np.array(4).astype(np.int32))
      return output
      
  net=WhileLoopBasicAndContinue()
  x=Tensor(np.array(1).astype(np.int32))
  output=net(x)
  assert output.asnumpy()==1+1+1+4
    
def test_while_else_basic_without_half_unroll_with_nested_while():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL = ' '
  class WhileLoopBasicAndNestedWhile(Cell):
    def __init__(self):
      super().__init__()
      self.i=3

    def construct(self, x):
      output=x
      x=self.i
      while x>1:
        j=1
        while j<x:
          output+=x*j
          j+=1
        else:
          output+=Tensor(np.array(4).astype(np.int32))
        x-=1
      else:
        output+=Tensor(np.array(4).astype(np.int32))
      return output
    
  net=WhileLoopBasicAndNestedWhile()
  x=Tensor(np.array(1).astype(np.int32))
  output=net(x)
  assert output.asnumpy()==1+1*3+2*3+4+1*2+4+4
    
def test_while_else_basic_with_half_unroll_with_nested_while():
  """
  Feature: while else.
  Description: test while else.
  Expectation: No exception.
  """
  compile_config.FOR_HALF_UNROLL = 1
  class WhileLoopBasicAndNestedWhile(Cell):
    def __init__(self):
      super().__init__()
      self.i=3

    def construct(self, x):
      output=x
      x=self.i
      while x>1:
        j=1
        while j<x:
          output+=x*j
          j+=1
        else:
          output+=Tensor(np.array(4).astype(np.int32))
        x-=1
      else:
        output+=Tensor(np.array(4).astype(np.int32))
      return output

  net=WhileLoopBasicAndNestedWhile()
  x=Tensor(np.array(1).astype(np.int32))
  output=net(x)
  assert output.asnumpy()==1+1*3+2*3+4+1*2+4+4
>>>>>>> test while else
