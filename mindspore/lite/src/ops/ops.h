//
// Created by hgq on 2020/7/6.
//

#ifndef LITE_OPS_H
#define LITE_OPS_H

class Primitive {


 protected:
  schema::Primitive *primitive;
};

class Conv2D : public Primitive {
 public:
  int InferShape();
};

#endif  // LITE_OPS_H
