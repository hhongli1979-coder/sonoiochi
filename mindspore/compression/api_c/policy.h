//
// Created by hgq on 2021/11/5.
//

#ifndef LITE_POLICY_H
#define LITE_POLICY_H

interface Policy {
  Policy() = default;
  bool Prepare(Config config) = 0;

  virtual int OnNetPrepare(Net net) = 0;

  virtual int OnTrainBegin(Model model) = 0;
  virtual int OnEpochBegin(Model model, int epoch) = 0;
  virtual int OnIterationBegin(Model model, int epoch, int iteration) = 0;
  virtual int OnLayerExecute(Model model, int epoch, int iteration, Layer layer) = 0; // , bool training?
  virtual int OnIterationEnd(Model model, int epoch, int iteration) = 0;
  virtual int OnEpochEnd(Model model, int epoch) = 0;
  virtual int OnTrainEnd(Model model) = 0;

 protected:
  PolicyId id_{};
};

#endif  // LITE_POLICY_H
