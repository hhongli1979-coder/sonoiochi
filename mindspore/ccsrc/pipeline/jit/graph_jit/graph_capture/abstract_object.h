/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_ABSTRACT_OBJECT_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_ABSTRACT_OBJECT_H

#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "pybind11/pybind11.h"
#include "pipeline/jit/graph_jit/utils/mempool.h"

namespace py = pybind11;
namespace mindspore {
namespace jit {
namespace graph {
class AbstractObjectBase;
class AbstractObject;
class AbstractType;
class AbstractString;
class AbstractTensor;
class AbstractTuple;
class AbstractList;
class AbstractDict;

using AObject = AbstractObjectBase;

class AbstractObjectBase {
 public:
  enum Type {
#define ABSTRACT_TYPE_DEF(unit) kType##unit,
#include "abstract_type_kind.def"
#undef ABSTRACT_TYPE_DEF
  };
  enum MindsporeFlag {
#define ABSTRACT_MS_FLAG_DEF(unit, bit) kMsFlag##unit = 1 << (bit),
#include "abstract_ms_flag.def"
#undef ABSTRACT_MS_FLAG_DEF
  };
  static_assert(static_cast<int>(kTypeSlice) + 8 == static_cast<int>(kTypeType));  // builtin type
  static_assert(static_cast<int>(kTypeUnknown) == 0);

  // record PyObject and check self reference for list,tuple,dict
  using RecMap = std::unordered_map<PyObject *, AObject *>;

  static MemPool<AbstractObjectBase> aobject_mem_pool_;

  explicit AbstractObjectBase(Type type) : type_(type), ms_flag_(0) {}
  virtual ~AbstractObjectBase() {}

  Type GetPtrRealType() const { return type_; }
  virtual Type GetType() const { return GetPtrRealType(); }
  virtual py::object GetPyObject() { return py::object(); }

  virtual AObject *Binary(AObject *other, int op) { return MakeAObject(kTypeUnknown); }
  virtual AObject *Unary(int op) const { return MakeAObject(kTypeUnknown); }
  virtual AObject *GetIter() const { return MakeAObject(kTypeUnknown); }

  virtual AObject *GetAttr(const std::string &name) { return MakeAObject(kTypeUnknown); }
  virtual AObject *GetItem(AObject *key) { return MakeAObject(kTypeUnknown); }
  virtual bool SetAttr(const std::string &name, AObject *value) { return false; }
  virtual bool SetItem(AObject *key, AObject *value) { return false; }
  virtual bool DelItem(AObject *key) { return SetItem(key, nullptr); }
  virtual bool DelAttr(const std::string &name) { return SetAttr(name, nullptr); }
  virtual bool IsMindSporeSupportedType();
  virtual std::string ToString() const;

  void SetMsFlag(MindsporeFlag flag) { ms_flag_ |= flag; }
  void ClearMsFlag(int flag) { ms_flag_ &= ~flag; }
  bool HasMsFlag(MindsporeFlag flag) { return ms_flag_ &= flag; }
  bool TestMsFlag(int flag) { return ms_flag_ &= flag; }

  static Type GetPyType(PyObject *op);
  static Type GetPyType(PyTypeObject *tp);
  static Type GetMsType(PyTypeObject *tp);
  static AObject *Convert(const py::object &o) { return Convert(o.ptr()); }
  static AObject *Convert(PyObject *o) { return MakeAObject(GetPyType(o), o); }
  static AObject *MakeAObject(Type real_type) { return MakeAObject(real_type, nullptr); }

  static AObject *MakeFunction(const std::vector<AObject *> &args, const py::object &globals, int oparg);

  /**
   * BUILD_SLICE,BUILD_STRING,BUILD_SET,BUILD_LIST,BUILD_TUPLE,BUILD_CONST_KEY_MAP,BUILD_MAP
   * \return a new AbstractObject if success, else a empty AbstractObject
   **/
  static AObject *BuildOperations(const std::vector<AObject *> &args, int opcode);
  static py::object BuildOperations(const std::vector<py::object> &args, int opcode);

  /**
   * LIST_EXTEND,LIST_APPEND,DICT_MERGE,DICT_UPDATE,SET_UPDATE,SET_ADD,MAP_ADD
   * \return container if success, else a empty AbstractObject
   **/
  static AObject *MergeOperations(AObject *container, std::vector<AObject *> args, int opcode);
  static const char *GetTypeDesc(AObject::Type type);

 protected:
  static AObject *MakeAObject(Type type, PyObject *op, RecMap *m = nullptr);
  const Type type_;
  int ms_flag_;
};

class AbstractObject : public AbstractObjectBase {
 public:
  AbstractObject(Type type, const py::object &o) : AbstractObjectBase(type), value_(o) {}
  virtual ~AbstractObject() {}

  py::object GetPyObject() override { return value_; }

  AObject *Binary(AObject *other, int op) override;
  AObject *Unary(int op) const override;
  AObject *UnaryValue(int op) const;
  AObject *GetIter() const override;
  AObject *GetAttr(const std::string &name) override;
  bool SetAttr(const std::string &n, AObject *v) override;

 protected:
  py::object value_;
  std::unordered_map<std::string, AObject *> attrs_;  // cache
};

class AbstractType : public AbstractObject {
 public:
  explicit AbstractType(py::object cls)
      : AbstractObject(kTypeType, cls), type_type_(GetPyType(reinterpret_cast<PyTypeObject *>(cls.ptr()))) {}
  virtual ~AbstractType() {}
  std::string ToString() const override { return std::string(py::str(value_.ptr())); }
  bool IsMindSporeSupportedType() override { return false; }

  Type GetTypeType() const { return type_type_; }
  AObject *BuildAbstractInstance(const std::vector<AObject *> &args, int opcode);
  py::object BuildInstance(const std::vector<py::object> &args, int opcode);

 private:
  Type type_type_;
};

class AbstractInstance : public AbstractObjectBase {
 public:
  explicit AbstractInstance(AbstractType *t) : AbstractObjectBase(kTypeAbstractInstance), tp_(t) {}
  virtual ~AbstractInstance() {}
  Type GetType() const override { return tp_->GetTypeType(); }
  AObject *GetAttr(const std::string &name) override;
  bool SetAttr(const std::string &n, AObject *v) override {
    attrs_[n] = v;
    return true;
  }
  std::string ToString() const override { return "abstract instance of " + tp_->ToString(); }

  AbstractType *TypeInfo() const { return tp_; }

 private:
  AbstractType *tp_;
  std::unordered_map<std::string, AObject *> attrs_;  // cache
};

class AbstractSequence : public AbstractObject {
 public:
  explicit AbstractSequence(py::object l) : AbstractObject(kTypeAbstractSequence, l), pytype_(GetPyType(l.ptr())) {}
  virtual ~AbstractSequence() {}
  Type GetType() const override { return pytype_; }
  AObject *GetItem(AObject *key) override;

 private:
  Type pytype_;
};

class AbstractTuple : public AbstractObjectBase {
 public:
  explicit AbstractTuple(const py::object &l, RecMap *m = nullptr) : AbstractTuple(kTypeTuple, l, m) {}
  virtual ~AbstractTuple() {}
  auto &items() { return items_; }

  py::object GetPyObject() override { return cache_; }
  AObject *Binary(AObject *other, int op) override;
  AObject *Unary(int op) const override;
  AObject *GetAttr(const std::string &name) override;
  AObject *GetItem(AObject *k) override;
  std::string ToString() const override { return this->AObject::ToString() + " size:" + std::to_string(items_.size()); }

  bool IsMindSporeSupportedType() override;
  auto begin() const { return items_.begin(); }
  auto end() const { return items_.end(); }
  bool UpdateCache();

 protected:
  AbstractTuple(Type type, py::object list, RecMap *);
  py::object cache_;
  std::vector<AObject *> items_;
  int ms_support_;  // not init: -1, support: 1, not support: 0
};

class AbstractList : public AbstractTuple {
 public:
  explicit AbstractList(const py::object &l, RecMap *m = nullptr) : AbstractTuple(kTypeList, l, m), modify_(0) {}
  virtual ~AbstractList() {}

  py::object GetPyObject() override;
  bool SetItem(AObject *k, AObject *v) override;

  bool ListAppend(AObject *item);
  bool ListExtend(AObject *list);
  AbstractTuple *ListToTuple();
  void MarkModify() {
    modify_ = modify_ < 0 ? -1 : 1;
    ms_support_ = -1;
  }

 private:
  int modify_;  // can't convert python object: -1, modified: 1, not modified: 0
};

class AbstractDict : public AbstractObjectBase {
 public:
  explicit AbstractDict(const py::object &dict, RecMap *m = nullptr) : AbstractDict(kTypeDict, dict, m) {}
  virtual ~AbstractDict() {}
  PyObject *dict() const { return dict_.ptr(); }
  int size() const { return PyDict_Size(dict_.ptr()); }

  std::string ToString() const override { return this->AObject::ToString() + " size:" + std::to_string(size()); }
  py::object GetPyObject() override;
  AObject *Unary(int op) const override;
  AObject *GetAttr(const std::string &name) override;
  bool SetItem(AObject *k, AObject *v) override;
  AObject *GetItem(AObject *key) override;
  bool IsMindSporeSupportedType() override;

  bool DictMerge(AObject *o);
  bool DictUpdate(AObject *o);
  bool MapAdd(AObject *k, AObject *v) { return SetItem(k, v); }
  void MarkModify() {
    modify_ = modify_ < 0 ? -1 : 1;
    ms_support_ = -1;
  }

  class ValueIter {
   public:
    explicit ValueIter(const AbstractDict *dict) : map_(dict->dict()), pos_(0) { ++(*this); }
    ValueIter() : map_(nullptr) {}
    AObject *operator*() { return AbstractDict::ConvertValue(val_); }
    bool operator!=(const ValueIter &o) { return map_ != nullptr; }
    ValueIter &operator++() {
      map_ = PyDict_Next(map_, &pos_, &key_, &val_) ? map_ : nullptr;
      return *this;
    }

   private:
    PyObject *map_, *key_, *val_;
    Py_ssize_t pos_;
  };
  auto begin() const { return ValueIter(this); }
  auto end() const { return ValueIter(); }

 private:
  static AObject *ConvertValue(PyObject *i) { return reinterpret_cast<AObject *>(PyLong_AsVoidPtr(i)); }
  static py::object ConvertValue(AObject *i) { return py::reinterpret_steal<py::object>(PyLong_FromVoidPtr(i)); }

 protected:
  AbstractDict(Type type, py::object o, RecMap *m);
  py::object cache_;
  py::dict dict_;
  int ms_support_;  // not init: -1, support: 1, not support: 0
  int modify_;      // can't convert python object: -1, modified: 1, not modified: 0
};

class AbstractTensor : public AbstractObject {
 public:
  AbstractTensor(const py::object &o, bool is_stub) : AbstractObject(kTypeTensor, o), is_stub_(is_stub) {}
  virtual ~AbstractTensor() {}
  AObject *Binary(AObject *, int op) override { return MakeAObject(kTypeTensor); }
  AObject *Unary(int op) const override { return MakeAObject(kTypeTensor); }
  AObject *GetIter() const override { return Convert(nullptr); }
  std::string ToString() const override;

  AObject *GetItem(AObject *key) override { return MakeAObject(kTypeTensor); }
  bool SetItem(AObject *key, AObject *value) override { return true; }
  py::object GetPyObject() override;

  bool IsMindSporeSupportedType() override { return true; }
  bool IsStubTensor() const { return is_stub_; }

 private:
  bool is_stub_;
};
}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_GRAPH_CAPTURE_ABSTRACT_OBJECT_H
