//
// Created by root on 5/22/20.
//

#ifndef MSPREDICT_MS_COLLECTION_H
#define MSPREDICT_MS_COLLECTION_H

#include <string.h>
#include <malloc.h>
#include <pthread.h>
#include <assert.h>

namespace mindspore {
namespace predict_c {

#define MIN(a, b) ((a > b) ? b : a)
#define MAX(a, b) ((a > b) ? a : b)

template <typename T1, typename T2>
struct Pair {
  T1 t1;
  T2 t2;
};

// Quick query list
struct Entry {
  Entry* prev;
  Entry* next;
};

// Entry: head + data
// the below implementation cannot support one element in multiple lists.
Entry* InsertEntry(Entry* list, Entry* data);
Entry* RemoveEntry(Entry* list, Entry* data);

class String {
 public:
  String() : cstr(nullptr) {}
  String(const char* str) {
    size_t size = strlen(str) + 1;
    cstr = (char*)malloc(size);
    memcpy(cstr, str, size - 1);
    cstr[size - 1] = '\0';
  }
  virtual ~String() {
    free(cstr);
    cstr = NULL;
  }

  String(const String& str) {
    size_t size = strlen(str.cstr) + 1;
    cstr = (char*)malloc(size);
    memcpy(cstr, str.cstr, size - 1);
    cstr[size - 1] = '\0';
  }

  String& operator= (const String& str){
    size_t size = strlen(str.cstr) + 1;
    cstr = (char*)malloc(size);
    memcpy(cstr, str.cstr, size - 1);
    cstr[size - 1] = '\0';
    return *this;
  }

  bool operator!=(const char* that) { return (strcmp(cstr, that) != 0); }

  bool operator==(const char* that) { return (strcmp(cstr, that) == 0); }

  const char* c_str() { return cstr; }

 private:
  char* cstr = NULL;
};

template <typename T>
class Unique_ptr {
 public:
  Unique_ptr(T* t) : p(t){};
  virtual ~Unique_ptr() {
    delete p;
    p = nullptr;
  }

  Unique_ptr(const Unique_ptr<T>& that) = delete;

  Unique_ptr(Unique_ptr<T>&& that) {
    if (p) {
      delete p;
      p = nullptr;
    }
    this->p = that.p;
    that.p = nullptr;
  }

  Unique_ptr<T>& operator=(Unique_ptr<T> that) {
    if (p) {
      delete p;
      p = nullptr;
    }
    this->p = that.p;
    that.p = nullptr;
    return *this;
  }

  T* operator->() const { return p; }
  bool IsNone(){
    return (p == nullptr);
  }

 private:
  T* p = nullptr;
};

template <typename T>
class Vector {
 public:
  Vector() : buf(NULL), elementSize(0), capacity(0) {}
  explicit Vector(size_t size) : elementSize(0) {
    capacity = size;
    buf = new T[size]();
    elementSize = size;
  }

  Vector(size_t size, const T& t) {
    elementSize = size;
    capacity = size;
    buf = new T[size]();
    for (size_t i = 0; i < size; i++) {
      buf[i] = t;
    }
  }

  Vector(T* tp, size_t size) {
    elementSize = size;
    capacity = size;
    buf = new T[size]();
    for (size_t i = 0; i < size; i++) {
      buf[i] = tp[i];
    }
  }

  Vector(const Vector<T>& that) {
    reserve(that.size());
    elementSize = that.size();
    for (size_t i = 0; i < that.size(); i++) {
      buf[i] = that.buf[i];
    }
  }

  Vector<T>& operator=(const Vector<T>& that) {
    reserve(that.size());
    for (size_t i = 0; i < that.size(); i++) {
      buf[i] = that.buf[i];
    }
    elementSize = that.size();
    return *this;
  }

  virtual ~Vector() {
    delete[] buf;
    elementSize = 0;
    capacity = 0;
  }

  bool empty() { return (elementSize == 0); }

  T& operator[](const size_t pos) const {
    return at(pos);
  }

  T& back() {
    assert(elementSize > 0);
    return buf[elementSize - 1];
  }
  T& front() const {
    assert(elementSize > 0);
    return buf[0];
  }

  size_t resize(size_t newSize) {
    reserve(newSize);
    elementSize = newSize;
    return elementSize;
  }

  T& at(const size_t pos) const {
    assert(pos < elementSize);
    return buf[pos];
  }

  void insert_front(const T& t) {
    if(capacity > elementSize){
      for(size_t i = elementSize; i > 0; i--){
        buf[i] = buf[i-1];
      }
    }else{
      capacity = elementSize + 1;
      T* newBuf = new T[capacity];
      for(size_t i = elementSize; i > 0; i--){
        newBuf[i] = buf[i-1];
      }
      delete []buf;
      buf = newBuf;
    }
    buf[0] = t;
    elementSize++;
  }

  void insert(size_t pos, const T& t) {
    if(capacity > elementSize){
      for(size_t i = elementSize; i > pos; i--){
        buf[i] = buf[i-1];
      }
    }else{
      capacity = elementSize + 1;
      T* newBuf = new T[capacity];
      for(size_t i = 0; i < pos; i++){
        newBuf[i] = buf[i];
      }
      for(size_t i = elementSize; i > pos; i--){
        newBuf[i] = buf[i-1];
      }
      delete []buf;
      buf = newBuf;
    }
    buf[pos] = t;
    elementSize++;
  }

  void remove(size_t pos) {
    for (size_t i = pos; i < (elementSize - 1); i++) {
      buf[i] = buf[i + 1];
    }
    elementSize--;
  }

  bool operator==(const Vector<T>& that) {
    if (this->elementSize != that.elementSize) {
      return false;
    }
    for (size_t i = 0; i < elementSize; i++) {
      if (buf[i] != that.buf[i]) {
        return false;
      }
    }
    return true;
  }

  bool operator!=(const Vector<T>& that) { return !((*this) == (that)); }

  void reserve(size_t newSize) {
    if (capacity >= newSize) {
      return ;
    }

    capacity = newSize;
    T* newBuf = new T[capacity];

    for (size_t i = 0; i < elementSize; i++) {
      newBuf[i] = buf[i];
    }
    if(buf != nullptr){
      delete[] buf;
    }

    buf = newBuf;
  }

  size_t size() const { return elementSize; }

  void push_back(const T& t) { emplace_back(t); }
  void emplace_back(const T& t) {
    reserve(elementSize + 1);
    elementSize++;
    buf[elementSize - 1] = t;
    return;
  }

  void clear() { elementSize = 0; }

 private:
  T* buf = nullptr;
  size_t elementSize = 0;  // element size
  size_t capacity = 0;
};

//template <typename T>
//class List {
// public:
//  List() : buf(NULL), elementSize(0), capacity(0) {}
//  explicit List(size_t size) : elementSize(0) {
//    capacity = size;
//    buf = new T[size]();
//  }
//  virtual ~List() {
//    delete[] buf;
//    elementSize = 0;
//    capacity = 0;
//  }
//
//  T& operator[](const size_t pos) const { return buf[pos]; }
//
//  size_t resize(size_t newSize) {
//
//  }
//
//  size_t reserve(size_t newSize) {}
//
//  size_t size() const { return elementSize; }
//
//  void push_back(const T& t) {}
//
//  void clear() { elementSize = 0; }
//
// private:
//  T* buf;
//  size_t elementSize;  // element size
//  size_t capacity;
//};

class LockGuard {
 public:
  explicit LockGuard(pthread_mutex_t* lock_) : lock(lock_) { pthread_mutex_lock(lock); };
  virtual ~LockGuard() { pthread_mutex_unlock(lock); }

 private:
  pthread_mutex_t* lock;
};

}  // namespace predict_c
}  // namespace mindspore

#endif  // MSPREDICT_MS_LIST_H
