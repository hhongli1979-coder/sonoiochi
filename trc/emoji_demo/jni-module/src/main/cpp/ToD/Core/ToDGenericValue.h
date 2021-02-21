/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_TODGENERICVALUE_H
#define TOD_CORE_TODGENERICVALUE_H

class ValueBase {
public:
    ValueBase() {}
    virtual ~ValueBase() {}
};

template<typename T> class ToDGenericValue : public ValueBase {
public:
    explicit ToDGenericValue(const T& tValue) : m_value(tValue) {}

    ~ToDGenericValue() override {}

    T Value()
    {
        return m_value;
    }

private:
    T m_value;
};

#define GENERIC_VAL(paramA, typeA) (((ToDGenericValue<typeA> *) paramA.get())->Value())

#endif  // TOD_CORE_TODGENERICVALUE_H
