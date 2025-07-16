#ifndef _HCCL_CHECK_COMMOM_H_
#define _HCCL_CHECK_COMMOM_H_
#include <cmath>
#include <vector>
#include <chrono>
#include <string>
#include <math.h>
#include <stdio.h>
#include <cstdint>
#include <unistd.h>
#include <hccl/hccl_types.h>
#include "hccl_test_common.h"

// #ifdef USE_HCCL_API

// 浮点数计算精度，当前算误差百分比
#define HCCL_EPSION_FLOAT 0.000001

extern int check_buf_result_float(void const* result_buf, void const* check_buf, unsigned long long count);
extern int check_buf_result_int8(void const* result_buf, void const* check_buf, unsigned long long count);
extern int check_buf_result_half(void const* result_buf, void const* check_buf, unsigned long long count);
extern int check_buf_result_int32(void const* result_buf, void const* check_buf, unsigned long long count);
extern int check_buf_result_int64(void const* result_buf, void const* check_buf, unsigned long long count);
extern int check_buf_result_u64(void const* result_buf, void const* check_buf, unsigned long long count);

#endif