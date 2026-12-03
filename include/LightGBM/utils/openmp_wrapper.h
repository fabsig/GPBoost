/*!
 * Copyright (c) 2017 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef LIGHTGBM_OPENMP_WRAPPER_H_
#define LIGHTGBM_OPENMP_WRAPPER_H_

#include <cstdint>

#ifdef _OPENMP

#include <LightGBM/utils/log.h>

#include <omp.h>

#if _OPENMP < 200805
// 'omp_get_thread_limit()' is part of OpenMP 3.0. MSVC implements OpenMP 2.0 with '/openmp', where the
// limit of the contention group cannot be queried. Zero means that there is no limit to respect, which
// is how the callers treat a limit that is not known
inline int omp_get_thread_limit() { return 0; }
#endif

#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

inline int OMP_NUM_THREADS() {
  int ret = 1;
#pragma omp parallel
#pragma omp single nowait
  { ret = omp_get_num_threads(); }
  return ret;
}

// The captured exception is rethrown by OMP_THROW_EX() after the loop, not by the destructor: an exception
// thrown by a destructor terminates the program
class ThreadExceptionHelper {
 public:
  ThreadExceptionHelper() {
    ex_ptr_ = nullptr;
  }

  void ReThrow() {
    if (ex_ptr_ != nullptr) {
      std::rethrow_exception(ex_ptr_);
    }
  }
  void CaptureException() {
    // only catch first exception.
    if (ex_ptr_ != nullptr) { return; }
    std::unique_lock<std::mutex> guard(lock_);
    if (ex_ptr_ != nullptr) { return; }
    ex_ptr_ = std::current_exception();
  }

 private:
  std::exception_ptr ex_ptr_;
  std::mutex lock_;
};

#define OMP_INIT_EX() ThreadExceptionHelper omp_except_helper
#define OMP_LOOP_EX_BEGIN() try {
#define OMP_LOOP_EX_END()                 \
  }                                       \
  catch (std::exception & ex) {           \
    Log::Warning(ex.what());              \
    omp_except_helper.CaptureException(); \
  }                                       \
  catch (...) {                           \
    omp_except_helper.CaptureException(); \
  }
#define OMP_THROW_EX() omp_except_helper.ReThrow()

#else

#ifdef _MSC_VER
  #pragma warning(disable : 4068)  // disable unknown pragma warning
#endif

#ifdef __cplusplus
  extern "C" {
#endif
  /** Fall here if no OPENMP support, so just
      simulate a single thread running.
      All #pragma omp should be ignored by the compiler **/
  inline void omp_set_num_threads(int) {}
  inline int omp_get_num_threads() {return 1;}
  inline int omp_get_max_threads() {return 1;}
  inline int omp_get_thread_limit() {return 1;}
  inline int omp_get_thread_num() {return 0;}
  inline int OMP_NUM_THREADS() { return 1; }
#ifdef __cplusplus
}  // extern "C"
#endif

#define OMP_INIT_EX()
#define OMP_LOOP_EX_BEGIN()
#define OMP_LOOP_EX_END()
#define OMP_THROW_EX()

#endif

/*!
 * \brief Whether a parallel region of the tree learner is worth opening for a given amount of work, e.g., the number
 *        of data points times the number of features. With the OpenMP runtime of MinGW (libgomp on winpthreads), a
 *        parallel region with six threads costs about 40 microseconds, compared to about one with MSVC and with GCC on
 *        Linux, and no environment variable of OpenMP changes this. With MinGW, a region with less work than 16,384
 *        such units, i.e., a few tens of microseconds, therefore runs in a single thread. Other compilers always open
 *        the region
 */
inline bool OMPIsWorthParallelizing(int64_t work) {
#if defined(__MINGW32__)
  return work >= 16384;
#else
  (void)work;
  return true;
#endif
}

#endif /* LIGHTGBM_OPENMP_WRAPPER_H_ */
