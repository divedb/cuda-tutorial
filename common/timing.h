#ifndef COMMON_TIMING_H
#define COMMON_TIMING_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <chrono>

class CpuTimer {
public:
  CpuTimer() : started_(false), stopped_(false) {}

  void start() {
    start_ = std::chrono::high_resolution_clock::now();
    started_ = true;
    stopped_ = false;
  }

  void stop() {
    if (!started_) return;
    end_ = std::chrono::high_resolution_clock::now();
    stopped_ = true;
  }

  double elapsed_millis() const {
    if (!started_ || !stopped_) return 0.0;
    return std::chrono::duration<double, std::milli>(end_ - start_).count();
  }

  double elapsed_micros() const {
    if (!started_ || !stopped_) return 0.0;
    return std::chrono::duration<double, std::micro>(end_ - start_).count();
  }

  void print_elapsed(const char* label) const {
    printf("[CPU] %s: %.3f ms\n", label, elapsed_millis());
  }

private:
  std::chrono::high_resolution_clock::time_point start_, end_;
  bool started_, stopped_;
};

class GpuTimer {
public:
  GpuTimer() {
    cudaEventCreate(&start_);
    cudaEventCreate(&stop_);
  }

  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }

  void start() { cudaEventRecord(start_, 0); }

  void stop() { cudaEventRecord(stop_, 0); }

  void sync() { cudaEventSynchronize(stop_); }

  float elapsed_millis() {
    float ms = 0;
    cudaEventElapsedTime(&ms, start_, stop_);
    return ms;
  }

  void print_elapsed(const char* label) {
    float ms = elapsed_millis();
    printf("[GPU] %s: %.3f ms\n", label, ms);
  }

private:
  cudaEvent_t start_, stop_;
};

#endif
