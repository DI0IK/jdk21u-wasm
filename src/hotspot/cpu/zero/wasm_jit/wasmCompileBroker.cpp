#include "precompiled.hpp"
#include "oops/method.inline.hpp"
#include "runtime/atomic.hpp"
#include "runtime/globals.hpp"
#include "runtime/handles.inline.hpp"
#include "runtime/interfaceSupport.inline.hpp"
#include "runtime/javaThread.hpp"
#include "runtime/os.hpp"
#include "utilities/ostream.hpp"
#include "wasm_jit/wasmCompileBroker.hpp"
#include "wasm_jit/wasmIR.hpp"
#include "wasm_jit/wasmJit.hpp"

#include <errno.h>
#include <pthread.h>
#include <time.h>

static const int32_t WASM_QUEUE_CAP = 4096;
static const int32_t WASM_BATCH_MAX = 20;
static const long    WASM_BATCH_WAIT_NS = 5000000L; // 5 ms

static pthread_mutex_t g_queue_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_queue_cond  = PTHREAD_COND_INITIALIZER;
static Method*         g_queue[WASM_QUEUE_CAP];
static int32_t         g_queue_head = 0;
static int32_t         g_queue_tail = 0;
static int32_t         g_queue_count = 0;
static volatile bool   g_broker_ready = false;

static void wasm_compile_broker_entry(JavaThread* thread, TRAPS) {
  if (TraceWasmJit) {
    tty->print_cr("[WasmCompileBroker] Background compiler thread started");
  }

  Method* batch[WASM_BATCH_MAX];

  while (true) {
    int32_t count = 0;

    {
      ThreadBlockInVM tbivm(thread);
      pthread_mutex_lock(&g_queue_mutex);

      while (g_queue_count == 0) {
        pthread_cond_wait(&g_queue_cond, &g_queue_mutex);
      }

      // Wait briefly to accumulate a batch if fewer than WASM_BATCH_MAX are queued
      if (g_queue_count < WASM_BATCH_MAX) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += WASM_BATCH_WAIT_NS;
        if (ts.tv_nsec >= 1000000000L) {
          ts.tv_sec += 1;
          ts.tv_nsec -= 1000000000L;
        }
        while (g_queue_count < WASM_BATCH_MAX) {
          int rc = pthread_cond_timedwait(&g_queue_cond, &g_queue_mutex, &ts);
          if (rc == ETIMEDOUT) {
            break;
          }
        }
      }

      while (count < WASM_BATCH_MAX && g_queue_count > 0) {
        batch[count++] = g_queue[g_queue_head];
        g_queue_head = (g_queue_head + 1) % WASM_QUEUE_CAP;
        g_queue_count--;
      }

      pthread_mutex_unlock(&g_queue_mutex);
    }

    if (count > 0) {
      WasmJit::compile_batch(batch, count);
    }
  }
}

void WasmCompileBroker::initialize(TRAPS) {
  if (DisableWasmJit) return;

  const char* name = "WasmCompileBroker";
  Handle thread_oop = JavaThread::create_system_thread_object(name, CHECK);

  JavaThread* thread = new JavaThread(&wasm_compile_broker_entry);
  JavaThread::vm_exit_on_osthread_failure(thread);

  JavaThread::start_internal_daemon(THREAD, thread, thread_oop, NearMaxPriority);
  Atomic::release_store(&g_broker_ready, true);
}

void WasmCompileBroker::enqueue(Method* method) {
  if (DisableWasmJit || method == nullptr) return;
  if (!Atomic::load_acquire(&g_broker_ready)) return;

  if (Atomic::load_acquire(&method->_wasm_compile_state) != WASM_STATE_UNCOMPILED) {
    return;
  }

  if (Atomic::cmpxchg(&method->_wasm_compile_state,
                      (int32_t)WASM_STATE_UNCOMPILED,
                      (int32_t)WASM_STATE_QUEUED) != WASM_STATE_UNCOMPILED) {
    return;
  }

  if (!WasmMethodIR::is_phase2_supported_method(method)) {
    WasmJit::record_exclusion_method_props();
    Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
    return;
  }

  pthread_mutex_lock(&g_queue_mutex);
  if (g_queue_count < WASM_QUEUE_CAP) {
    g_queue[g_queue_tail] = method;
    g_queue_tail = (g_queue_tail + 1) % WASM_QUEUE_CAP;
    g_queue_count++;
    pthread_cond_signal(&g_queue_cond);
  } else {
    // Queue full: allow re-attempt later
    Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_UNCOMPILED);
  }
  pthread_mutex_unlock(&g_queue_mutex);
}
