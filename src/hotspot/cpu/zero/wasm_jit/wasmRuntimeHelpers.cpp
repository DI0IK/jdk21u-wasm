#include "precompiled.hpp"
#include "gc/shared/barrierSet.hpp"
#include "gc/shared/cardTable.hpp"
#include "gc/shared/cardTableBarrierSet.hpp"
#include "interpreter/linkResolver.hpp"
#include "interpreter/zero/zeroInterpreter.hpp"
#include "memory/oopFactory.hpp"
#include "oops/constantPool.inline.hpp"
#include "oops/cpCache.hpp"
#include "oops/instanceKlass.inline.hpp"
#include "oops/klass.inline.hpp"
#include "oops/method.inline.hpp"
#include "oops/objArrayKlass.hpp"
#include "oops/objArrayOop.inline.hpp"
#include "oops/oop.inline.hpp"
#include "runtime/atomic.hpp"
#include "runtime/basicLock.hpp"
#include "runtime/interfaceSupport.inline.hpp"
#include "runtime/javaThread.hpp"
#include "runtime/synchronizer.hpp"
#include "utilities/bytes.hpp"
#include "utilities/exceptions.hpp"
#include "wasm_jit/wasmJit.hpp"
#include "wasm_jit/wasmRuntimeHelpers.hpp"

#include <math.h>
#include <stdio.h>

struct WasmJavaFrameAnchor {
  JavaThread* _thread;
  bool        _set;
  WasmJavaFrameAnchor(JavaThread* t) : _thread(t), _set(false) {
    if (t->top_zero_frame() != nullptr && !t->has_last_Java_frame()) {
      t->set_last_Java_frame();
      _set = true;
    }
  }
  ~WasmJavaFrameAnchor() {
    if (_set) {
      _thread->reset_last_Java_frame();
    }
  }
};

extern "C" void wasm_throw_npe(JavaThread* thread) {
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  THROW_MSG(vmSymbols::java_lang_NullPointerException(), "NullPointerException");
}

extern "C" void wasm_throw_aioobe(JavaThread* thread, int32_t index) {
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  char buf[32];
  snprintf(buf, sizeof(buf), "Index %d out of bounds", (int)index);
  THROW_MSG(vmSymbols::java_lang_ArrayIndexOutOfBoundsException(), buf);
}

extern "C" int32_t wasm_aastore_check(JavaThread* thread, oopDesc* array_oop, oopDesc* value_oop) {
  if (value_oop == nullptr) return 1;
  ObjArrayKlass* ak = ObjArrayKlass::cast(array_oop->klass());
  if (value_oop->klass()->is_subtype_of(ak->element_klass())) {
    return 1;
  }
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  Exceptions::_throw_msg(THREAD, __FILE__, __LINE__,
                         vmSymbols::java_lang_ArrayStoreException(),
                         "ArrayStoreException");
  return 0;
}

extern "C" void wasm_initialize_klass(JavaThread* thread, InstanceKlass* klass) {
  if (klass->is_initialized()) return;
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  klass->initialize(THREAD);
}

extern "C" oopDesc* wasm_new_slowpath(JavaThread* thread, InstanceKlass* klass) {
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  klass->initialize(CHECK_NULL);
  instanceOop obj = klass->allocate_instance(CHECK_NULL);
  return (oopDesc*)obj;
}

extern "C" oopDesc* wasm_newarray_slowpath(JavaThread* thread, int32_t atype, int32_t length) {
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  if (length < 0) {
    Exceptions::_throw_msg(THREAD, __FILE__, __LINE__,
                           vmSymbols::java_lang_NegativeArraySizeException(),
                           "NegativeArraySizeException");
    return nullptr;
  }
  typeArrayOop arr = oopFactory::new_typeArray((BasicType)atype, length, CHECK_NULL);
  return (oopDesc*)arr;
}

extern "C" oopDesc* wasm_anewarray_slowpath(JavaThread* thread, Klass* elem_klass, int32_t length) {
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  if (length < 0) {
    Exceptions::_throw_msg(THREAD, __FILE__, __LINE__,
                           vmSymbols::java_lang_NegativeArraySizeException(),
                           "NegativeArraySizeException");
    return nullptr;
  }
  objArrayOop arr = oopFactory::new_objArray(elem_klass, length, CHECK_NULL);
  return (oopDesc*)arr;
}

extern "C" int32_t wasm_instanceof(oopDesc* obj, Klass* target_klass) {
  if (obj == nullptr) return 0;
  return obj->klass()->is_subtype_of(target_klass) ? 1 : 0;
}

extern "C" int32_t wasm_checkcast(JavaThread* thread, oopDesc* obj, Klass* target_klass) {
  if (obj == nullptr || obj->klass()->is_subtype_of(target_klass)) {
    return 1;
  }
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  Exceptions::_throw_msg(THREAD, __FILE__, __LINE__,
                         vmSymbols::java_lang_ClassCastException(),
                         "ClassCastException");
  return 0;
}

// Phase 5 helpers

extern "C" void wasm_call_interpreter(JavaThread* thread, Method* target_method) {
  ZeroInterpreter::invoke_method(target_method, target_method->from_interpreted_entry(), thread);
}

extern "C" int32_t wasm_resolve_jit_entry(int32_t jit_id) {
  return WasmJit::resolve_entry_for_current_thread(jit_id);
}

extern "C" void wasm_ic_miss_handler(JavaThread* thread, WasmICSlot* ic_slot, oopDesc* receiver,
                                     ConstantPoolCacheEntry* ce, int32_t op) {
  if (receiver == nullptr) {
    wasm_throw_npe(thread);
    return;
  }
  Klass* recv_klass = receiver->klass();
  Method* target = nullptr;
  if (ce->is_vfinal()) {
    target = ce->f2_as_vfinal_method();
  } else if (op == Bytecodes::_invokevirtual || ce->is_forced_virtual()) {
    target = recv_klass->method_at_vtable(ce->f2_as_index());
  } else {
    // invokeinterface
    WasmJavaFrameAnchor anchor(thread);
    ThreadInVMfromJava tvm(thread);
    JavaThread* THREAD = thread;
    Method* iface_method = ce->f2_as_interface_method();
    InstanceKlass* iclass = iface_method->method_holder();
    target = InstanceKlass::cast(recv_klass)->method_at_itable(iclass, iface_method->itable_index(), CHECK);
  }
  if (target == nullptr) return;

  if (Atomic::cmpxchg(&ic_slot->cached_klass, (Klass*)nullptr, (Klass*)1) == nullptr) {
    ic_slot->cached_method = target;
    ic_slot->cached_jit_id = Atomic::load_acquire(&target->_wasm_jit_entry);
    Atomic::release_store(&ic_slot->cached_klass, recv_klass);
  }

  ZeroInterpreter::invoke_method(target, target->from_interpreted_entry(), thread);
}

extern "C" void wasm_invoke_dynamic(JavaThread* thread, Method* caller, uint32_t bci) {
  ConstantPool* cp = caller->constants();
  int raw_idx = Bytes::get_native_u4((address)(caller->code_base() + bci + 1));
  u4 index = cp->decode_invokedynamic_index(raw_idx);
  ResolvedIndyEntry* indy_info = cp->cache()->resolved_indy_entry_at(index);

  if (!indy_info->is_resolved()) {
    WasmJavaFrameAnchor anchor(thread);
    ThreadInVMfromJava tvm(thread);
    JavaThread* THREAD = thread;
    CallInfo info;
    constantPoolHandle pool(thread, cp);
    LinkResolver::resolve_invoke(info, Handle(), pool, raw_idx, Bytecodes::_invokedynamic, CHECK);
    cp->cache()->set_dynamic_call(info, index);
    indy_info = cp->cache()->resolved_indy_entry_at(index);
  }

  Method* target = indy_info->method();
  if (indy_info->has_appendix()) {
    oop appendix = cp->resolved_reference_from_indy(index);
    thread->zero_stack()->push(cast_from_oop<intptr_t>(appendix));
  }
  ZeroInterpreter::invoke_method(target, target->from_interpreted_entry(), thread);
}

extern "C" int32_t wasm_match_exception_handler(JavaThread* thread, Method* caller, uint32_t bci) {
  if (!thread->has_pending_exception()) return -1;
  oop exc = thread->pending_exception();
  if (exc == nullptr) return -1;

  u2 len = caller->exception_table_length();
  ExceptionTableElement* table = caller->exception_table_start();
  ConstantPool* cp = caller->constants();

  for (u2 i = 0; i < len; i++) {
    if (bci >= table[i].start_pc && bci < table[i].end_pc) {
      if (table[i].catch_type_index == 0) {
        return (int32_t)table[i].handler_pc;
      }
      WasmJavaFrameAnchor anchor(thread);
      ThreadInVMfromJava tvm(thread);
      JavaThread* THREAD = thread;
      HandleMark hm(thread);
      // Temporarily preserve and clear pending exception so klass_at can run
      Handle exc_h(thread, exc);
      thread->clear_pending_exception();
      Klass* catch_klass = cp->klass_at(table[i].catch_type_index, THREAD);
      if (HAS_PENDING_EXCEPTION) {
        // Error resolving catch class -> propagate new exception
        return -1;
      }
      thread->set_pending_exception(exc_h(), __FILE__, __LINE__);
      if (exc_h()->is_a(catch_klass)) {
        return (int32_t)table[i].handler_pc;
      }
    }
  }
  return -1;
}

extern "C" void wasm_clear_pending_exception(JavaThread* thread) {
  thread->clear_pending_exception();
}

extern "C" void wasm_athrow(JavaThread* thread, oopDesc* exc) {
  if (exc == nullptr) {
    wasm_throw_npe(thread);
    return;
  }
  thread->set_pending_exception(oop(exc), __FILE__, __LINE__);
}

static const int WASM_MAX_LOCKS = 256;
static __thread BasicLock tls_locks[WASM_MAX_LOCKS];
static __thread oopDesc*  tls_lock_objs[WASM_MAX_LOCKS];
static __thread int       tls_lock_sp = 0;

extern "C" void wasm_monitorenter(JavaThread* thread, oopDesc* obj) {
  if (obj == nullptr) {
    wasm_throw_npe(thread);
    return;
  }
  guarantee(tls_lock_sp < WASM_MAX_LOCKS, "WasmJIT monitor lock stack overflow");
  int idx = tls_lock_sp++;
  tls_lock_objs[idx] = obj;
  WasmJavaFrameAnchor anchor(thread);
  ThreadInVMfromJava tvm(thread);
  JavaThread* THREAD = thread;
  ObjectSynchronizer::enter(Handle(thread, oop(obj)), &tls_locks[idx], thread);
}

extern "C" void wasm_monitorexit(JavaThread* thread, oopDesc* obj) {
  if (obj == nullptr) {
    wasm_throw_npe(thread);
    return;
  }
  for (int i = tls_lock_sp - 1; i >= 0; i--) {
    if (tls_lock_objs[i] == obj) {
      WasmJavaFrameAnchor anchor(thread);
      ThreadInVMfromJava tvm(thread);
      ObjectSynchronizer::exit(oop(obj), &tls_locks[i], thread);
      if (i == tls_lock_sp - 1) {
        tls_lock_sp--;
      } else {
        tls_lock_objs[i] = nullptr;
      }
      return;
    }
  }
}

extern "C" float wasm_frem(float a, float b) {
  return fmodf(a, b);
}

extern "C" double wasm_drem(double a, double b) {
  return fmod(a, b);
}

int32_t WasmRuntimeHelpers::throw_npe_idx()               { return (int32_t)(uintptr_t)&wasm_throw_npe; }
int32_t WasmRuntimeHelpers::throw_aioobe_idx()            { return (int32_t)(uintptr_t)&wasm_throw_aioobe; }
int32_t WasmRuntimeHelpers::aastore_check_idx()           { return (int32_t)(uintptr_t)&wasm_aastore_check; }
int32_t WasmRuntimeHelpers::initialize_klass_idx()        { return (int32_t)(uintptr_t)&wasm_initialize_klass; }
int32_t WasmRuntimeHelpers::new_slowpath_idx()            { return (int32_t)(uintptr_t)&wasm_new_slowpath; }
int32_t WasmRuntimeHelpers::newarray_slowpath_idx()       { return (int32_t)(uintptr_t)&wasm_newarray_slowpath; }
int32_t WasmRuntimeHelpers::anewarray_slowpath_idx()      { return (int32_t)(uintptr_t)&wasm_anewarray_slowpath; }
int32_t WasmRuntimeHelpers::instanceof_idx()              { return (int32_t)(uintptr_t)&wasm_instanceof; }
int32_t WasmRuntimeHelpers::checkcast_idx()               { return (int32_t)(uintptr_t)&wasm_checkcast; }

int32_t WasmRuntimeHelpers::call_interpreter_idx()        { return (int32_t)(uintptr_t)&wasm_call_interpreter; }
int32_t WasmRuntimeHelpers::resolve_jit_entry_idx()       { return (int32_t)(uintptr_t)&wasm_resolve_jit_entry; }
int32_t WasmRuntimeHelpers::ic_miss_handler_idx()         { return (int32_t)(uintptr_t)&wasm_ic_miss_handler; }
int32_t WasmRuntimeHelpers::invoke_dynamic_idx()          { return (int32_t)(uintptr_t)&wasm_invoke_dynamic; }
int32_t WasmRuntimeHelpers::match_exception_handler_idx() { return (int32_t)(uintptr_t)&wasm_match_exception_handler; }
int32_t WasmRuntimeHelpers::clear_pending_exception_idx() { return (int32_t)(uintptr_t)&wasm_clear_pending_exception; }
int32_t WasmRuntimeHelpers::athrow_idx()                  { return (int32_t)(uintptr_t)&wasm_athrow; }
int32_t WasmRuntimeHelpers::monitorenter_idx()            { return (int32_t)(uintptr_t)&wasm_monitorenter; }
int32_t WasmRuntimeHelpers::monitorexit_idx()             { return (int32_t)(uintptr_t)&wasm_monitorexit; }
int32_t WasmRuntimeHelpers::frem_idx()                    { return (int32_t)(uintptr_t)&wasm_frem; }
int32_t WasmRuntimeHelpers::drem_idx()                    { return (int32_t)(uintptr_t)&wasm_drem; }

uintptr_t WasmRuntimeHelpers::card_table_base() {
  BarrierSet* bs = BarrierSet::barrier_set();
  if (bs != nullptr && bs->is_a(BarrierSet::CardTableBarrierSet)) {
    CardTableBarrierSet* ctbs = barrier_set_cast<CardTableBarrierSet>(bs);
    return (uintptr_t)ctbs->card_table()->byte_map_base();
  }
  return 0;
}

uint32_t WasmRuntimeHelpers::card_shift() {
  return CardTable::card_shift();
}

uint8_t WasmRuntimeHelpers::dirty_card_val() {
  return (uint8_t)CardTable::dirty_card_val();
}
