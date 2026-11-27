#include "precompiled.hpp"
#include "memory/universe.hpp"
#include "oops/arrayOop.hpp"
#include "oops/constantPool.inline.hpp"
#include "oops/cpCache.hpp"
#include "oops/instanceKlass.inline.hpp"
#include "oops/klass.inline.hpp"
#include "oops/markWord.hpp"
#include "oops/method.inline.hpp"
#include "runtime/javaThread.hpp"
#include "runtime/os.hpp"
#include "runtime/safepointMechanism.hpp"
#include "runtime/signature.hpp"
#include "utilities/bytes.hpp"
#include "wasm_jit/wasmCodegen.hpp"
#include "wasm_jit/wasmRuntimeHelpers.hpp"
#include "wasm_jit/wasmShadowStack.hpp"

#include <string.h>

static inline int16_t cg_s16(const uint8_t* p) {
  return (int16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static inline uint16_t cg_u16(const uint8_t* p) {
  return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static inline int32_t cg_s32(const uint8_t* p) {
  return (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
                   ((uint32_t)p[2] << 8)  |  (uint32_t)p[3]);
}

static int type_slot_index(WasmValType t) {
  switch (t) {
    case WASM_TYPE_I32: return 0;
    case WASM_TYPE_I64: return 1;
    case WASM_TYPE_F32: return 2;
    case WASM_TYPE_F64: return 3;
    default:            return 0;
  }
}

WasmCodegen::WasmCodegen(const WasmMethodIR& ir, WasmByteBuffer& out_code)
  : _ir(ir),
    _code(out_code),
    _next_local(3), // 0=$thread, 1=$method, 2=$args_ptr
    _decls(nullptr),
    _num_decls(0),
    _cap_decls(0) {
  size_t jl_cnt = (size_t)ir.max_locals() * 5;
  size_t sl_cnt = (size_t)(ir.max_stack() + 4) * 4;
  _jvm_locals = (uint32_t*)os::malloc(jl_cnt * sizeof(uint32_t), mtCompiler);
  _stack_locals = (uint32_t*)os::malloc(sl_cnt * sizeof(uint32_t), mtCompiler);
  for (size_t i = 0; i < jl_cnt; i++) _jvm_locals[i] = UINT32_MAX;
  for (size_t i = 0; i < sl_cnt; i++) _stack_locals[i] = UINT32_MAX;

  _pc_local = alloc_local(WASM_TYPE_I32);
  for (int i = 0; i < 4; i++) _tmp_i32[i] = alloc_local(WASM_TYPE_I32);
  for (int i = 0; i < 2; i++) _tmp_i64[i] = alloc_local(WASM_TYPE_I64);
  for (int i = 0; i < 2; i++) _tmp_f32[i] = alloc_local(WASM_TYPE_F32);
  for (int i = 0; i < 2; i++) _tmp_f64[i] = alloc_local(WASM_TYPE_F64);

  _oop_sp_local = UINT32_MAX;
  _num_oop_locals = 0;
  _num_oop_slots = 0;
  _oop_local_slot = nullptr;
  if (ir.has_oops()) {
    if (ir.max_locals() > 0) {
      _oop_local_slot = (uint32_t*)os::malloc(ir.max_locals() * sizeof(uint32_t), mtCompiler);
      for (uint16_t k = 0; k < ir.max_locals(); k++) {
        if (ir.local_is_oop(k)) {
          _oop_local_slot[k] = _num_oop_locals++;
        } else {
          _oop_local_slot[k] = UINT32_MAX;
        }
      }
    }
    _num_oop_slots = _num_oop_locals + ir.max_stack();
    if (_num_oop_slots > 0) {
      _oop_sp_local = alloc_local(WASM_TYPE_I32);
    }
  }
}

WasmCodegen::~WasmCodegen() {
  if (_jvm_locals) os::free(_jvm_locals);
  if (_stack_locals) os::free(_stack_locals);
  if (_decls) os::free(_decls);
  if (_oop_local_slot) os::free(_oop_local_slot);
}

uint32_t WasmCodegen::alloc_local(WasmValType type) {
  uint32_t idx = _next_local++;
  if (_num_decls > 0 && _decls[_num_decls - 1].type == type) {
    _decls[_num_decls - 1].count++;
  } else {
    if (_num_decls >= _cap_decls) {
      uint32_t next_cap = _cap_decls == 0 ? 16 : _cap_decls * 2;
      _decls = (WasmLocalDecl*)os::realloc(_decls, next_cap * sizeof(WasmLocalDecl), mtCompiler);
      _cap_decls = next_cap;
    }
    _decls[_num_decls].count = 1;
    _decls[_num_decls].type = type;
    _num_decls++;
  }
  return idx;
}

uint32_t WasmCodegen::jvm_local(uint16_t idx, WasmValType type) {
  size_t pos = (size_t)idx * 5 + type_slot_index(type);
  if (_jvm_locals[pos] == UINT32_MAX) {
    _jvm_locals[pos] = alloc_local(type);
  }
  return _jvm_locals[pos];
}

uint32_t WasmCodegen::jvm_oop_local(uint16_t idx) {
  size_t pos = (size_t)idx * 5 + 4;
  if (_jvm_locals[pos] == UINT32_MAX) {
    _jvm_locals[pos] = alloc_local(WASM_TYPE_I32);
  }
  return _jvm_locals[pos];
}

uint32_t WasmCodegen::stack_local(uint16_t slot, WasmValType type) {
  size_t pos = (size_t)slot * 4 + type_slot_index(type);
  if (_stack_locals[pos] == UINT32_MAX) {
    _stack_locals[pos] = alloc_local(type);
  }
  return _stack_locals[pos];
}

void WasmCodegen::emit_prologue() {
  if (_num_oop_slots > 0) {
    uint32_t oop_sp_off = (uint32_t)in_bytes(JavaThread::wasm_oop_sp_offset());
    // $old_sp = thread->_wasm_oop_sp
    _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
    _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(oop_sp_off);
    _code.write_u8(0x22); _code.write_u32_leb(_oop_sp_local); // local.tee $old_sp
    // memory.fill($old_sp, 0, _num_oop_slots * 4)
    _code.write_u8(0x41); _code.write_s32_leb(0);
    _code.write_u8(0x41); _code.write_s32_leb((int32_t)(_num_oop_slots * 4));
    _code.write_u8(0xFC); _code.write_u32_leb(11); _code.write_u8(0x00); // memory.fill mem=0
    // thread->_wasm_oop_sp = $old_sp + _num_oop_slots * 4
    _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
    _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
    _code.write_u8(0x41); _code.write_s32_leb((int32_t)(_num_oop_slots * 4));
    _code.write_u8(0x6A); // i32.add
    _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(oop_sp_off);

    // Zero-init all oop JVM locals so spilling is always safe
    for (uint16_t k = 0; k < _ir.max_locals(); k++) {
      if (_oop_local_slot[k] != UINT32_MAX) {
        _code.write_u8(0x41); _code.write_s32_leb(0);
        _code.write_u8(0x21); _code.write_u32_leb(jvm_oop_local(k));
      }
    }
  }

  Method* m = _ir.method();
  int num_params = m->size_of_parameters();
  if (num_params == 0) return;

  int slot = 0;
  if (!m->is_static()) {
    // slot 0 = 'this' (oop -> i32)
    uint32_t off = (uint32_t)((num_params - 1 - slot) * 4);
    _code.write_u8(0x20); _code.write_u32_leb(2); // local.get $args_ptr
    _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(off); // i32.load
    _code.write_u8(0x21); _code.write_u32_leb(jvm_oop_local(0));
    slot++;
  }

  for (SignatureStream ss(m->signature()); !ss.at_return_type(); ss.next()) {
    BasicType bt = ss.type();
    if (bt == T_LONG) {
      uint32_t off = (uint32_t)((num_params - 2 - slot) * 4);
      _code.write_u8(0x20); _code.write_u32_leb(2);
      _code.write_u8(0x29); _code.write_u32_leb(2); _code.write_u32_leb(off); // i64.load align=4
      _code.write_u8(0x21); _code.write_u32_leb(jvm_local(slot, WASM_TYPE_I64));
      slot += 2;
    } else if (bt == T_DOUBLE) {
      uint32_t off = (uint32_t)((num_params - 2 - slot) * 4);
      _code.write_u8(0x20); _code.write_u32_leb(2);
      _code.write_u8(0x2B); _code.write_u32_leb(2); _code.write_u32_leb(off); // f64.load align=4
      _code.write_u8(0x21); _code.write_u32_leb(jvm_local(slot, WASM_TYPE_F64));
      slot += 2;
    } else if (bt == T_FLOAT) {
      uint32_t off = (uint32_t)((num_params - 1 - slot) * 4);
      _code.write_u8(0x20); _code.write_u32_leb(2);
      _code.write_u8(0x2A); _code.write_u32_leb(2); _code.write_u32_leb(off); // f32.load
      _code.write_u8(0x21); _code.write_u32_leb(jvm_local(slot, WASM_TYPE_F32));
      slot += 1;
    } else {
      uint32_t off = (uint32_t)((num_params - 1 - slot) * 4);
      _code.write_u8(0x20); _code.write_u32_leb(2);
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(off); // i32.load
      uint32_t dst = (bt == T_OBJECT || bt == T_ARRAY) ? jvm_oop_local(slot) : jvm_local(slot, WASM_TYPE_I32);
      _code.write_u8(0x21); _code.write_u32_leb(dst);
      slot += 1;
    }
  }

  if (m->is_synchronized()) {
    emit_spill_oops(nullptr, 0);
    _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
    if (m->is_static()) {
      InstanceKlass* ik = m->method_holder();
      _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ik);
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Klass::java_mirror_offset()));
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
    } else {
      _code.write_u8(0x20); _code.write_u32_leb(jvm_local(0, WASM_TYPE_I32));
    }
    _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::monitorenter_idx());
    _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
    emit_reload_oops(nullptr, 0);
  }
}

void WasmCodegen::emit_return_epilogue(uint8_t return_op) {
  Method* m = _ir.method();
  int num_params = m->size_of_parameters();
  BasicType rtype = m->result_type();
  int result_slots = type2size[rtype];
  int32_t new_sp_off = (num_params - result_slots) * 4;

  if (result_slots == 1) {
    if (return_op == 0xAE) { // freturn
      _code.write_u8(0x21); _code.write_u32_leb(_tmp_f32[0]);
      _code.write_u8(0x20); _code.write_u32_leb(2); // $args_ptr
      if (new_sp_off != 0) {
        _code.write_u8(0x41); _code.write_s32_leb(new_sp_off);
        _code.write_u8(0x6A); // i32.add
      }
      _code.write_u8(0x20); _code.write_u32_leb(_tmp_f32[0]);
      _code.write_u8(0x38); _code.write_u32_leb(2); _code.write_u32_leb(0); // f32.store offset=0
    } else {
      // ireturn / areturn
      if (rtype == T_BOOLEAN) {
        _code.write_u8(0x41); _code.write_s32_leb(1);
        _code.write_u8(0x71); // i32.and
      } else if (rtype == T_BYTE) {
        _code.write_u8(0xC0); // i32.extend8_s
      } else if (rtype == T_CHAR) {
        _code.write_u8(0x41); _code.write_s32_leb(0xFFFF);
        _code.write_u8(0x71); // i32.and
      } else if (rtype == T_SHORT) {
        _code.write_u8(0xC1); // i32.extend16_s
      }
      _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
      _code.write_u8(0x20); _code.write_u32_leb(2); // $args_ptr
      if (new_sp_off != 0) {
        _code.write_u8(0x41); _code.write_s32_leb(new_sp_off);
        _code.write_u8(0x6A); // i32.add
      }
      _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
      _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(0); // i32.store offset=0
    }
  } else if (result_slots == 2) {
    if (return_op == 0xAF) { // dreturn
      _code.write_u8(0x21); _code.write_u32_leb(_tmp_f64[0]);
      _code.write_u8(0x20); _code.write_u32_leb(2); // $args_ptr
      if (new_sp_off != 0) {
        _code.write_u8(0x41); _code.write_s32_leb(new_sp_off);
        _code.write_u8(0x6A); // i32.add
      }
      _code.write_u8(0x20); _code.write_u32_leb(_tmp_f64[0]);
      _code.write_u8(0x39); _code.write_u32_leb(2); _code.write_u32_leb(0); // f64.store align=4 offset=0
    } else { // lreturn
      _code.write_u8(0x21); _code.write_u32_leb(_tmp_i64[0]);
      _code.write_u8(0x20); _code.write_u32_leb(2); // $args_ptr
      if (new_sp_off != 0) {
        _code.write_u8(0x41); _code.write_s32_leb(new_sp_off);
        _code.write_u8(0x6A); // i32.add
      }
      _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[0]);
      _code.write_u8(0x37); _code.write_u32_leb(2); _code.write_u32_leb(0); // i64.store align=4 offset=0
    }
  }

  // Unlock monitor if ACC_SYNCHRONIZED (note: return value is already stored on ZeroStack)
  if (m->is_synchronized()) {
    _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
    if (m->is_static()) {
      InstanceKlass* ik = m->method_holder();
      _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ik);
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Klass::java_mirror_offset()));
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
    } else {
      _code.write_u8(0x20); _code.write_u32_leb(jvm_local(0, WASM_TYPE_I32));
    }
    _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::monitorexit_idx());
    _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
  }

  // Restore GC shadow stack pointer if reserved
  if (_num_oop_slots > 0) {
    uint32_t oop_sp_off = (uint32_t)in_bytes(JavaThread::wasm_oop_sp_offset());
    _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
    _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
    _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(oop_sp_off);
  }

  // Update thread->zero_stack()->_sp = args_ptr + new_sp_off
  uint32_t sp_off = (uint32_t)(in_bytes(JavaThread::zero_stack_offset()) + in_bytes(ZeroStack::sp_offset()));
  _code.write_u8(0x20); _code.write_u32_leb(0); // local.get $thread
  _code.write_u8(0x20); _code.write_u32_leb(2); // local.get $args_ptr
  if (new_sp_off != 0) {
    _code.write_u8(0x41); _code.write_s32_leb(new_sp_off);
    _code.write_u8(0x6A); // i32.add
  }
  _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(sp_off); // i32.store
  _code.write_u8(0x0F); // return
}

void WasmCodegen::emit_spill_stack(const WasmSlotType* stack, int32_t sp) {
  for (int32_t i = sp - 1; i >= 0; i--) {
    if (stack[i] == SLOT_TOP) continue;
    WasmValType vt = slot_to_wasm_type(stack[i]);
    _code.write_u8(0x21); _code.write_u32_leb(stack_local((uint16_t)i, vt));
  }
}

void WasmCodegen::emit_reload_stack(const WasmSlotType* stack, int32_t sp) {
  for (int32_t i = 0; i < sp; i++) {
    if (stack[i] == SLOT_TOP) continue;
    WasmValType vt = slot_to_wasm_type(stack[i]);
    _code.write_u8(0x20); _code.write_u32_leb(stack_local((uint16_t)i, vt));
  }
}

void WasmCodegen::emit_spill_oops(const WasmSlotType* stack, int32_t sp) {
  if (_num_oop_slots == 0) return;
  for (uint16_t k = 0; k < _ir.max_locals(); k++) {
    if (_oop_local_slot[k] != UINT32_MAX) {
      _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
      _code.write_u8(0x20); _code.write_u32_leb(jvm_oop_local(k));
      _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(_oop_local_slot[k] * 4);
    }
  }
  for (int32_t s = 0; s < _ir.max_stack(); s++) {
    uint32_t slot_off = (_num_oop_locals + (uint32_t)s) * 4;
    if (s < sp && stack[s] == SLOT_OOP) {
      _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
      _code.write_u8(0x20); _code.write_u32_leb(stack_local((uint16_t)s, WASM_TYPE_I32));
      _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(slot_off);
    } else {
      // Zero any dead/non-oop stack slot (including s >= sp) so stale oops are never scanned
      _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
      _code.write_u8(0x41); _code.write_s32_leb(0);
      _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(slot_off);
    }
  }
}

void WasmCodegen::emit_reload_oops(const WasmSlotType* stack, int32_t sp) {
  if (_num_oop_slots == 0) return;
  for (uint16_t k = 0; k < _ir.max_locals(); k++) {
    if (_oop_local_slot[k] != UINT32_MAX) {
      _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(_oop_local_slot[k] * 4);
      _code.write_u8(0x21); _code.write_u32_leb(jvm_oop_local(k));
    }
  }
  for (int32_t s = 0; s < sp; s++) {
    if (stack[s] == SLOT_OOP) {
      uint32_t slot_off = (_num_oop_locals + (uint32_t)s) * 4;
      _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(slot_off);
      _code.write_u8(0x21); _code.write_u32_leb(stack_local((uint16_t)s, WASM_TYPE_I32));
    }
  }
}

void WasmCodegen::emit_safepoint_poll(uint32_t target_blk, uint32_t current_blk, const WasmSlotType* stack, int32_t sp) {
  if (target_blk > current_blk) return; // Only poll on backward branches
  uint32_t poll_off = (uint32_t)in_bytes(JavaThread::polling_word_offset());
  _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
  _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(poll_off);
  _code.write_u8(0x41); _code.write_s32_leb((int32_t)SafepointMechanism::poll_bit());
  _code.write_u8(0x71); // i32.and
  _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID); // if (poll & poll_bit != 0)
  emit_spill_oops(stack, sp);
  _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
  _code.write_u8(0x41); _code.write_s32_leb(WasmShadowStack::safepoint_slowpath_fn_idx());
  _code.write_u8(0x11); _code.write_u32_leb(1); _code.write_u32_leb(0); // call_indirect type=1 table=0
  emit_reload_oops(stack, sp);
  _code.write_u8(0x0B); // end if
}

void WasmCodegen::emit_exception_unwind() {
  Method* m = _ir.method();
  if (m->is_synchronized()) {
    _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
    if (m->is_static()) {
      InstanceKlass* ik = m->method_holder();
      _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ik);
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Klass::java_mirror_offset()));
      _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
    } else {
      _code.write_u8(0x20); _code.write_u32_leb(jvm_local(0, WASM_TYPE_I32));
    }
    _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::monitorexit_idx());
    _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
  }
  if (_num_oop_slots > 0) {
    uint32_t oop_sp_off = (uint32_t)in_bytes(JavaThread::wasm_oop_sp_offset());
    _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
    _code.write_u8(0x20); _code.write_u32_leb(_oop_sp_local);
    _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(oop_sp_off);
  }
  int32_t new_sp_off = m->size_of_parameters() * 4;
  uint32_t sp_off = (uint32_t)(in_bytes(JavaThread::zero_stack_offset()) + in_bytes(ZeroStack::sp_offset()));
  _code.write_u8(0x20); _code.write_u32_leb(0);
  _code.write_u8(0x20); _code.write_u32_leb(2);
  if (new_sp_off != 0) {
    _code.write_u8(0x41); _code.write_s32_leb(new_sp_off);
    _code.write_u8(0x6A);
  }
  _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(sp_off);
  _code.write_u8(0x0F); // return
}

void WasmCodegen::emit_exception_or_unwind(uint32_t bci, uint32_t dispatch_depth, bool is_single_block, uint32_t extra_if_depth) {
  Method* m = _ir.method();
  if (!m->has_exception_handler() || is_single_block) {
    emit_exception_unwind();
    return;
  }

  // Check if any ExceptionTableElement covers this bci
  u2 et_len = m->exception_table_length();
  ExceptionTableElement* et = m->exception_table_start();
  bool any_covers = false;
  for (u2 i = 0; i < et_len; i++) {
    if (bci >= et[i].start_pc && bci < et[i].end_pc) {
      any_covers = true;
      break;
    }
  }
  if (!any_covers) {
    emit_exception_unwind();
    return;
  }

  // Call wasm_match_exception_handler(thread, method, bci) -> _tmp_i32[3]
  _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
  _code.write_u8(0x20); _code.write_u32_leb(1); // $method
  _code.write_u8(0x41); _code.write_s32_leb((int32_t)bci);
  _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::match_exception_handler_idx());
  _code.write_u8(0x11); _code.write_u32_leb(4); _code.write_u32_leb(0); // (i32,i32,i32)->i32
  _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[3]); // handler_pc
  _code.write_u8(0x41); _code.write_s32_leb(0);
  _code.write_u8(0x48); // i32.lt_s (handler_pc < 0)
  _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
  emit_exception_unwind();
  _code.write_u8(0x05); // else: matched handler_pc >= 0
  // Push pending_exception oop into stack_local(0, WASM_TYPE_I32) and clear it
  uint32_t pe_off = (uint32_t)in_bytes(ThreadShadow::pending_exception_offset());
  _code.write_u8(0x20); _code.write_u32_leb(0);
  _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(pe_off);
  _code.write_u8(0x21); _code.write_u32_leb(stack_local(0, WASM_TYPE_I32));
  _code.write_u8(0x20); _code.write_u32_leb(0);
  _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::clear_pending_exception_idx());
  _code.write_u8(0x11); _code.write_u32_leb(1); _code.write_u32_leb(0);

  // Reload local oops in case throwing/matching the exception triggered GC
  emit_reload_oops(nullptr, 0);

  for (u2 i = 0; i < et_len; i++) {
    if (bci < et[i].start_pc || bci >= et[i].end_pc) continue;
    uint16_t hpc = et[i].handler_pc;
    uint32_t h_blk = _ir.block_at_bci(hpc);
    _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[3]);
    _code.write_u8(0x41); _code.write_s32_leb((int32_t)hpc);
    _code.write_u8(0x46); // i32.eq
    _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
    emit_branch_to(h_blk, dispatch_depth + extra_if_depth + 2, is_single_block);
    _code.write_u8(0x0B);
  }
  emit_exception_unwind();
  _code.write_u8(0x0B);
}

void WasmCodegen::emit_check_pending_exception(uint32_t bci, uint32_t dispatch_depth, bool is_single_block, uint32_t outer_if_depth) {
  uint32_t pe_off = (uint32_t)in_bytes(ThreadShadow::pending_exception_offset());
  _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
  _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(pe_off);
  _code.write_u8(0x41); _code.write_s32_leb(0);
  _code.write_u8(0x47); // i32.ne
  _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
  emit_exception_or_unwind(bci, dispatch_depth, is_single_block, outer_if_depth + 1);
  _code.write_u8(0x0B);
}

void WasmCodegen::emit_null_check(uint32_t obj_local, uint32_t bci, uint32_t dispatch_depth, bool is_single_block) {
  _code.write_u8(0x20); _code.write_u32_leb(obj_local);
  _code.write_u8(0x45); // i32.eqz
  _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
  emit_spill_oops(nullptr, 0);
  _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
  _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::throw_npe_idx());
  _code.write_u8(0x11); _code.write_u32_leb(1); _code.write_u32_leb(0);
  emit_exception_or_unwind(bci, dispatch_depth, is_single_block, 1);
  _code.write_u8(0x0B);
}

void WasmCodegen::emit_bounds_check(uint32_t arr_local, uint32_t idx_local, uint32_t bci, uint32_t dispatch_depth, bool is_single_block) {
  _code.write_u8(0x20); _code.write_u32_leb(idx_local);
  _code.write_u8(0x20); _code.write_u32_leb(arr_local);
  _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)arrayOopDesc::length_offset_in_bytes());
  _code.write_u8(0x4F); // i32.ge_u
  _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
  emit_spill_oops(nullptr, 0);
  _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
  _code.write_u8(0x20); _code.write_u32_leb(idx_local);
  _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::throw_aioobe_idx());
  _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
  emit_exception_or_unwind(bci, dispatch_depth, is_single_block, 1);
  _code.write_u8(0x0B);
}

void WasmCodegen::emit_card_barrier(uint32_t obj_local) {
  uintptr_t base = WasmRuntimeHelpers::card_table_base();
  if (base == 0) return;
  _code.write_u8(0x41); _code.write_s32_leb((int32_t)base);
  _code.write_u8(0x20); _code.write_u32_leb(obj_local);
  _code.write_u8(0x41); _code.write_s32_leb((int32_t)WasmRuntimeHelpers::card_shift());
  _code.write_u8(0x76); // i32.shr_u
  _code.write_u8(0x6A); // i32.add
  _code.write_u8(0x41); _code.write_s32_leb((int32_t)WasmRuntimeHelpers::dirty_card_val());
  _code.write_u8(0x3A); _code.write_u32_leb(0); _code.write_u32_leb(0); // i32.store8
}

void WasmCodegen::emit_branch_to(uint32_t target_blk, uint32_t dispatch_depth, bool is_single_block) {
  if (is_single_block) return;
  _code.write_u8(0x41); _code.write_s32_leb((int32_t)target_blk);
  _code.write_u8(0x21); _code.write_u32_leb(_pc_local);
  _code.write_u8(0x0C); _code.write_u32_leb(dispatch_depth); // br $dispatch
}

bool WasmCodegen::emit_block(uint32_t blk_idx, uint32_t dispatch_depth, bool is_single_block) {
  const WasmBasicBlock& blk = _ir.block(blk_idx);
  if (blk.entry_stack_height < 0) {
    // Unreachable dead block
    _code.write_u8(0x00); // unreachable
    return true;
  }

  WasmSlotType* stack = (WasmSlotType*)os::malloc((_ir.max_stack() + 4) * sizeof(WasmSlotType), mtCompiler);
  int32_t sp = blk.entry_stack_height;
  if (sp > 0) {
    memcpy(stack, blk.entry_stack, sp * sizeof(WasmSlotType));
    emit_reload_stack(stack, sp);
  }

  const uint8_t* code = _ir.code();
  ConstantPool* cp = _ir.method()->constants();
  uint32_t bci = blk.start_bci;
  bool terminated = false;

  auto emit_array_load = [&](BasicType bt, uint8_t load_op, uint32_t align, WasmSlotType res_type, bool is_64) {
    // stack: ..., arr(i32), idx(i32)
    _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[1]); // idx
    _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // arr
    emit_null_check(_tmp_i32[0], bci, dispatch_depth, is_single_block);
    emit_bounds_check(_tmp_i32[0], _tmp_i32[1], bci, dispatch_depth, is_single_block);
    // address = arr + idx * elem_size
    int shift = (bt == T_BYTE || bt == T_BOOLEAN) ? 0 : (bt == T_CHAR || bt == T_SHORT) ? 1 : (bt == T_LONG || bt == T_DOUBLE) ? 3 : 2;
    _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
    _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
    if (shift > 0) {
      _code.write_u8(0x41); _code.write_s32_leb(shift);
      _code.write_u8(0x74); // i32.shl
    }
    _code.write_u8(0x6A); // i32.add
    _code.write_u8(load_op); _code.write_u32_leb(align); _code.write_u32_leb((uint32_t)arrayOopDesc::base_offset_in_bytes(bt));
    sp -= 2;
    stack[sp++] = res_type;
    if (is_64) stack[sp++] = SLOT_TOP;
  };

  auto emit_array_store = [&](BasicType bt, uint8_t store_op, uint32_t align, WasmValType val_wt, bool is_64) {
    // stack: ..., arr(i32), idx(i32), val
    uint32_t val_tmp = (val_wt == WASM_TYPE_I64) ? _tmp_i64[0] :
                       (val_wt == WASM_TYPE_F32) ? _tmp_f32[0] :
                       (val_wt == WASM_TYPE_F64) ? _tmp_f64[0] : _tmp_i32[2];
    _code.write_u8(0x21); _code.write_u32_leb(val_tmp);
    _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[1]); // idx
    _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // arr
    emit_null_check(_tmp_i32[0], bci, dispatch_depth, is_single_block);
    emit_bounds_check(_tmp_i32[0], _tmp_i32[1], bci, dispatch_depth, is_single_block);
    // address = arr + idx * elem_size
    int shift = (bt == T_BYTE || bt == T_BOOLEAN) ? 0 : (bt == T_CHAR || bt == T_SHORT) ? 1 : (bt == T_LONG || bt == T_DOUBLE) ? 3 : 2;
    _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
    _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
    if (shift > 0) {
      _code.write_u8(0x41); _code.write_s32_leb(shift);
      _code.write_u8(0x74);
    }
    _code.write_u8(0x6A); // i32.add
    _code.write_u8(0x20); _code.write_u32_leb(val_tmp);
    _code.write_u8(store_op); _code.write_u32_leb(align); _code.write_u32_leb((uint32_t)arrayOopDesc::base_offset_in_bytes(bt));
    sp -= (is_64 ? 4 : 3);
  };

  while (bci < blk.end_bci) {
    uint8_t op = wasm_read_normalized_opcode(code, bci);
    uint32_t len = 1;

    switch (op) {
      case 0x00: break; // nop
      case 0x01: // aconst_null
        _code.write_u8(0x41); _code.write_s32_leb(0);
        stack[sp++] = SLOT_OOP;
        break;
      case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x07: case 0x08:
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)op - 0x03);
        stack[sp++] = SLOT_INT;
        break;
      case 0x09: case 0x0A:
        _code.write_u8(0x42); _code.write_s64_leb((int64_t)(op - 0x09));
        stack[sp++] = SLOT_LONG; stack[sp++] = SLOT_TOP;
        break;
      case 0x0B: case 0x0C: case 0x0D:
        _code.write_u8(0x43); _code.write_f32((float)(op - 0x0B));
        stack[sp++] = SLOT_FLOAT;
        break;
      case 0x0E: case 0x0F:
        _code.write_u8(0x44); _code.write_f64((double)(op - 0x0E));
        stack[sp++] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP;
        break;
      case 0x10: // bipush
        _code.write_u8(0x41); _code.write_s32_leb((int8_t)code[bci + 1]);
        stack[sp++] = SLOT_INT;
        len = 2;
        break;
      case 0x11: // sipush
        _code.write_u8(0x41); _code.write_s32_leb(cg_s16(code + bci + 1));
        stack[sp++] = SLOT_INT;
        len = 3;
        break;
      case 0x12: case 0x13: {
        uint16_t idx = (op == 0x12) ? code[bci + 1] : cg_u16(code + bci + 1);
        constantTag tag = cp->tag_at(idx);
        if (tag.is_float()) {
          _code.write_u8(0x43); _code.write_f32(cp->float_at(idx));
          stack[sp++] = SLOT_FLOAT;
        } else if (tag.is_klass()) {
          Klass* k = cp->resolved_klass_at(idx);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)k);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Klass::java_mirror_offset()));
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
          stack[sp++] = SLOT_OOP;
        } else if (tag.is_string()) {
          int obj_idx = cp->cp_to_object_index(idx);
          uint32_t rr_off = (uint32_t)in_bytes(ConstantPoolCache::resolved_references_offset());
          uint32_t elem_off = (uint32_t)(arrayOopDesc::base_offset_in_bytes(T_OBJECT) + obj_idx * sizeof(oop));
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)cp->cache());
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(rr_off);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(elem_off);
          stack[sp++] = SLOT_OOP;
        } else {
          _code.write_u8(0x41); _code.write_s32_leb(cp->int_at(idx));
          stack[sp++] = SLOT_INT;
        }
        len = (op == 0x12) ? 2 : 3;
        break;
      }
      case Bytecodes::_fast_aldc:
      case Bytecodes::_fast_aldc_w: {
        uint16_t obj_idx = (op == Bytecodes::_fast_aldc) ? code[bci + 1] : Bytes::get_native_u2((address)(code + bci + 1));
        uint32_t rr_off = (uint32_t)in_bytes(ConstantPoolCache::resolved_references_offset());
        uint32_t elem_off = (uint32_t)(arrayOopDesc::base_offset_in_bytes(T_OBJECT) + obj_idx * sizeof(oop));
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)cp->cache());
        _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(rr_off);
        _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
        _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(elem_off);
        stack[sp++] = SLOT_OOP;
        len = (op == Bytecodes::_fast_aldc) ? 2 : 3;
        break;
      }
      case 0x14: {
        uint16_t idx = cg_u16(code + bci + 1);
        constantTag tag = cp->tag_at(idx);
        if (tag.is_double()) {
          _code.write_u8(0x44); _code.write_f64(cp->double_at(idx));
          stack[sp++] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP;
        } else {
          _code.write_u8(0x42); _code.write_s64_leb(cp->long_at(idx));
          stack[sp++] = SLOT_LONG; stack[sp++] = SLOT_TOP;
        }
        len = 3;
        break;
      }

      // Loads
      case 0x15:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_I32));
        stack[sp++] = SLOT_INT;
        len = 2;
        break;
      case 0x19:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_oop_local(code[bci + 1]));
        stack[sp++] = SLOT_OOP;
        len = 2;
        break;
      case 0x16:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_I64));
        stack[sp++] = SLOT_LONG; stack[sp++] = SLOT_TOP;
        len = 2;
        break;
      case 0x17:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_F32));
        stack[sp++] = SLOT_FLOAT;
        len = 2;
        break;
      case 0x18:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_F64));
        stack[sp++] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP;
        len = 2;
        break;
      case 0x1A: case 0x1B: case 0x1C: case 0x1D:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(op - 0x1A, WASM_TYPE_I32));
        stack[sp++] = SLOT_INT;
        break;
      case 0x1E: case 0x1F: case 0x20: case 0x21:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(op - 0x1E, WASM_TYPE_I64));
        stack[sp++] = SLOT_LONG; stack[sp++] = SLOT_TOP;
        break;
      case 0x22: case 0x23: case 0x24: case 0x25:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(op - 0x22, WASM_TYPE_F32));
        stack[sp++] = SLOT_FLOAT;
        break;
      case 0x26: case 0x27: case 0x28: case 0x29:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_local(op - 0x26, WASM_TYPE_F64));
        stack[sp++] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP;
        break;
      case 0x2A: case 0x2B: case 0x2C: case 0x2D:
        _code.write_u8(0x20); _code.write_u32_leb(jvm_oop_local(op - 0x2A));
        stack[sp++] = SLOT_OOP;
        break;

      // Array loads
      case 0x2E: emit_array_load(T_INT,    0x28, 2, SLOT_INT,    false); break;
      case 0x2F: emit_array_load(T_LONG,   0x29, 2, SLOT_LONG,   true);  break;
      case 0x30: emit_array_load(T_FLOAT,  0x2A, 2, SLOT_FLOAT,  false); break;
      case 0x31: emit_array_load(T_DOUBLE, 0x2B, 2, SLOT_DOUBLE, true);  break;
      case 0x32: emit_array_load(T_OBJECT, 0x28, 2, SLOT_OOP,    false); break;
      case 0x33: emit_array_load(T_BYTE,   0x2C, 0, SLOT_INT,    false); break;
      case 0x34: emit_array_load(T_CHAR,   0x2F, 1, SLOT_INT,    false); break;
      case 0x35: emit_array_load(T_SHORT,  0x2E, 1, SLOT_INT,    false); break;

      // Stores
      case 0x36:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_I32));
        sp--; len = 2;
        break;
      case 0x3A:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_oop_local(code[bci + 1]));
        sp--; len = 2;
        break;
      case 0x37:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_I64));
        sp -= 2; len = 2;
        break;
      case 0x38:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_F32));
        sp--; len = 2;
        break;
      case 0x39:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(code[bci + 1], WASM_TYPE_F64));
        sp -= 2; len = 2;
        break;
      case 0x3B: case 0x3C: case 0x3D: case 0x3E:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(op - 0x3B, WASM_TYPE_I32));
        sp--;
        break;
      case 0x3F: case 0x40: case 0x41: case 0x42:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(op - 0x3F, WASM_TYPE_I64));
        sp -= 2;
        break;
      case 0x43: case 0x44: case 0x45: case 0x46:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(op - 0x43, WASM_TYPE_F32));
        sp--;
        break;
      case 0x47: case 0x48: case 0x49: case 0x4A:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_local(op - 0x47, WASM_TYPE_F64));
        sp -= 2;
        break;
      case 0x4B: case 0x4C: case 0x4D: case 0x4E:
        _code.write_u8(0x21); _code.write_u32_leb(jvm_oop_local(op - 0x4B));
        sp--;
        break;

      // Array stores
      case 0x4F: emit_array_store(T_INT,    0x36, 2, WASM_TYPE_I32, false); break;
      case 0x50: emit_array_store(T_LONG,   0x37, 2, WASM_TYPE_I64, true);  break;
      case 0x51: emit_array_store(T_FLOAT,  0x38, 2, WASM_TYPE_F32, false); break;
      case 0x52: emit_array_store(T_DOUBLE, 0x39, 2, WASM_TYPE_F64, true);  break;
      case 0x53: { // aastore (arr, idx, val)
        int32_t old_sp = sp;
        emit_spill_stack(stack, old_sp);
        uint32_t arr_sl = stack_local((uint16_t)(old_sp - 3), WASM_TYPE_I32);
        uint32_t idx_sl = stack_local((uint16_t)(old_sp - 2), WASM_TYPE_I32);
        uint32_t val_sl = stack_local((uint16_t)(old_sp - 1), WASM_TYPE_I32);
        emit_null_check(arr_sl, bci, dispatch_depth, is_single_block);
        emit_bounds_check(arr_sl, idx_sl, bci, dispatch_depth, is_single_block);
        // Type check via wasm_aastore_check($thread, arr, val) with full oop spill/reload
        emit_spill_oops(stack, old_sp);
        _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
        _code.write_u8(0x20); _code.write_u32_leb(arr_sl);
        _code.write_u8(0x20); _code.write_u32_leb(val_sl);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::aastore_check_idx());
        _code.write_u8(0x11); _code.write_u32_leb(4); _code.write_u32_leb(0); // type 4: (i32,i32,i32)->i32
        _code.write_u8(0x45); // i32.eqz (0 => ArrayStoreException thrown)
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
        emit_exception_or_unwind(bci, dispatch_depth, is_single_block, 1);
        _code.write_u8(0x0B);
        emit_reload_oops(stack, old_sp);
        // Compute exact element address &arr[idx] in _tmp_i32[0] for store + card barrier
        _code.write_u8(0x20); _code.write_u32_leb(arr_sl);
        _code.write_u8(0x20); _code.write_u32_leb(idx_sl);
        _code.write_u8(0x41); _code.write_s32_leb(2);
        _code.write_u8(0x74); // i32.shl
        _code.write_u8(0x6A); // i32.add
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)arrayOopDesc::base_offset_in_bytes(T_OBJECT));
        _code.write_u8(0x6A); // i32.add
        _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[0]); // local.tee elem_addr
        _code.write_u8(0x20); _code.write_u32_leb(val_sl);
        _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(0);
        // Card-table write barrier on exact element address &arr[idx]
        emit_card_barrier(_tmp_i32[0]);
        emit_reload_stack(stack, old_sp - 3);
        sp = old_sp - 3;
        break;
      }
      case 0x54: emit_array_store(T_BYTE,   0x3A, 0, WASM_TYPE_I32, false); break;
      case 0x55: emit_array_store(T_CHAR,   0x3B, 1, WASM_TYPE_I32, false); break;
      case 0x56: emit_array_store(T_SHORT,  0x3B, 1, WASM_TYPE_I32, false); break;

      // Stack ops
      case 0x57: // pop
        _code.write_u8(0x1A); sp--;
        break;
      case 0x58: // pop2
        if (stack[sp - 1] == SLOT_TOP) { _code.write_u8(0x1A); sp -= 2; }
        else { _code.write_u8(0x1A); _code.write_u8(0x1A); sp -= 2; }
        break;
      case 0x59: { // dup
        WasmValType vt = slot_to_wasm_type(stack[sp - 1]);
        uint32_t t = (vt == WASM_TYPE_F32) ? _tmp_f32[0] : _tmp_i32[0];
        _code.write_u8(0x22); _code.write_u32_leb(t); // local.tee
        _code.write_u8(0x20); _code.write_u32_leb(t); // local.get
        stack[sp] = stack[sp - 1]; sp++;
        break;
      }
      case 0x5A: { // dup_x1
        WasmSlotType s1 = stack[sp - 1], s2 = stack[sp - 2];
        uint32_t t1 = (s1 == SLOT_FLOAT) ? _tmp_f32[0] : _tmp_i32[0];
        uint32_t t2 = (s2 == SLOT_FLOAT) ? _tmp_f32[1] : _tmp_i32[1];
        _code.write_u8(0x21); _code.write_u32_leb(t1);
        _code.write_u8(0x21); _code.write_u32_leb(t2);
        _code.write_u8(0x20); _code.write_u32_leb(t1);
        _code.write_u8(0x20); _code.write_u32_leb(t2);
        _code.write_u8(0x20); _code.write_u32_leb(t1);
        stack[sp - 2] = s1; stack[sp - 1] = s2; stack[sp] = s1; sp++;
        break;
      }
      case 0x5C: { // dup2
        if (stack[sp - 1] == SLOT_TOP) {
          uint32_t t = (stack[sp - 2] == SLOT_DOUBLE) ? _tmp_f64[0] : _tmp_i64[0];
          _code.write_u8(0x22); _code.write_u32_leb(t);
          _code.write_u8(0x20); _code.write_u32_leb(t);
          stack[sp] = stack[sp - 2]; stack[sp + 1] = SLOT_TOP; sp += 2;
        } else {
          WasmSlotType s1 = stack[sp - 1], s2 = stack[sp - 2];
          uint32_t t1 = (s1 == SLOT_FLOAT) ? _tmp_f32[0] : _tmp_i32[0];
          uint32_t t2 = (s2 == SLOT_FLOAT) ? _tmp_f32[1] : _tmp_i32[1];
          _code.write_u8(0x21); _code.write_u32_leb(t1);
          _code.write_u8(0x21); _code.write_u32_leb(t2);
          _code.write_u8(0x20); _code.write_u32_leb(t2);
          _code.write_u8(0x20); _code.write_u32_leb(t1);
          _code.write_u8(0x20); _code.write_u32_leb(t2);
          _code.write_u8(0x20); _code.write_u32_leb(t1);
          stack[sp] = s2; stack[sp + 1] = s1; sp += 2;
        }
        break;
      }
      case 0x5F: { // swap
        WasmSlotType s1 = stack[sp - 1], s2 = stack[sp - 2];
        uint32_t t1 = (s1 == SLOT_FLOAT) ? _tmp_f32[0] : _tmp_i32[0];
        uint32_t t2 = (s2 == SLOT_FLOAT) ? _tmp_f32[1] : _tmp_i32[1];
        _code.write_u8(0x21); _code.write_u32_leb(t1);
        _code.write_u8(0x21); _code.write_u32_leb(t2);
        _code.write_u8(0x20); _code.write_u32_leb(t1);
        _code.write_u8(0x20); _code.write_u32_leb(t2);
        stack[sp - 2] = s1; stack[sp - 1] = s2;
        break;
      }
      case 0x5B: case 0x5D: case 0x5E: {
        // dup_x2, dup2_x1, dup2_x2: handle via temporary spill to stack locals
        int32_t old_sp = sp;
        emit_spill_stack(stack, old_sp);
        if (op == 0x5B) { // dup_x2
          WasmSlotType s1 = stack[old_sp - 1], s2 = stack[old_sp - 2], s3 = stack[old_sp - 3];
          stack[old_sp - 3] = s1; stack[old_sp - 2] = s3; stack[old_sp - 1] = s2; stack[old_sp] = s1;
          sp = old_sp + 1;
          // Reload in new order: [0..old_sp-4], s1(old_sp-1), s3(old_sp-3), s2(old_sp-2), s1(old_sp-1)
          emit_reload_stack(stack, old_sp - 3);
          _code.write_u8(0x20); _code.write_u32_leb(stack_local((uint16_t)(old_sp - 1), slot_to_wasm_type(s1)));
          if (s3 != SLOT_TOP) _code.write_u8(0x20); if (s3 != SLOT_TOP) _code.write_u32_leb(stack_local((uint16_t)(old_sp - 3), slot_to_wasm_type(s3)));
          if (s2 != SLOT_TOP) _code.write_u8(0x20); if (s2 != SLOT_TOP) _code.write_u32_leb(stack_local((uint16_t)(old_sp - 2), slot_to_wasm_type(s2)));
          _code.write_u8(0x20); _code.write_u32_leb(stack_local((uint16_t)(old_sp - 1), slot_to_wasm_type(s1)));
        } else if (op == 0x5D) { // dup2_x1
          WasmSlotType s1 = stack[old_sp - 1], s2 = stack[old_sp - 2], s3 = stack[old_sp - 3];
          stack[old_sp - 3] = s2; stack[old_sp - 2] = s1; stack[old_sp - 1] = s3;
          stack[old_sp]     = s2; stack[old_sp + 1] = s1;
          sp = old_sp + 2;
          emit_reload_stack(stack, old_sp - 3);
          auto emit_slot = [&](int32_t orig_idx, WasmSlotType s) {
            if (s != SLOT_TOP) {
              _code.write_u8(0x20);
              _code.write_u32_leb(stack_local((uint16_t)orig_idx, slot_to_wasm_type(s)));
            }
          };
          emit_slot(old_sp - 2, s2);
          emit_slot(old_sp - 1, s1);
          emit_slot(old_sp - 3, s3);
          emit_slot(old_sp - 2, s2);
          emit_slot(old_sp - 1, s1);
        } else { // dup2_x2 (0x5E)
          WasmSlotType s1 = stack[old_sp - 1], s2 = stack[old_sp - 2];
          WasmSlotType s3 = stack[old_sp - 3], s4 = stack[old_sp - 4];
          stack[old_sp - 4] = s2; stack[old_sp - 3] = s1;
          stack[old_sp - 2] = s4; stack[old_sp - 1] = s3;
          stack[old_sp]     = s2; stack[old_sp + 1] = s1;
          sp = old_sp + 2;
          emit_reload_stack(stack, old_sp - 4);
          auto emit_slot = [&](int32_t orig_idx, WasmSlotType s) {
            if (s != SLOT_TOP) {
              _code.write_u8(0x20);
              _code.write_u32_leb(stack_local((uint16_t)orig_idx, slot_to_wasm_type(s)));
            }
          };
          emit_slot(old_sp - 2, s2);
          emit_slot(old_sp - 1, s1);
          emit_slot(old_sp - 4, s4);
          emit_slot(old_sp - 3, s3);
          emit_slot(old_sp - 2, s2);
          emit_slot(old_sp - 1, s1);
        }
        break;
      }

      // Arithmetic / Bitwise / Shifts
      case 0x60: _code.write_u8(0x6A); sp--; break; // iadd
      case 0x61: _code.write_u8(0x7C); sp -= 2; break; // ladd
      case 0x62: _code.write_u8(0x92); sp--; break; // fadd
      case 0x63: _code.write_u8(0xA0); sp -= 2; break; // dadd
      case 0x64: _code.write_u8(0x6B); sp--; break; // isub
      case 0x65: _code.write_u8(0x7D); sp -= 2; break; // lsub
      case 0x66: _code.write_u8(0x93); sp--; break; // fsub
      case 0x67: _code.write_u8(0xA1); sp -= 2; break; // dsub
      case 0x68: _code.write_u8(0x6C); sp--; break; // imul
      case 0x69: _code.write_u8(0x7E); sp -= 2; break; // lmul
      case 0x6A: _code.write_u8(0x94); sp--; break; // fmul
      case 0x6B: _code.write_u8(0xA2); sp -= 2; break; // dmul
      case 0x6C: _code.write_u8(0x6D); sp--; break; // idiv
      case 0x6D: _code.write_u8(0x7F); sp -= 2; break; // ldiv
      case 0x6E: _code.write_u8(0x95); sp--; break; // fdiv
      case 0x6F: _code.write_u8(0xA3); sp -= 2; break; // ddiv
      case 0x70: _code.write_u8(0x6F); sp--; break; // irem
      case 0x71: _code.write_u8(0x81); sp -= 2; break; // lrem
      case 0x72: // frem (leaf C++ fmodf helper, no safepoint)
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::frem_idx());
        _code.write_u8(0x11); _code.write_u32_leb(7); _code.write_u32_leb(0); // (f32,f32)->f32
        sp--;
        break;
      case 0x73: // drem (leaf C++ fmod helper, no safepoint)
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::drem_idx());
        _code.write_u8(0x11); _code.write_u32_leb(8); _code.write_u32_leb(0); // (f64,f64)->f64
        sp -= 2;
        break;
      case 0x74: // ineg: 0 - x
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x41); _code.write_s32_leb(0);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x6B);
        break;
      case 0x75: // lneg: 0 - x
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i64[0]);
        _code.write_u8(0x42); _code.write_s64_leb(0);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[0]);
        _code.write_u8(0x7D);
        break;
      case 0x76: _code.write_u8(0x8C); break; // fneg
      case 0x77: _code.write_u8(0x9A); break; // dneg
      case 0x78: _code.write_u8(0x74); sp--; break; // ishl
      case 0x79: _code.write_u8(0xAD); _code.write_u8(0x86); sp--; break; // lshl (i64.extend_i32_u, i64.shl)
      case 0x7A: _code.write_u8(0x75); sp--; break; // ishr
      case 0x7B: _code.write_u8(0xAD); _code.write_u8(0x87); sp--; break; // lshr
      case 0x7C: _code.write_u8(0x76); sp--; break; // iushr
      case 0x7D: _code.write_u8(0xAD); _code.write_u8(0x88); sp--; break; // lushr
      case 0x7E: _code.write_u8(0x71); sp--; break; // iand
      case 0x7F: _code.write_u8(0x83); sp -= 2; break; // land
      case 0x80: _code.write_u8(0x72); sp--; break; // ior
      case 0x81: _code.write_u8(0x84); sp -= 2; break; // lor
      case 0x82: _code.write_u8(0x73); sp--; break; // ixor
      case 0x83: _code.write_u8(0x85); sp -= 2; break; // lxor
      case 0x84: { // iinc
        uint32_t loc = jvm_local(code[bci + 1], WASM_TYPE_I32);
        int32_t c = (int8_t)code[bci + 2];
        _code.write_u8(0x20); _code.write_u32_leb(loc);
        _code.write_u8(0x41); _code.write_s32_leb(c);
        _code.write_u8(0x6A);
        _code.write_u8(0x21); _code.write_u32_leb(loc);
        len = 3;
        break;
      }

      // Conversions
      case 0x85: _code.write_u8(0xAC); stack[sp - 1] = SLOT_LONG; stack[sp++] = SLOT_TOP; break; // i2l
      case 0x86: _code.write_u8(0xB2); stack[sp - 1] = SLOT_FLOAT; break; // i2f
      case 0x87: _code.write_u8(0xB7); stack[sp - 1] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP; break; // i2d
      case 0x88: _code.write_u8(0xA7); sp--; stack[sp - 1] = SLOT_INT; break; // l2i
      case 0x89: _code.write_u8(0xB4); sp--; stack[sp - 1] = SLOT_FLOAT; break; // l2f
      case 0x8A: _code.write_u8(0xB9); stack[sp - 2] = SLOT_DOUBLE; break; // l2d
      case 0x8B: _code.write_u8(0xFC); _code.write_u32_leb(0); stack[sp - 1] = SLOT_INT; break; // f2i (trunc_sat_f32_s)
      case 0x8C: _code.write_u8(0xFC); _code.write_u32_leb(4); stack[sp - 1] = SLOT_LONG; stack[sp++] = SLOT_TOP; break; // f2l
      case 0x8D: _code.write_u8(0xBB); stack[sp - 1] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP; break; // f2d
      case 0x8E: _code.write_u8(0xFC); _code.write_u32_leb(2); sp--; stack[sp - 1] = SLOT_INT; break; // d2i
      case 0x8F: _code.write_u8(0xFC); _code.write_u32_leb(6); stack[sp - 2] = SLOT_LONG; break; // d2l
      case 0x90: _code.write_u8(0xB6); sp--; stack[sp - 1] = SLOT_FLOAT; break; // d2f
      case 0x91: _code.write_u8(0xC0); break; // i2b
      case 0x92: _code.write_u8(0x41); _code.write_s32_leb(0xFFFF); _code.write_u8(0x71); break; // i2c
      case 0x93: _code.write_u8(0xC1); break; // i2s

      // Comparisons
      case 0x94: { // lcmp
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i64[1]);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i64[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[1]);
        _code.write_u8(0x55); // i64.gt_s
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[1]);
        _code.write_u8(0x53); // i64.lt_s
        _code.write_u8(0x6B); // i32.sub
        sp -= 4;
        stack[sp++] = SLOT_INT;
        break;
      }
      case 0x95: case 0x96: { // fcmpl, fcmpg
        bool is_gt_nan = (op == 0x96);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_f32[1]);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_f32[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f32[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f32[1]);
        _code.write_u8(is_gt_nan ? 0x5D : 0x5E); // f32.lt / f32.gt
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_I32);
        _code.write_u8(0x41); _code.write_s32_leb(is_gt_nan ? -1 : 1);
        _code.write_u8(0x05); // else
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f32[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f32[1]);
        _code.write_u8(0x5B); // f32.eq
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_I32);
        _code.write_u8(0x41); _code.write_s32_leb(0);
        _code.write_u8(0x05);
        _code.write_u8(0x41); _code.write_s32_leb(is_gt_nan ? 1 : -1);
        _code.write_u8(0x0B);
        _code.write_u8(0x0B);
        sp -= 2;
        stack[sp++] = SLOT_INT;
        break;
      }
      case 0x97: case 0x98: { // dcmpl, dcmpg
        bool is_gt_nan = (op == 0x98);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_f64[1]);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_f64[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f64[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f64[1]);
        _code.write_u8(is_gt_nan ? 0x63 : 0x64); // f64.lt / f64.gt
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_I32);
        _code.write_u8(0x41); _code.write_s32_leb(is_gt_nan ? -1 : 1);
        _code.write_u8(0x05);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f64[0]);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_f64[1]);
        _code.write_u8(0x61); // f64.eq
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_I32);
        _code.write_u8(0x41); _code.write_s32_leb(0);
        _code.write_u8(0x05);
        _code.write_u8(0x41); _code.write_s32_leb(is_gt_nan ? 1 : -1);
        _code.write_u8(0x0B);
        _code.write_u8(0x0B);
        sp -= 4;
        stack[sp++] = SLOT_INT;
        break;
      }

      case 0xBE: { // arraylength
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
        emit_null_check(_tmp_i32[0], bci, dispatch_depth, is_single_block);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)arrayOopDesc::length_offset_in_bytes());
        stack[sp - 1] = SLOT_INT;
        break;
      }

      case 0xB2: case 0xB4: { // getstatic, getfield
        bool is_static = (op == 0xB2);
        uint16_t cache_idx = Bytes::get_native_u2((address)(code + bci + 1));
        ConstantPoolCacheEntry* ce = cp->cache()->entry_at(cache_idx);
        uint32_t field_off = (uint32_t)ce->f2_as_index();
        TosState tos = ce->flag_state();

        if (is_static) {
          InstanceKlass* holder = InstanceKlass::cast(ce->f1_as_klass());
          if (!holder->is_initialized()) {
            emit_spill_stack(stack, sp);
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)holder);
            _code.write_u8(0x2D); _code.write_u32_leb(0); _code.write_u32_leb((uint32_t)in_bytes(InstanceKlass::init_state_offset()));
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)InstanceKlass::fully_initialized);
            _code.write_u8(0x47); // i32.ne
            _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
            emit_spill_oops(stack, sp);
            _code.write_u8(0x20); _code.write_u32_leb(0);
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)holder);
            _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::initialize_klass_idx());
            _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
            emit_check_pending_exception(bci, dispatch_depth, is_single_block, 1);
            emit_reload_oops(stack, sp);
            _code.write_u8(0x0B);
            emit_reload_stack(stack, sp);
          }
          // Load java_mirror oop from holder->_java_mirror (OopHandle = oop*)
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)holder);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Klass::java_mirror_offset()));
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
        } else {
          // getfield: null check receiver
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
          emit_null_check(_tmp_i32[0], bci, dispatch_depth, is_single_block);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          sp--;
        }

        if (tos == btos)      { _code.write_u8(0x2C); _code.write_u32_leb(0); _code.write_u32_leb(field_off); stack[sp++] = SLOT_INT; }
        else if (tos == ztos) { _code.write_u8(0x2D); _code.write_u32_leb(0); _code.write_u32_leb(field_off); stack[sp++] = SLOT_INT; }
        else if (tos == ctos) { _code.write_u8(0x2F); _code.write_u32_leb(1); _code.write_u32_leb(field_off); stack[sp++] = SLOT_INT; }
        else if (tos == stos) { _code.write_u8(0x2E); _code.write_u32_leb(1); _code.write_u32_leb(field_off); stack[sp++] = SLOT_INT; }
        else if (tos == ltos) { _code.write_u8(0x29); _code.write_u32_leb(2); _code.write_u32_leb(field_off); stack[sp++] = SLOT_LONG; stack[sp++] = SLOT_TOP; }
        else if (tos == ftos) { _code.write_u8(0x2A); _code.write_u32_leb(2); _code.write_u32_leb(field_off); stack[sp++] = SLOT_FLOAT; }
        else if (tos == dtos) { _code.write_u8(0x2B); _code.write_u32_leb(2); _code.write_u32_leb(field_off); stack[sp++] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP; }
        else if (tos == atos) { _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(field_off); stack[sp++] = SLOT_OOP; }
        else                  { _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(field_off); stack[sp++] = SLOT_INT; }

        len = 3;
        break;
      }

      case 0xB3: case 0xB5: { // putstatic, putfield
        bool is_static = (op == 0xB3);
        uint16_t cache_idx = Bytes::get_native_u2((address)(code + bci + 1));
        ConstantPoolCacheEntry* ce = cp->cache()->entry_at(cache_idx);
        uint32_t field_off = (uint32_t)ce->f2_as_index();
        TosState tos = ce->flag_state();

        // Pop value into tmp
        if (tos == ltos)      { _code.write_u8(0x21); _code.write_u32_leb(_tmp_i64[0]); sp -= 2; }
        else if (tos == ftos) { _code.write_u8(0x21); _code.write_u32_leb(_tmp_f32[0]); sp--; }
        else if (tos == dtos) { _code.write_u8(0x21); _code.write_u32_leb(_tmp_f64[0]); sp -= 2; }
        else                  { _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[1]); sp--; }

        if (is_static) {
          InstanceKlass* holder = InstanceKlass::cast(ce->f1_as_klass());
          if (!holder->is_initialized()) {
            // Save val_tmp in stack/locals if atos? Since we popped val into _tmp_*,
            // if tos == atos, put it in a temporary stack slot so GC updates it if clinit GCs!
            if (tos == atos) {
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
              stack[sp++] = SLOT_OOP;
            }
            emit_spill_stack(stack, sp);
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)holder);
            _code.write_u8(0x2D); _code.write_u32_leb(0); _code.write_u32_leb((uint32_t)in_bytes(InstanceKlass::init_state_offset()));
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)InstanceKlass::fully_initialized);
            _code.write_u8(0x47);
            _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
            emit_spill_oops(stack, sp);
            _code.write_u8(0x20); _code.write_u32_leb(0);
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)holder);
            _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::initialize_klass_idx());
            _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
            emit_check_pending_exception(bci, dispatch_depth, is_single_block, 1);
            emit_reload_oops(stack, sp);
            _code.write_u8(0x0B);
            emit_reload_stack(stack, sp);
            if (tos == atos) {
              _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[1]);
              sp--;
            }
          }
          // Load java_mirror oop into _tmp_i32[0]
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)holder);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Klass::java_mirror_offset()));
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
        } else {
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // receiver
          sp--;
          emit_null_check(_tmp_i32[0], bci, dispatch_depth, is_single_block);
        }

        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        if (tos == ltos)      { _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[0]); _code.write_u8(0x37); _code.write_u32_leb(2); _code.write_u32_leb(field_off); }
        else if (tos == ftos) { _code.write_u8(0x20); _code.write_u32_leb(_tmp_f32[0]); _code.write_u8(0x38); _code.write_u32_leb(2); _code.write_u32_leb(field_off); }
        else if (tos == dtos) { _code.write_u8(0x20); _code.write_u32_leb(_tmp_f64[0]); _code.write_u8(0x39); _code.write_u32_leb(2); _code.write_u32_leb(field_off); }
        else if (tos == btos || tos == ztos) { _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]); _code.write_u8(0x3A); _code.write_u32_leb(0); _code.write_u32_leb(field_off); }
        else if (tos == ctos || tos == stos) { _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]); _code.write_u8(0x3B); _code.write_u32_leb(1); _code.write_u32_leb(field_off); }
        else {
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
          _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(field_off);
          if (tos == atos) {
            emit_card_barrier(_tmp_i32[0]);
          }
        }
        len = 3;
        break;
      }

      case 0xBB: { // new
        uint16_t cp_idx = cg_u16(code + bci + 1);
        InstanceKlass* ik = InstanceKlass::cast(cp->resolved_klass_at(cp_idx));
        size_t obj_size = (size_t)ik->size_helper() * HeapWordSize;
        size_t hdr_size = (size_t)oopDesc::header_size() * HeapWordSize;

        if (ik->is_initialized() && !ik->has_finalizer() && obj_size >= hdr_size) {
          emit_spill_stack(stack, sp);
          uint32_t tlab_top_off = (uint32_t)in_bytes(Thread::tlab_top_offset());
          uint32_t tlab_end_off = (uint32_t)in_bytes(Thread::tlab_end_offset());
          // _tmp_i32[0] = old_top, _tmp_i32[1] = new_top
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(tlab_top_off);
          _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)obj_size);
          _code.write_u8(0x6A); // i32.add
          _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[1]);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(tlab_end_off);
          _code.write_u8(0x4D); // i32.le_u (new_top <= end)
          _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
          // Fast path: update _top, write markWord & Klass*, zero body
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
          _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(tlab_top_off);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)markWord::prototype().value());
          _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)oopDesc::mark_offset_in_bytes());
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ik);
          _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)oopDesc::klass_offset_in_bytes());
          if (obj_size > hdr_size) {
            _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)hdr_size);
            _code.write_u8(0x6A);
            _code.write_u8(0x41); _code.write_s32_leb(0);
            _code.write_u8(0x41); _code.write_s32_leb((int32_t)(obj_size - hdr_size));
            _code.write_u8(0xFC); _code.write_u32_leb(11); _code.write_u8(0x00); // memory.fill
          }
          _code.write_u8(0x05); // else slowpath
          emit_spill_oops(stack, sp);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ik);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::new_slowpath_idx());
          _code.write_u8(0x11); _code.write_u32_leb(3); _code.write_u32_leb(0); // (i32,i32)->i32
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
          emit_check_pending_exception(bci, dispatch_depth, is_single_block, 1);
          emit_reload_oops(stack, sp);
          _code.write_u8(0x0B);
          emit_reload_stack(stack, sp);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        } else {
          emit_spill_stack(stack, sp);
          emit_spill_oops(stack, sp);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ik);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::new_slowpath_idx());
          _code.write_u8(0x11); _code.write_u32_leb(3); _code.write_u32_leb(0);
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
          emit_check_pending_exception(bci, dispatch_depth, is_single_block);
          emit_reload_oops(stack, sp);
          emit_reload_stack(stack, sp);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        }
        stack[sp++] = SLOT_OOP;
        len = 3;
        break;
      }

      case 0xBC: { // newarray
        uint8_t atype = code[bci + 1];
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[2]); // length
        sp--;
        emit_spill_stack(stack, sp);
        emit_spill_oops(stack, sp);
        _code.write_u8(0x20); _code.write_u32_leb(0);
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)atype);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[2]);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::newarray_slowpath_idx());
        _code.write_u8(0x11); _code.write_u32_leb(4); _code.write_u32_leb(0); // (i32,i32,i32)->i32
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
        emit_check_pending_exception(bci, dispatch_depth, is_single_block);
        emit_reload_oops(stack, sp);
        emit_reload_stack(stack, sp);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        stack[sp++] = SLOT_OOP;
        len = 2;
        break;
      }

      case 0xBD: { // anewarray
        uint16_t cp_idx = cg_u16(code + bci + 1);
        Klass* elem_klass = cp->resolved_klass_at(cp_idx);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[2]); // length
        sp--;
        emit_spill_stack(stack, sp);
        emit_spill_oops(stack, sp);
        _code.write_u8(0x20); _code.write_u32_leb(0);
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)elem_klass);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[2]);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::anewarray_slowpath_idx());
        _code.write_u8(0x11); _code.write_u32_leb(4); _code.write_u32_leb(0);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
        emit_check_pending_exception(bci, dispatch_depth, is_single_block);
        emit_reload_oops(stack, sp);
        emit_reload_stack(stack, sp);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        stack[sp++] = SLOT_OOP;
        len = 3;
        break;
      }

      case 0xC0: { // checkcast
        uint16_t cp_idx = cg_u16(code + bci + 1);
        Klass* target_klass = cp->resolved_klass_at(cp_idx);
        emit_spill_stack(stack, sp);
        uint32_t obj_sl = stack_local((uint16_t)(sp - 1), WASM_TYPE_I32);
        // Fast path: obj != 0 && obj->klass != target_klass -> slowpath
        _code.write_u8(0x20); _code.write_u32_leb(obj_sl);
        _code.write_u8(0x41); _code.write_s32_leb(0);
        _code.write_u8(0x47); // i32.ne
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
        _code.write_u8(0x20); _code.write_u32_leb(obj_sl);
        _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)oopDesc::klass_offset_in_bytes());
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target_klass);
        _code.write_u8(0x47); // i32.ne
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
        emit_spill_oops(stack, sp);
        _code.write_u8(0x20); _code.write_u32_leb(0);
        _code.write_u8(0x20); _code.write_u32_leb(obj_sl);
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target_klass);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::checkcast_idx());
        _code.write_u8(0x11); _code.write_u32_leb(4); _code.write_u32_leb(0);
        _code.write_u8(0x45); // i32.eqz
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
        emit_exception_or_unwind(bci, dispatch_depth, is_single_block, 3);
        _code.write_u8(0x0B);
        emit_reload_oops(stack, sp);
        _code.write_u8(0x0B);
        _code.write_u8(0x0B);
        emit_reload_stack(stack, sp);
        len = 3;
        break;
      }

      case 0xC1: { // instanceof
        uint16_t cp_idx = cg_u16(code + bci + 1);
        Klass* target_klass = cp->resolved_klass_at(cp_idx);
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // obj
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x45); // i32.eqz
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_I32);
        _code.write_u8(0x41); _code.write_s32_leb(0);
        _code.write_u8(0x05);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)oopDesc::klass_offset_in_bytes());
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target_klass);
        _code.write_u8(0x46); // i32.eq
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_I32);
        _code.write_u8(0x41); _code.write_s32_leb(1);
        _code.write_u8(0x05);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target_klass);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::instanceof_idx());
        _code.write_u8(0x11); _code.write_u32_leb(3); _code.write_u32_leb(0); // (i32,i32)->i32
        _code.write_u8(0x0B);
        _code.write_u8(0x0B);
        stack[sp - 1] = SLOT_INT;
        len = 3;
        break;
      }

      case 0xB6: case 0xB7: case 0xB8: case 0xB9: case 0xBA: { // invoke*
        Symbol* sig = nullptr;
        ConstantPoolCacheEntry* ce = nullptr;
        if (op == 0xBA) {
          int raw_idx = Bytes::get_native_u4((address)(code + bci + 1));
          u4 indy_idx = cp->decode_invokedynamic_index(raw_idx);
          ResolvedIndyEntry* indy_info = cp->cache()->resolved_indy_entry_at(indy_idx);
          sig = cp->uncached_signature_ref_at(indy_info->constant_pool_index());
        } else {
          uint16_t cache_idx = Bytes::get_native_u2((address)(code + bci + 1));
          ce = cp->cache()->entry_at(cache_idx);
          sig = cp->uncached_signature_ref_at(ce->constant_pool_index());
        }

        BasicType param_types[64];
        int nparams = 0;
        int total_arg_slots = (op != 0xB8 && op != 0xBA) ? 1 : 0;
        BasicType ret_bt = T_VOID;
        for (SignatureStream ss(sig); ; ss.next()) {
          if (ss.at_return_type()) { ret_bt = ss.type(); break; }
          BasicType bt = ss.type();
          param_types[nparams++] = bt;
          total_arg_slots += (bt == T_LONG || bt == T_DOUBLE) ? 2 : 1;
        }

        // Pop args into callee's ZeroStack frame
        uint32_t zs_sp_off = (uint32_t)(in_bytes(JavaThread::zero_stack_offset()) + in_bytes(ZeroStack::sp_offset()));
        _code.write_u8(0x20); _code.write_u32_leb(0);
        _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(zs_sp_off);
        if (total_arg_slots > 0) {
          _code.write_u8(0x41); _code.write_s32_leb(total_arg_slots * 4);
          _code.write_u8(0x6B); // i32.sub -> callee_sp
        }
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[1]); // local.set callee_sp
        if (total_arg_slots > 0) {
          // Store callee_sp into thread->zero_stack()->_sp after null-check (for instance calls)
          if (op == 0xB8 || op == 0xBA) {
            _code.write_u8(0x20); _code.write_u32_leb(0);
            _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
            _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(zs_sp_off);
          }

          uint32_t cur_off = 0;
          for (int p = nparams - 1; p >= 0; p--) {
            BasicType bt = param_types[p];
            if (bt == T_LONG) {
              _code.write_u8(0x21); _code.write_u32_leb(_tmp_i64[0]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_i64[0]);
              _code.write_u8(0x37); _code.write_u32_leb(2); _code.write_u32_leb(cur_off);
              cur_off += 8; sp -= 2;
            } else if (bt == T_DOUBLE) {
              _code.write_u8(0x21); _code.write_u32_leb(_tmp_f64[0]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_f64[0]);
              _code.write_u8(0x39); _code.write_u32_leb(2); _code.write_u32_leb(cur_off);
              cur_off += 8; sp -= 2;
            } else if (bt == T_FLOAT) {
              _code.write_u8(0x21); _code.write_u32_leb(_tmp_f32[0]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_f32[0]);
              _code.write_u8(0x38); _code.write_u32_leb(2); _code.write_u32_leb(cur_off);
              cur_off += 4; sp -= 1;
            } else {
              _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
              _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
              _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(cur_off);
              cur_off += 4; sp -= 1;
            }
          }
          if (op != 0xB8 && op != 0xBA) { // receiver
            _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[2]); // recv
            _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
            _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[2]);
            _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(cur_off);
            sp -= 1;
          }
        }

        // Spill caller operand stack and live oops
        emit_spill_stack(stack, sp);
        emit_spill_oops(stack, sp);

        if (op == 0xBA) { // invokedynamic
          _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
          _code.write_u8(0x20); _code.write_u32_leb(1); // $method
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)bci);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::invoke_dynamic_idx());
          _code.write_u8(0x11); _code.write_u32_leb(0); _code.write_u32_leb(0); // (i32,i32,i32)->()
        } else if (op == 0xB8 || op == 0xB7 || ce->is_vfinal()) {
          // Direct call (invokestatic, invokespecial, or vfinal invokevirtual/invokeinterface)
          if (op != 0xB8) {
            emit_null_check(_tmp_i32[2], bci, dispatch_depth, is_single_block);
            _code.write_u8(0x20); _code.write_u32_leb(0);
            _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
            _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(zs_sp_off);
          }
          Method* target = ce->is_vfinal() ? ce->f2_as_vfinal_method() : ce->f1_as_method();
          if (op == 0xB8) {
            InstanceKlass* tk = target->method_holder();
            if (!tk->is_initialized()) {
              _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)tk);
              _code.write_u8(0x2D); _code.write_u32_leb(0); _code.write_u32_leb((uint32_t)in_bytes(InstanceKlass::init_state_offset()));
              _code.write_u8(0x41); _code.write_s32_leb((int32_t)InstanceKlass::fully_initialized);
              _code.write_u8(0x47);
              _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
              _code.write_u8(0x20); _code.write_u32_leb(0);
              _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)tk);
              _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::initialize_klass_idx());
              _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
              emit_check_pending_exception(bci, dispatch_depth, is_single_block, 1);
              _code.write_u8(0x0B);
            }
          }
          // Check target->_wasm_jit_entry
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Method::wasm_jit_entry_offset()));
          _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[0]); // jit_id
          _code.write_u8(0x41); _code.write_s32_leb(0);
          _code.write_u8(0x47); // jit_id != 0
          _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::resolve_jit_entry_idx());
          _code.write_u8(0x11); _code.write_u32_leb(5); _code.write_u32_leb(0); // (i32)->i32
          _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[0]); // table_idx
          _code.write_u8(0x41); _code.write_s32_leb(0);
          _code.write_u8(0x47);
          _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
          // Direct Wasm->Wasm call_indirect!
          _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]); // callee_sp
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]); // table_idx
          _code.write_u8(0x11); _code.write_u32_leb(0); _code.write_u32_leb(0);
          _code.write_u8(0x05);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::call_interpreter_idx());
          _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
          _code.write_u8(0x0B);
          _code.write_u8(0x05);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)target);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::call_interpreter_idx());
          _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
          _code.write_u8(0x0B);
        } else {
          // Virtual / Interface call with 12-byte Monomorphic Inline Cache
          emit_null_check(_tmp_i32[2], bci, dispatch_depth, is_single_block);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
          _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(zs_sp_off);
          WasmICSlot* ic = (WasmICSlot*)os::malloc(sizeof(WasmICSlot), mtCompiler);
          memset(ic, 0, sizeof(WasmICSlot));
          // Load recv->klass into _tmp_i32[3]
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[2]);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)oopDesc::klass_offset_in_bytes());
          _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[3]);
          // Compare with ic->cached_klass
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ic);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)offsetof(WasmICSlot, cached_klass));
          _code.write_u8(0x46); // i32.eq
          _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
          // IC Hit: load cached_method and cached_jit_id
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ic);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)offsetof(WasmICSlot, cached_method));
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[3]); // cached_method
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[3]);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb((uint32_t)in_bytes(Method::wasm_jit_entry_offset()));
          _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[0]); // jit_id
          _code.write_u8(0x41); _code.write_s32_leb(0);
          _code.write_u8(0x47);
          _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::resolve_jit_entry_idx());
          _code.write_u8(0x11); _code.write_u32_leb(5); _code.write_u32_leb(0);
          _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[0]); // table_idx
          _code.write_u8(0x41); _code.write_s32_leb(0);
          _code.write_u8(0x47);
          _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[3]);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x11); _code.write_u32_leb(0); _code.write_u32_leb(0);
          _code.write_u8(0x05);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[3]);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::call_interpreter_idx());
          _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
          _code.write_u8(0x0B);
          _code.write_u8(0x05);
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[3]);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::call_interpreter_idx());
          _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
          _code.write_u8(0x0B);
          _code.write_u8(0x05); // IC Miss
          _code.write_u8(0x20); _code.write_u32_leb(0); // $thread
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ic);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[2]); // recv
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)(uintptr_t)ce);
          _code.write_u8(0x41); _code.write_s32_leb((int32_t)op);
          _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::ic_miss_handler_idx());
          _code.write_u8(0x11); _code.write_u32_leb(6); _code.write_u32_leb(0);
          _code.write_u8(0x0B);
        }

        // Check pending exception before reloading stack
        emit_check_pending_exception(bci, dispatch_depth, is_single_block);
        emit_reload_oops(stack, sp);
        emit_reload_stack(stack, sp);

        // Read return value from ZeroStack if non-void and pop it
        if (ret_bt != T_VOID) {
          int ret_slots = (ret_bt == T_LONG || ret_bt == T_DOUBLE) ? 2 : 1;
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(zs_sp_off);
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // res_sp
          // Pop return value from ZeroStack: _sp = res_sp + ret_slots * 4
          _code.write_u8(0x20); _code.write_u32_leb(0);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x41); _code.write_s32_leb(ret_slots * 4);
          _code.write_u8(0x6A);
          _code.write_u8(0x36); _code.write_u32_leb(2); _code.write_u32_leb(zs_sp_off);
          // Load return value onto Wasm operand stack
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          if (ret_bt == T_LONG) {
            _code.write_u8(0x29); _code.write_u32_leb(2); _code.write_u32_leb(0);
            stack[sp++] = SLOT_LONG; stack[sp++] = SLOT_TOP;
          } else if (ret_bt == T_DOUBLE) {
            _code.write_u8(0x2B); _code.write_u32_leb(2); _code.write_u32_leb(0);
            stack[sp++] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP;
          } else if (ret_bt == T_FLOAT) {
            _code.write_u8(0x2A); _code.write_u32_leb(2); _code.write_u32_leb(0);
            stack[sp++] = SLOT_FLOAT;
          } else if (ret_bt == T_OBJECT || ret_bt == T_ARRAY) {
            _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
            stack[sp++] = SLOT_OOP;
          } else {
            _code.write_u8(0x28); _code.write_u32_leb(2); _code.write_u32_leb(0);
            stack[sp++] = SLOT_INT;
          }
        }
        len = (op == 0xB9 || op == 0xBA) ? 5 : 3;
        break;
      }

      case 0xBF: { // athrow
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // exc
        sp--;
        emit_spill_oops(nullptr, 0);
        _code.write_u8(0x20); _code.write_u32_leb(0);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::athrow_idx());
        _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
        emit_exception_or_unwind(bci, dispatch_depth, is_single_block, 0);
        terminated = true;
        break;
      }

      case 0xC2: { // monitorenter
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // obj
        sp--;
        emit_spill_stack(stack, sp);
        emit_spill_oops(stack, sp);
        _code.write_u8(0x20); _code.write_u32_leb(0);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::monitorenter_idx());
        _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
        emit_check_pending_exception(bci, dispatch_depth, is_single_block);
        emit_reload_oops(stack, sp);
        emit_reload_stack(stack, sp);
        break;
      }

      case 0xC3: { // monitorexit
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // obj
        sp--;
        _code.write_u8(0x20); _code.write_u32_leb(0);
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        _code.write_u8(0x41); _code.write_s32_leb(WasmRuntimeHelpers::monitorexit_idx());
        _code.write_u8(0x11); _code.write_u32_leb(2); _code.write_u32_leb(0);
        emit_check_pending_exception(bci, dispatch_depth, is_single_block);
        break;
      }

      // Conditional branches
      case 0x99: case 0x9A: case 0x9B: case 0x9C: case 0x9D: case 0x9E:
      case 0xC6: case 0xC7: {
        uint32_t t_blk = _ir.block_at_bci((uint32_t)((int32_t)bci + cg_s16(code + bci + 1)));
        uint32_t f_blk = _ir.block_at_bci(bci + 3);
        sp--;
        // Spill remaining stack before branching
        if (sp > 0) {
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
          emit_spill_stack(stack, sp);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        }
        // Evaluate condition -> i32 bool
        if (op == 0x99 || op == 0xC6) { // ifeq / ifnull
          _code.write_u8(0x45); // i32.eqz
        } else if (op == 0x9A || op == 0xC7) { // ifne / ifnonnull
          _code.write_u8(0x41); _code.write_s32_leb(0); _code.write_u8(0x47); // i32.ne
        } else {
          _code.write_u8(0x41); _code.write_s32_leb(0);
          uint8_t cmp = (op == 0x9B) ? 0x48 : (op == 0x9C) ? 0x4E : (op == 0x9D) ? 0x4A : 0x4C;
          _code.write_u8(cmp);
        }
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID); // if
        emit_safepoint_poll(t_blk, blk_idx, stack, sp);
        emit_branch_to(t_blk, dispatch_depth + 1, is_single_block);
        _code.write_u8(0x05); // else
        emit_safepoint_poll(f_blk, blk_idx, stack, sp);
        emit_branch_to(f_blk, dispatch_depth + 1, is_single_block);
        _code.write_u8(0x0B); // end if
        terminated = true;
        len = 3;
        break;
      }

      case 0x9F: case 0xA0: case 0xA1: case 0xA2: case 0xA3: case 0xA4:
      case 0xA5: case 0xA6: {
        uint32_t t_blk = _ir.block_at_bci((uint32_t)((int32_t)bci + cg_s16(code + bci + 1)));
        uint32_t f_blk = _ir.block_at_bci(bci + 3);
        sp -= 2;
        if (sp > 0) {
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[1]);
          _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]);
          emit_spill_stack(stack, sp);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
        }
        uint8_t cmp = 0x46; // eq
        if (op == 0x9F || op == 0xA5) cmp = 0x46;      // i32.eq
        else if (op == 0xA0 || op == 0xA6) cmp = 0x47; // i32.ne
        else if (op == 0xA1) cmp = 0x48;               // i32.lt_s
        else if (op == 0xA2) cmp = 0x4E;               // i32.ge_s
        else if (op == 0xA3) cmp = 0x4A;               // i32.gt_s
        else if (op == 0xA4) cmp = 0x4C;               // i32.le_s
        _code.write_u8(cmp);
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
        emit_safepoint_poll(t_blk, blk_idx, stack, sp);
        emit_branch_to(t_blk, dispatch_depth + 1, is_single_block);
        _code.write_u8(0x05);
        emit_safepoint_poll(f_blk, blk_idx, stack, sp);
        emit_branch_to(f_blk, dispatch_depth + 1, is_single_block);
        _code.write_u8(0x0B);
        terminated = true;
        len = 3;
        break;
      }

      case 0xA7: case 0xC8: { // goto / goto_w
        int32_t off = (op == 0xA7) ? cg_s16(code + bci + 1) : cg_s32(code + bci + 1);
        uint32_t t_blk = _ir.block_at_bci((uint32_t)((int32_t)bci + off));
        emit_spill_stack(stack, sp);
        emit_safepoint_poll(t_blk, blk_idx, stack, sp);
        emit_branch_to(t_blk, dispatch_depth, is_single_block);
        terminated = true;
        len = (op == 0xA7) ? 3 : 5;
        break;
      }

      case 0xAA: { // tableswitch
        uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
        uint32_t pos = bci + 1 + pad;
        uint32_t def_blk = _ir.block_at_bci((uint32_t)((int32_t)bci + cg_s32(code + pos)));
        int32_t low = cg_s32(code + pos + 4);
        int32_t high = cg_s32(code + pos + 8);
        uint32_t count = (uint32_t)(high - low + 1);

        sp--;
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // key
        emit_spill_stack(stack, sp);

        // index = key - low (unsigned)
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
        if (low != 0) {
          _code.write_u8(0x41); _code.write_s32_leb(low);
          _code.write_u8(0x6B); // i32.sub
        }
        _code.write_u8(0x22); _code.write_u32_leb(_tmp_i32[1]); // idx
        _code.write_u8(0x41); _code.write_s32_leb((int32_t)count);
        _code.write_u8(0x49); // i32.lt_u
        _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
        // Inside if: load target block from switch using nested blocks or if-chain;
        // simplest and fastest: open count+1 blocks or use br_table?
        // Actually, inside a single block we can just emit:
        // for k=0..count-1: if (idx == k) { $pc = target[k]; br ... }
        // Or even better: br_table! Wait: br_table jumps to blocks, and we just need to set $pc!
        // Let's emit nested blocks with br_table so tableswitch is O(1)!
        for (uint32_t k = 0; k < count; k++) {
          _code.write_u8(0x02); _code.write_u8(WASM_TYPE_VOID);
        }
        _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[1]);
        _code.write_u8(0x0E); // br_table
        _code.write_u32_leb(count);
        for (uint32_t k = 0; k < count; k++) _code.write_u32_leb(k);
        _code.write_u32_leb(count); // default (unreachable since idx <u count)
        for (uint32_t k = 0; k < count; k++) {
          _code.write_u8(0x0B); // end case block
          uint32_t t_blk = _ir.block_at_bci((uint32_t)((int32_t)bci + cg_s32(code + pos + 12 + k * 4)));
          emit_safepoint_poll(t_blk, blk_idx, stack, sp);
          emit_branch_to(t_blk, dispatch_depth + 1 + (count - 1 - k), is_single_block);
        }
        _code.write_u8(0x05); // else -> default
        emit_safepoint_poll(def_blk, blk_idx, stack, sp);
        emit_branch_to(def_blk, dispatch_depth + 1, is_single_block);
        _code.write_u8(0x0B); // end if

        terminated = true;
        len = (pos + 12 + count * 4) - bci;
        break;
      }

      case 0xAB: { // lookupswitch
        uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
        uint32_t pos = bci + 1 + pad;
        uint32_t def_blk = _ir.block_at_bci((uint32_t)((int32_t)bci + cg_s32(code + pos)));
        int32_t npairs = cg_s32(code + pos + 4);

        sp--;
        _code.write_u8(0x21); _code.write_u32_leb(_tmp_i32[0]); // key
        emit_spill_stack(stack, sp);

        for (int32_t k = 0; k < npairs; k++) {
          int32_t match_val = cg_s32(code + pos + 8 + k * 8);
          uint32_t t_blk = _ir.block_at_bci((uint32_t)((int32_t)bci + cg_s32(code + pos + 8 + k * 8 + 4)));
          _code.write_u8(0x20); _code.write_u32_leb(_tmp_i32[0]);
          _code.write_u8(0x41); _code.write_s32_leb(match_val);
          _code.write_u8(0x46); // i32.eq
          _code.write_u8(0x04); _code.write_u8(WASM_TYPE_VOID);
          emit_safepoint_poll(t_blk, blk_idx, stack, sp);
          emit_branch_to(t_blk, dispatch_depth + 1, is_single_block);
          _code.write_u8(0x0B);
        }
        emit_safepoint_poll(def_blk, blk_idx, stack, sp);
        emit_branch_to(def_blk, dispatch_depth, is_single_block);

        terminated = true;
        len = (pos + 8 + (uint32_t)npairs * 8) - bci;
        break;
      }

      case 0xAC: case 0xAD: case 0xAE: case 0xAF: case 0xB0: case 0xB1:
        emit_return_epilogue(op);
        terminated = true;
        break;

      case 0xC4: { // wide
        uint8_t sub = code[bci + 1];
        uint16_t idx = cg_u16(code + bci + 2);
        if (sub == 0x84) {
          int16_t c = cg_s16(code + bci + 4);
          uint32_t loc = jvm_local(idx, WASM_TYPE_I32);
          _code.write_u8(0x20); _code.write_u32_leb(loc);
          _code.write_u8(0x41); _code.write_s32_leb(c);
          _code.write_u8(0x6A);
          _code.write_u8(0x21); _code.write_u32_leb(loc);
          len = 6;
        } else {
          len = 4;
          if (sub == 0x15) {
            _code.write_u8(0x20); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_I32));
            stack[sp++] = SLOT_INT;
          } else if (sub == 0x19) {
            _code.write_u8(0x20); _code.write_u32_leb(jvm_oop_local(idx));
            stack[sp++] = SLOT_OOP;
          } else if (sub == 0x16) {
            _code.write_u8(0x20); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_I64));
            stack[sp++] = SLOT_LONG; stack[sp++] = SLOT_TOP;
          } else if (sub == 0x17) {
            _code.write_u8(0x20); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_F32));
            stack[sp++] = SLOT_FLOAT;
          } else if (sub == 0x18) {
            _code.write_u8(0x20); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_F64));
            stack[sp++] = SLOT_DOUBLE; stack[sp++] = SLOT_TOP;
          } else if (sub == 0x36) {
            _code.write_u8(0x21); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_I32)); sp--;
          } else if (sub == 0x3A) {
            _code.write_u8(0x21); _code.write_u32_leb(jvm_oop_local(idx)); sp--;
          } else if (sub == 0x37) {
            _code.write_u8(0x21); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_I64)); sp -= 2;
          } else if (sub == 0x38) {
            _code.write_u8(0x21); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_F32)); sp--;
          } else if (sub == 0x39) {
            _code.write_u8(0x21); _code.write_u32_leb(jvm_local(idx, WASM_TYPE_F64)); sp -= 2;
          }
        }
        break;
      }

      default:
        os::free(stack);
        return false;
    }

    bci += len;
  }

  if (!terminated) {
    emit_spill_stack(stack, sp);
    emit_branch_to(blk_idx + 1, dispatch_depth, is_single_block);
  }

  os::free(stack);
  return true;
}
