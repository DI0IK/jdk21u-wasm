#ifndef CPU_ZERO_WASM_JIT_WASMCODEGEN_HPP
#define CPU_ZERO_WASM_JIT_WASMCODEGEN_HPP

#include "wasm_jit/wasmBinaryEncoder.hpp"
#include "wasm_jit/wasmIR.hpp"
#include <stdint.h>

class WasmCodegen {
 private:
  const WasmMethodIR& _ir;
  WasmByteBuffer&     _code;

  // Local indices (0=$thread, 1=$method, 2=$args_ptr, 3=$pc)
  uint32_t _next_local;
  uint32_t _pc_local;

  // Scratch locals
  uint32_t _tmp_i32[4];
  uint32_t _tmp_i64[2];
  uint32_t _tmp_f32[2];
  uint32_t _tmp_f64[2];

  // Lazily allocated JVM locals: [max_locals * 4] (i32, i64, f32, f64)
  uint32_t* _jvm_locals;
  // Lazily allocated BB boundary stack locals: [max_stack * 4]
  uint32_t* _stack_locals;

  // Phase 3: GC Shadow Stack
  uint32_t  _oop_sp_local;
  uint32_t  _num_oop_locals;
  uint32_t  _num_oop_slots;
  uint32_t* _oop_local_slot; // [max_locals], UINT32_MAX if not oop

  // Declared extra locals (excluding the 3 params)
  WasmLocalDecl* _decls;
  uint32_t       _num_decls;
  uint32_t       _cap_decls;

  uint32_t alloc_local(WasmValType type);
  uint32_t jvm_local(uint16_t idx, WasmValType type);
  uint32_t jvm_oop_local(uint16_t idx);
  uint32_t stack_local(uint16_t slot, WasmValType type);

  void emit_prologue();
  void emit_return_epilogue(uint8_t return_op);
  void emit_spill_stack(const WasmSlotType* stack, int32_t sp);
  void emit_reload_stack(const WasmSlotType* stack, int32_t sp);
  void emit_spill_oops(const WasmSlotType* stack, int32_t sp);
  void emit_reload_oops(const WasmSlotType* stack, int32_t sp);
  void emit_safepoint_poll(uint32_t target_blk, uint32_t current_blk, const WasmSlotType* stack, int32_t sp);
  void emit_exception_unwind();
  void emit_exception_or_unwind(uint32_t bci, uint32_t dispatch_depth, bool is_single_block, uint32_t extra_if_depth);
  void emit_check_pending_exception(uint32_t bci, uint32_t dispatch_depth, bool is_single_block, uint32_t outer_if_depth = 0);
  void emit_null_check(uint32_t obj_local, uint32_t bci, uint32_t dispatch_depth, bool is_single_block);
  void emit_bounds_check(uint32_t arr_local, uint32_t idx_local, uint32_t bci, uint32_t dispatch_depth, bool is_single_block);
  void emit_card_barrier(uint32_t obj_local);
  void emit_branch_to(uint32_t target_blk, uint32_t dispatch_depth, bool is_single_block);

 public:
  WasmCodegen(const WasmMethodIR& ir, WasmByteBuffer& out_code);
  ~WasmCodegen();

  WasmCodegen(const WasmCodegen&) = delete;
  WasmCodegen& operator=(const WasmCodegen&) = delete;

  bool emit_block(uint32_t blk_idx, uint32_t dispatch_depth, bool is_single_block);
  void emit_prologue_wrapper() { emit_prologue(); }

  uint32_t pc_local() const { return _pc_local; }
  const WasmLocalDecl* local_decls() const { return _decls; }
  uint32_t num_local_decls() const { return _num_decls; }
};

#endif // CPU_ZERO_WASM_JIT_WASMCODEGEN_HPP
