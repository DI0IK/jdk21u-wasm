#include "precompiled.hpp"
#include "interpreter/bytecodes.hpp"
#include "memory/universe.hpp"
#include "oops/constantPool.inline.hpp"
#include "oops/method.inline.hpp"
#include "oops/objArrayOop.inline.hpp"
#include "runtime/os.hpp"
#include "runtime/signature.hpp"
#include "wasm_jit/wasmIR.hpp"

#include <string.h>

static inline int16_t read_s16(const uint8_t* p) {
  return (int16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static inline uint16_t read_u16(const uint8_t* p) {
  return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static inline int32_t read_s32(const uint8_t* p) {
  return (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
                   ((uint32_t)p[2] << 8)  |  (uint32_t)p[3]);
}

bool WasmMethodIR::is_phase2_supported_method(Method* method) {
  if (method == nullptr) return false;
  if (method->is_native() || method->is_abstract() || method->is_synchronized()) return false;
  if (method->code_size() <= 0 || method->code_size() > 65535) return false;
  if (method->size_of_parameters() > 64 || method->max_locals() > 256 || method->max_stack() > 256) return false;
  // Bail out on @PolymorphicSignature / MethodHandle intrinsics and @CallerSensitive (stack-walking)
  if (method->is_method_handle_intrinsic() || method->caller_sensitive()) return false;
  return true;
}

WasmMethodIR::WasmMethodIR(Method* method)
  : _method(method),
    _code((const uint8_t*)method->code_base()),
    _code_len((uint32_t)method->code_size()),
    _max_locals((uint16_t)method->max_locals()),
    _max_stack((uint16_t)method->max_stack()),
    _blocks(nullptr),
    _num_blocks(0),
    _bci_to_block(nullptr),
    _local_is_oop(nullptr),
    _has_oops(false),
    _fail_reason(WASM_IR_OK),
    _fail_opcode(0) {}

WasmMethodIR::~WasmMethodIR() {
  if (_blocks != nullptr) {
    for (uint32_t i = 0; i < _num_blocks; i++) {
      if (_blocks[i].succs != nullptr) os::free(_blocks[i].succs);
      if (_blocks[i].entry_stack != nullptr) os::free(_blocks[i].entry_stack);
    }
    os::free(_blocks);
    _blocks = nullptr;
  }
  if (_bci_to_block != nullptr) {
    os::free(_bci_to_block);
    _bci_to_block = nullptr;
  }
  if (_local_is_oop != nullptr) {
    os::free(_local_is_oop);
    _local_is_oop = nullptr;
  }
}

static uint32_t decode_insn_len(const uint8_t* code, uint32_t code_len, uint32_t bci, bool& out_supported, uint8_t* out_op = nullptr) {
  out_supported = true;
  uint8_t op = wasm_read_normalized_opcode(code, bci);
  if (out_op != nullptr) *out_op = op;
  switch (op) {
    // 1-byte opcodes
    case 0x00: // nop
    case 0x01: // aconst_null
    case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x07: case 0x08: // iconst_m1..5
    case 0x09: case 0x0A: // lconst_0..1
    case 0x0B: case 0x0C: case 0x0D: // fconst_0..2
    case 0x0E: case 0x0F: // dconst_0..1
    case 0x1A: case 0x1B: case 0x1C: case 0x1D: // iload_0..3
    case 0x1E: case 0x1F: case 0x20: case 0x21: // lload_0..3
    case 0x22: case 0x23: case 0x24: case 0x25: // fload_0..3
    case 0x26: case 0x27: case 0x28: case 0x29: // dload_0..3
    case 0x2A: case 0x2B: case 0x2C: case 0x2D: // aload_0..3
    case 0x2E: case 0x2F: case 0x30: case 0x31: case 0x32: // iaload..aaload
    case 0x33: case 0x34: case 0x35: // baload, caload, saload
    case 0x3B: case 0x3C: case 0x3D: case 0x3E: // istore_0..3
    case 0x3F: case 0x40: case 0x41: case 0x42: // lstore_0..3
    case 0x43: case 0x44: case 0x45: case 0x46: // fstore_0..3
    case 0x47: case 0x48: case 0x49: case 0x4A: // dstore_0..3
    case 0x4B: case 0x4C: case 0x4D: case 0x4E: // astore_0..3
    case 0x4F: case 0x50: case 0x51: case 0x52: case 0x53: // iastore..aastore
    case 0x54: case 0x55: case 0x56: // bastore, castore, sastore
    case 0x57: case 0x58: // pop, pop2
    case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: // dup* / swap
    case 0x60: case 0x61: case 0x62: case 0x63: // add
    case 0x64: case 0x65: case 0x66: case 0x67: // sub
    case 0x68: case 0x69: case 0x6A: case 0x6B: // mul
    case 0x6C: case 0x6D: case 0x6E: case 0x6F: // div
    case 0x70: case 0x71: case 0x72: case 0x73: // irem, lrem, frem, drem
    case 0x74: case 0x75: case 0x76: case 0x77: // neg
    case 0x78: case 0x79: case 0x7A: case 0x7B: case 0x7C: case 0x7D: // shifts
    case 0x7E: case 0x7F: case 0x80: case 0x81: case 0x82: case 0x83: // bitwise
    case 0x85: case 0x86: case 0x87: // i2l, i2f, i2d
    case 0x88: case 0x89: case 0x8A: // l2i, l2f, l2d
    case 0x8B: case 0x8C: case 0x8D: // f2i, f2l, f2d
    case 0x8E: case 0x8F: case 0x90: // d2i, d2l, d2f
    case 0x91: case 0x92: case 0x93: // i2b, i2c, i2s
    case 0x94: case 0x95: case 0x96: case 0x97: case 0x98: // lcmp, fcmp*, dcmp*
    case 0xAC: case 0xAD: case 0xAE: case 0xAF: case 0xB0: case 0xB1: // *return
    case 0xBE: // arraylength
    case 0xBF: // athrow
      return 1;

    // 2-byte opcodes
    case 0x10: // bipush
    case 0x12: // ldc
    case 0x15: case 0x16: case 0x17: case 0x18: case 0x19: // *load
    case 0x36: case 0x37: case 0x38: case 0x39: case 0x3A: // *store
    case 0xBC: // newarray
    case Bytecodes::_fast_aldc:
      return 2;

    // 3-byte opcodes
    case 0x11: // sipush
    case 0x13: case 0x14: // ldc_w, ldc2_w
    case Bytecodes::_fast_aldc_w:
    case 0x84: // iinc
    case 0x99: case 0x9A: case 0x9B: case 0x9C: case 0x9D: case 0x9E: // if*
    case 0x9F: case 0xA0: case 0xA1: case 0xA2: case 0xA3: case 0xA4: // if_icmp*
    case 0xA5: case 0xA6: // if_acmp*
    case 0xA7: // goto
    case 0xB2: case 0xB3: case 0xB4: case 0xB5: // getstatic, putstatic, getfield, putfield
    case 0xB6: case 0xB7: case 0xB8: // invokevirtual, invokespecial, invokestatic
    case 0xBB: case 0xBD: // new, anewarray
    case 0xC0: case 0xC1: // checkcast, instanceof
    case 0xC6: case 0xC7: // ifnull, ifnonnull
      return 3;

    // 5-byte opcodes
    case 0xB9: // invokeinterface
    case 0xBA: // invokedynamic
    case 0xC8: // goto_w
      return 5;

    // wide
    case 0xC4: {
      if (bci + 1 >= code_len) { out_supported = false; return 0; }
      uint8_t sub = code[bci + 1];
      if (sub == 0x84) return 6; // wide iinc
      if ((sub >= 0x15 && sub <= 0x19) || (sub >= 0x36 && sub <= 0x3A)) return 4;
      out_supported = false;
      return 0;
    }

    // tableswitch
    case 0xAA: {
      uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
      uint32_t pos = bci + 1 + pad;
      if (pos + 12 > code_len) { out_supported = false; return 0; }
      int32_t low = read_s32(code + pos + 4);
      int32_t high = read_s32(code + pos + 8);
      if (high < low || (int64_t)high - (int64_t)low > 4096) { out_supported = false; return 0; }
      uint32_t count = (uint32_t)(high - low + 1);
      uint32_t end = pos + 12 + count * 4;
      if (end > code_len) { out_supported = false; return 0; }
      return end - bci;
    }

    // lookupswitch
    case 0xAB: {
      uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
      uint32_t pos = bci + 1 + pad;
      if (pos + 8 > code_len) { out_supported = false; return 0; }
      int32_t npairs = read_s32(code + pos + 4);
      if (npairs < 0 || npairs > 4096) { out_supported = false; return 0; }
      uint32_t end = pos + 8 + (uint32_t)npairs * 8;
      if (end > code_len) { out_supported = false; return 0; }
      return end - bci;
    }

    default:
      out_supported = false;
      return 0;
  }
}

bool WasmMethodIR::discover_blocks() {
  uint8_t* is_leader = (uint8_t*)os::malloc(_code_len, mtCompiler);
  uint8_t* is_valid_bci = (uint8_t*)os::malloc(_code_len, mtCompiler);
  _bci_to_block = (uint32_t*)os::malloc(_code_len * sizeof(uint32_t), mtCompiler);
  if (!is_leader || !is_valid_bci || !_bci_to_block) {
    if (is_leader) os::free(is_leader);
    if (is_valid_bci) os::free(is_valid_bci);
    _fail_reason = WASM_IR_FAIL_OOM;
    return false;
  }
  memset(is_leader, 0, _code_len);
  memset(is_valid_bci, 0, _code_len);
  for (uint32_t i = 0; i < _code_len; i++) _bci_to_block[i] = UINT32_MAX;

  is_leader[0] = 1;

  ConstantPool* cp = _method->constants();
  uint32_t bci = 0;
  while (bci < _code_len) {
    is_valid_bci[bci] = 1;
    bool supported = false;
    uint8_t op = 0;
    uint32_t len = decode_insn_len(_code, _code_len, bci, supported, &op);
    if (!supported || len == 0 || bci + len > _code_len) {
      _fail_reason = supported ? WASM_IR_FAIL_INVALID_BYTECODE : WASM_IR_FAIL_UNSUPPORTED_OPCODE;
      _fail_opcode = op;
      os::free(is_leader);
      os::free(is_valid_bci);
      return false;
    }
    // Validate ldc / ldc_w / ldc2_w constant pool tags
    if (op == 0x12 || op == 0x13) {
      uint16_t idx = (op == 0x12) ? _code[bci + 1] : read_u16(_code + bci + 1);
      if (idx >= (uint16_t)cp->length()) {
        _fail_reason = WASM_IR_FAIL_INVALID_BYTECODE;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      constantTag tag = cp->tag_at(idx);
      if (tag.is_int() || tag.is_float() || tag.is_klass()) {
        // supported
      } else if (tag.is_string()) {
        int obj_idx = cp->cp_to_object_index(idx);
        objArrayOop rr = cp->resolved_references();
        if (rr == nullptr || obj_idx < 0 || obj_idx >= rr->length() ||
            rr->obj_at(obj_idx) == nullptr || rr->obj_at(obj_idx) == Universe::the_null_sentinel()) {
          _fail_reason = WASM_IR_FAIL_UNRESOLVED_KLASS;
          _fail_opcode = op;
          os::free(is_leader); os::free(is_valid_bci); return false;
        }
      } else if (tag.is_unresolved_klass() || tag.is_klass_index()) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_KLASS;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      } else {
        if (tag.is_dynamic_constant()) _fail_reason = WASM_IR_FAIL_LDC_DYNAMIC;
        else _fail_reason = WASM_IR_FAIL_LDC_OTHER;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
    } else if (op == Bytecodes::_fast_aldc || op == Bytecodes::_fast_aldc_w) {
      uint16_t obj_idx = (op == Bytecodes::_fast_aldc) ? _code[bci + 1] : Bytes::get_native_u2((address)(_code + bci + 1));
      objArrayOop rr = cp->resolved_references();
      if (rr == nullptr || obj_idx >= (uint16_t)rr->length() ||
          rr->obj_at(obj_idx) == nullptr || rr->obj_at(obj_idx) == Universe::the_null_sentinel()) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_KLASS;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
    } else if (op == 0x14) {
      uint16_t idx = read_u16(_code + bci + 1);
      if (idx >= (uint16_t)cp->length()) {
        _fail_reason = WASM_IR_FAIL_INVALID_BYTECODE;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      constantTag tag = cp->tag_at(idx);
      if (!tag.is_long() && !tag.is_double()) {
        if (tag.is_dynamic_constant()) _fail_reason = WASM_IR_FAIL_LDC_DYNAMIC;
        else _fail_reason = WASM_IR_FAIL_LDC_OTHER;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
    } else if (op >= 0xB2 && op <= 0xB5) {
      // getstatic/putstatic/getfield/putfield: must be resolved in ConstantPoolCache
      uint16_t cache_idx = Bytes::get_native_u2((address)(_code + bci + 1));
      if (!cp->cache() || cache_idx >= (uint16_t)cp->cache()->length()) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_FIELD;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      ConstantPoolCacheEntry* ce = cp->cache()->entry_at(cache_idx);
      if (!ce->is_resolved((Bytecodes::Code)op)) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_FIELD;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      if (ce->is_volatile()) {
        _fail_reason = WASM_IR_FAIL_UNSUPPORTED_OPCODE;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
    } else if (op == 0xBB || op == 0xBD || op == 0xC0 || op == 0xC1) {
      // new/anewarray/checkcast/instanceof: Klass must be resolved in CP
      uint16_t idx = read_u16(_code + bci + 1);
      if (idx >= (uint16_t)cp->length() || !cp->tag_at(idx).is_klass()) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_KLASS;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      if (op == 0xBB && !cp->resolved_klass_at(idx)->is_instance_klass()) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_KLASS;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
    } else if (op >= 0xB6 && op <= 0xB9) {
      uint16_t cache_idx = Bytes::get_native_u2((address)(_code + bci + 1));
      if (!cp->cache() || cache_idx >= (uint16_t)cp->cache()->length()) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_INVOKE;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      ConstantPoolCacheEntry* ce = cp->cache()->entry_at(cache_idx);
      if (!ce->is_resolved((Bytecodes::Code)op)) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_INVOKE;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      if (op == 0xB8 || op == 0xB7 || ce->is_vfinal()) {
        Method* target = ce->is_vfinal() ? ce->f2_as_vfinal_method() : ce->f1_as_method();
        if (target == nullptr || target->is_method_handle_intrinsic()) {
          _fail_reason = WASM_IR_FAIL_UNSUPPORTED_OPCODE;
          _fail_opcode = op;
          os::free(is_leader); os::free(is_valid_bci); return false;
        }
      }
    } else if (op == 0xBA) {
      int raw_idx = Bytes::get_native_u4((address)(_code + bci + 1));
      u4 indy_idx = cp->decode_invokedynamic_index(raw_idx);
      if (!cp->cache() || indy_idx >= (u4)cp->cache()->resolved_indy_entries_length()) {
        _fail_reason = WASM_IR_FAIL_UNRESOLVED_INDY;
        _fail_opcode = op;
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
    }

    // Mark jump targets & fallthrough leaders
    if ((op >= 0x99 && op <= 0xA7) || op == 0xC6 || op == 0xC7) {
      int32_t target = (int32_t)bci + read_s16(_code + bci + 1);
      if (target < 0 || (uint32_t)target >= _code_len) {
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      is_leader[target] = 1;
      if (bci + len < _code_len) is_leader[bci + len] = 1;
    } else if (op == 0xC8) { // goto_w
      int32_t target = (int32_t)bci + read_s32(_code + bci + 1);
      if (target < 0 || (uint32_t)target >= _code_len) {
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      is_leader[target] = 1;
      if (bci + len < _code_len) is_leader[bci + len] = 1;
    } else if (op == 0xAA) { // tableswitch
      uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
      uint32_t pos = bci + 1 + pad;
      int32_t def_t = (int32_t)bci + read_s32(_code + pos);
      int32_t low = read_s32(_code + pos + 4);
      int32_t high = read_s32(_code + pos + 8);
      if (def_t < 0 || (uint32_t)def_t >= _code_len) {
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      is_leader[def_t] = 1;
      uint32_t count = (uint32_t)(high - low + 1);
      for (uint32_t k = 0; k < count; k++) {
        int32_t t = (int32_t)bci + read_s32(_code + pos + 12 + k * 4);
        if (t < 0 || (uint32_t)t >= _code_len) {
          os::free(is_leader); os::free(is_valid_bci); return false;
        }
        is_leader[t] = 1;
      }
      if (bci + len < _code_len) is_leader[bci + len] = 1;
    } else if (op == 0xAB) { // lookupswitch
      uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
      uint32_t pos = bci + 1 + pad;
      int32_t def_t = (int32_t)bci + read_s32(_code + pos);
      int32_t npairs = read_s32(_code + pos + 4);
      if (def_t < 0 || (uint32_t)def_t >= _code_len) {
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      is_leader[def_t] = 1;
      for (int32_t k = 0; k < npairs; k++) {
        int32_t t = (int32_t)bci + read_s32(_code + pos + 8 + k * 8 + 4);
        if (t < 0 || (uint32_t)t >= _code_len) {
          os::free(is_leader); os::free(is_valid_bci); return false;
        }
        is_leader[t] = 1;
      }
      if (bci + len < _code_len) is_leader[bci + len] = 1;
    } else if ((op >= 0xAC && op <= 0xB1) || op == 0xBF) { // *return, athrow
      if (bci + len < _code_len) is_leader[bci + len] = 1;
    }

    bci += len;
  }

  // Mark all exception handler PCs as leaders
  if (_method->has_exception_handler()) {
    u2 et_len = _method->exception_table_length();
    ExceptionTableElement* et = _method->exception_table_start();
    for (u2 i = 0; i < et_len; i++) {
      if (et[i].handler_pc >= _code_len || !is_valid_bci[et[i].handler_pc]) {
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      is_leader[et[i].handler_pc] = 1;
    }
  }

  // Verify every leader is a valid instruction start and count blocks
  uint32_t count = 0;
  for (uint32_t i = 0; i < _code_len; i++) {
    if (is_leader[i]) {
      if (!is_valid_bci[i]) {
        os::free(is_leader); os::free(is_valid_bci); return false;
      }
      _bci_to_block[i] = count++;
    }
  }

  _num_blocks = count;
  _blocks = (WasmBasicBlock*)os::malloc(_num_blocks * sizeof(WasmBasicBlock), mtCompiler);
  if (!_blocks) {
    os::free(is_leader); os::free(is_valid_bci); return false;
  }
  memset(_blocks, 0, _num_blocks * sizeof(WasmBasicBlock));

  uint32_t blk_idx = 0;
  for (uint32_t i = 0; i < _code_len; i++) {
    if (is_leader[i]) {
      _blocks[blk_idx].id = blk_idx;
      _blocks[blk_idx].start_bci = i;
      _blocks[blk_idx].entry_stack_height = -1;
      if (blk_idx > 0) {
        _blocks[blk_idx - 1].end_bci = i;
      }
      blk_idx++;
    }
  }
  _blocks[_num_blocks - 1].end_bci = _code_len;

  os::free(is_leader);
  os::free(is_valid_bci);
  return true;
}

static bool merge_stack(WasmBasicBlock& target, const WasmSlotType* stack, int32_t height, uint16_t max_stack, bool& out_changed) {
  out_changed = false;
  if (height < 0 || height > max_stack) return false;
  if (target.entry_stack_height == -1) {
    target.entry_stack_height = height;
    if (height > 0) {
      target.entry_stack = (WasmSlotType*)os::malloc(height * sizeof(WasmSlotType), mtCompiler);
      if (!target.entry_stack) return false;
      memcpy(target.entry_stack, stack, height * sizeof(WasmSlotType));
    }
    out_changed = true;
    return true;
  }
  if (target.entry_stack_height != height) return false;
  for (int32_t i = 0; i < height; i++) {
    if (target.entry_stack[i] != stack[i]) return false;
  }
  return true;
}

bool WasmMethodIR::simulate_types() {
  uint32_t* worklist = (uint32_t*)os::malloc(_num_blocks * sizeof(uint32_t), mtCompiler);
  uint8_t* in_worklist = (uint8_t*)os::malloc(_num_blocks, mtCompiler);
  WasmSlotType* stack = (WasmSlotType*)os::malloc((_max_stack + 4) * sizeof(WasmSlotType), mtCompiler);
  if (!worklist || !in_worklist || !stack) {
    if (worklist) os::free(worklist);
    if (in_worklist) os::free(in_worklist);
    if (stack) os::free(stack);
    return false;
  }
  memset(in_worklist, 0, _num_blocks);

  if (_max_locals > 0) {
    _local_is_oop = (bool*)os::malloc(_max_locals * sizeof(bool), mtCompiler);
    if (!_local_is_oop) {
      os::free(worklist); os::free(in_worklist); os::free(stack); return false;
    }
    memset(_local_is_oop, 0, _max_locals * sizeof(bool));
    int pslot = 0;
    if (!_method->is_static()) {
      _local_is_oop[0] = true;
      _has_oops = true;
      pslot++;
    }
    for (SignatureStream ss(_method->signature()); !ss.at_return_type(); ss.next()) {
      BasicType bt = ss.type();
      if (bt == T_OBJECT || bt == T_ARRAY) {
        if (pslot < _max_locals) {
          _local_is_oop[pslot] = true;
          _has_oops = true;
        }
        pslot += 1;
      } else if (bt == T_LONG || bt == T_DOUBLE) {
        pslot += 2;
      } else {
        pslot += 1;
      }
    }
  }

  _blocks[0].entry_stack_height = 0;
  uint32_t wl_head = 0, wl_tail = 0, wl_count = 0;
  auto wl_push = [&](uint32_t b) {
    if (!in_worklist[b]) {
      worklist[wl_tail] = b;
      wl_tail = (wl_tail + 1) % _num_blocks;
      wl_count++;
      in_worklist[b] = 1;
    }
  };
  wl_push(0);

  // Seed all exception handler blocks with [SLOT_OOP]
  if (_method->has_exception_handler()) {
    _has_oops = true;
    u2 et_len = _method->exception_table_length();
    ExceptionTableElement* et = _method->exception_table_start();
    WasmSlotType exc_stack[1] = { SLOT_OOP };
    for (u2 i = 0; i < et_len; i++) {
      uint32_t h_blk = block_at_bci(et[i].handler_pc);
      if (h_blk == UINT32_MAX) {
        os::free(worklist); os::free(in_worklist); os::free(stack); return false;
      }
      bool changed = false;
      if (!merge_stack(_blocks[h_blk], exc_stack, 1, _max_stack, changed)) {
        os::free(worklist); os::free(in_worklist); os::free(stack); return false;
      }
      if (changed) wl_push(h_blk);
    }
  }

  ConstantPool* cp = _method->constants();

  while (wl_count > 0) {
    uint32_t bid = worklist[wl_head];
    wl_head = (wl_head + 1) % _num_blocks;
    wl_count--;
    in_worklist[bid] = 0;
    WasmBasicBlock& blk = _blocks[bid];

    int32_t sp = blk.entry_stack_height;
    if (sp > 0) memcpy(stack, blk.entry_stack, sp * sizeof(WasmSlotType));

    auto push = [&](WasmSlotType t) -> bool {
      if (sp >= _max_stack) return false;
      stack[sp++] = t;
      return true;
    };
    auto push2 = [&](WasmSlotType t) -> bool {
      if (sp + 2 > _max_stack) return false;
      stack[sp++] = t;
      stack[sp++] = SLOT_TOP;
      return true;
    };
    auto pop = [&]() -> WasmSlotType {
      if (sp <= 0) return SLOT_VOID;
      return stack[--sp];
    };
    auto pop2 = [&](WasmSlotType expected) -> bool {
      if (sp < 2) return false;
      if (stack[sp - 1] != SLOT_TOP || stack[sp - 2] != expected) return false;
      sp -= 2;
      return true;
    };

    bool terminated = false;
    uint32_t bci = blk.start_bci;
    while (bci < blk.end_bci) {
      bool supported = false;
      uint8_t op = 0;
      uint32_t len = decode_insn_len(_code, _code_len, bci, supported, &op);
      if (!supported) {
        os::free(worklist); os::free(in_worklist); os::free(stack); return false;
      }
      bool ok = true;

      switch (op) {
        case 0x00: break; // nop
        case 0x01: ok = push(SLOT_OOP); _has_oops = true; break; // aconst_null
        case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x07: case 0x08:
        case 0x10: case 0x11: // iconst / bipush / sipush
          ok = push(SLOT_INT); break;
        case 0x09: case 0x0A: ok = push2(SLOT_LONG); break;
        case 0x0B: case 0x0C: case 0x0D: ok = push(SLOT_FLOAT); break;
        case 0x0E: case 0x0F: ok = push2(SLOT_DOUBLE); break;
        case 0x12: case 0x13: {
          uint16_t idx = (op == 0x12) ? _code[bci + 1] : read_u16(_code + bci + 1);
          constantTag tag = cp->tag_at(idx);
          if (tag.is_float()) ok = push(SLOT_FLOAT);
          else if (tag.is_string() || tag.is_klass()) { _has_oops = true; ok = push(SLOT_OOP); }
          else ok = push(SLOT_INT);
          break;
        }
        case Bytecodes::_fast_aldc:
        case Bytecodes::_fast_aldc_w:
          _has_oops = true;
          ok = push(SLOT_OOP);
          break;
        case 0x14: {
          uint16_t idx = read_u16(_code + bci + 1);
          constantTag tag = cp->tag_at(idx);
          ok = push2(tag.is_double() ? SLOT_DOUBLE : SLOT_LONG);
          break;
        }
        case 0x15: case 0x1A: case 0x1B: case 0x1C: case 0x1D: ok = push(SLOT_INT); break;
        case 0x16: case 0x1E: case 0x1F: case 0x20: case 0x21: ok = push2(SLOT_LONG); break;
        case 0x17: case 0x22: case 0x23: case 0x24: case 0x25: ok = push(SLOT_FLOAT); break;
        case 0x18: case 0x26: case 0x27: case 0x28: case 0x29: ok = push2(SLOT_DOUBLE); break;
        case 0x19:
          if (_code[bci + 1] < _max_locals) { _local_is_oop[_code[bci + 1]] = true; _has_oops = true; }
          ok = push(SLOT_OOP); break;
        case 0x2A: case 0x2B: case 0x2C: case 0x2D:
          if ((op - 0x2A) < _max_locals) { _local_is_oop[op - 0x2A] = true; _has_oops = true; }
          ok = push(SLOT_OOP); break;

        case 0x2E: case 0x33: case 0x34: case 0x35: // iaload, baload, caload, saload
          ok = (pop() == SLOT_INT) && (pop() == SLOT_OOP) && push(SLOT_INT); break;
        case 0x2F: // laload
          ok = (pop() == SLOT_INT) && (pop() == SLOT_OOP) && push2(SLOT_LONG); break;
        case 0x30: // faload
          ok = (pop() == SLOT_INT) && (pop() == SLOT_OOP) && push(SLOT_FLOAT); break;
        case 0x31: // daload
          ok = (pop() == SLOT_INT) && (pop() == SLOT_OOP) && push2(SLOT_DOUBLE); break;
        case 0x32: // aaload
          _has_oops = true;
          ok = (pop() == SLOT_INT) && (pop() == SLOT_OOP) && push(SLOT_OOP); break;

        case 0x36: case 0x3B: case 0x3C: case 0x3D: case 0x3E: ok = (pop() == SLOT_INT); break;
        case 0x37: case 0x3F: case 0x40: case 0x41: case 0x42: ok = pop2(SLOT_LONG); break;
        case 0x38: case 0x43: case 0x44: case 0x45: case 0x46: ok = (pop() == SLOT_FLOAT); break;
        case 0x39: case 0x47: case 0x48: case 0x49: case 0x4A: ok = pop2(SLOT_DOUBLE); break;
        case 0x3A:
          if (_code[bci + 1] < _max_locals) { _local_is_oop[_code[bci + 1]] = true; _has_oops = true; }
          ok = (pop() == SLOT_OOP); break;
        case 0x4B: case 0x4C: case 0x4D: case 0x4E:
          if ((op - 0x4B) < _max_locals) { _local_is_oop[op - 0x4B] = true; _has_oops = true; }
          ok = (pop() == SLOT_OOP); break;

        case 0x4F: case 0x54: case 0x55: case 0x56: // iastore, bastore, castore, sastore
          ok = (pop() == SLOT_INT) && (pop() == SLOT_INT) && (pop() == SLOT_OOP); break;
        case 0x50: // lastore
          ok = pop2(SLOT_LONG) && (pop() == SLOT_INT) && (pop() == SLOT_OOP); break;
        case 0x51: // fastore
          ok = (pop() == SLOT_FLOAT) && (pop() == SLOT_INT) && (pop() == SLOT_OOP); break;
        case 0x52: // dastore
          ok = pop2(SLOT_DOUBLE) && (pop() == SLOT_INT) && (pop() == SLOT_OOP); break;
        case 0x53: // aastore
          ok = (pop() == SLOT_OOP) && (pop() == SLOT_INT) && (pop() == SLOT_OOP); break;

        case 0x57: ok = (pop() != SLOT_VOID); break; // pop
        case 0x58: ok = (pop() != SLOT_VOID) && (pop() != SLOT_VOID); break; // pop2
        case 0x59: { // dup
          if (sp < 1 || stack[sp - 1] == SLOT_TOP) ok = false;
          else ok = push(stack[sp - 1]);
          break;
        }
        case 0x5A: { // dup_x1
          if (sp < 2 || stack[sp - 1] == SLOT_TOP || stack[sp - 2] == SLOT_TOP) ok = false;
          else if (sp + 1 > _max_stack) ok = false;
          else {
            WasmSlotType v1 = stack[sp - 1], v2 = stack[sp - 2];
            stack[sp - 2] = v1; stack[sp - 1] = v2; stack[sp] = v1; sp++;
          }
          break;
        }
        case 0x5B: { // dup_x2
          if (sp < 3 || stack[sp - 1] == SLOT_TOP || sp + 1 > _max_stack) ok = false;
          else {
            WasmSlotType v1 = stack[sp - 1], v2 = stack[sp - 2], v3 = stack[sp - 3];
            stack[sp - 3] = v1; stack[sp - 2] = v3; stack[sp - 1] = v2; stack[sp] = v1; sp++;
          }
          break;
        }
        case 0x5C: { // dup2
          if (sp < 2 || sp + 2 > _max_stack) ok = false;
          else {
            WasmSlotType v1 = stack[sp - 1], v2 = stack[sp - 2];
            stack[sp] = v2; stack[sp + 1] = v1; sp += 2;
          }
          break;
        }
        case 0x5D: { // dup2_x1
          if (sp < 3 || sp + 2 > _max_stack) ok = false;
          else {
            WasmSlotType v1 = stack[sp - 1], v2 = stack[sp - 2], v3 = stack[sp - 3];
            stack[sp - 3] = v2; stack[sp - 2] = v1; stack[sp - 1] = v3;
            stack[sp] = v2; stack[sp + 1] = v1; sp += 2;
          }
          break;
        }
        case 0x5E: { // dup2_x2
          if (sp < 4 || sp + 2 > _max_stack) ok = false;
          else {
            WasmSlotType v1 = stack[sp - 1], v2 = stack[sp - 2], v3 = stack[sp - 3], v4 = stack[sp - 4];
            stack[sp - 4] = v2; stack[sp - 3] = v1; stack[sp - 2] = v4; stack[sp - 1] = v3;
            stack[sp] = v2; stack[sp + 1] = v1; sp += 2;
          }
          break;
        }
        case 0x5F: { // swap
          if (sp < 2 || stack[sp - 1] == SLOT_TOP || stack[sp - 2] == SLOT_TOP) ok = false;
          else {
            WasmSlotType tmp = stack[sp - 1];
            stack[sp - 1] = stack[sp - 2];
            stack[sp - 2] = tmp;
          }
          break;
        }

        // int binary ops
        case 0x60: case 0x64: case 0x68: case 0x6C: case 0x70:
        case 0x78: case 0x7A: case 0x7C: case 0x7E: case 0x80: case 0x82:
          ok = (pop() == SLOT_INT) && (pop() == SLOT_INT) && push(SLOT_INT); break;
        // long binary ops
        case 0x61: case 0x65: case 0x69: case 0x6D: case 0x71:
        case 0x7F: case 0x81: case 0x83:
          ok = pop2(SLOT_LONG) && pop2(SLOT_LONG) && push2(SLOT_LONG); break;
        // long shifts (long, int -> long)
        case 0x79: case 0x7B: case 0x7D:
          ok = (pop() == SLOT_INT) && pop2(SLOT_LONG) && push2(SLOT_LONG); break;
        // float binary ops
        case 0x62: case 0x66: case 0x6A: case 0x6E: case 0x72:
          ok = (pop() == SLOT_FLOAT) && (pop() == SLOT_FLOAT) && push(SLOT_FLOAT); break;
        // double binary ops
        case 0x63: case 0x67: case 0x6B: case 0x6F: case 0x73:
          ok = pop2(SLOT_DOUBLE) && pop2(SLOT_DOUBLE) && push2(SLOT_DOUBLE); break;

        case 0x74: ok = (pop() == SLOT_INT) && push(SLOT_INT); break;
        case 0x75: ok = pop2(SLOT_LONG) && push2(SLOT_LONG); break;
        case 0x76: ok = (pop() == SLOT_FLOAT) && push(SLOT_FLOAT); break;
        case 0x77: ok = pop2(SLOT_DOUBLE) && push2(SLOT_DOUBLE); break;
        case 0x84: break; // iinc

        case 0x85: ok = (pop() == SLOT_INT) && push2(SLOT_LONG); break;
        case 0x86: ok = (pop() == SLOT_INT) && push(SLOT_FLOAT); break;
        case 0x87: ok = (pop() == SLOT_INT) && push2(SLOT_DOUBLE); break;
        case 0x88: ok = pop2(SLOT_LONG) && push(SLOT_INT); break;
        case 0x89: ok = pop2(SLOT_LONG) && push(SLOT_FLOAT); break;
        case 0x8A: ok = pop2(SLOT_LONG) && push2(SLOT_DOUBLE); break;
        case 0x8B: ok = (pop() == SLOT_FLOAT) && push(SLOT_INT); break;
        case 0x8C: ok = (pop() == SLOT_FLOAT) && push2(SLOT_LONG); break;
        case 0x8D: ok = (pop() == SLOT_FLOAT) && push2(SLOT_DOUBLE); break;
        case 0x8E: ok = pop2(SLOT_DOUBLE) && push(SLOT_INT); break;
        case 0x8F: ok = pop2(SLOT_DOUBLE) && push2(SLOT_LONG); break;
        case 0x90: ok = pop2(SLOT_DOUBLE) && push(SLOT_FLOAT); break;
        case 0x91: case 0x92: case 0x93: ok = (pop() == SLOT_INT) && push(SLOT_INT); break;

        case 0x94: ok = pop2(SLOT_LONG) && pop2(SLOT_LONG) && push(SLOT_INT); break;
        case 0x95: case 0x96: ok = (pop() == SLOT_FLOAT) && (pop() == SLOT_FLOAT) && push(SLOT_INT); break;
        case 0x97: case 0x98: ok = pop2(SLOT_DOUBLE) && pop2(SLOT_DOUBLE) && push(SLOT_INT); break;

        case 0xBE: ok = (pop() == SLOT_OOP) && push(SLOT_INT); break;

        case 0xB2: case 0xB4: { // getstatic, getfield
          if (op == 0xB4) ok = (pop() == SLOT_OOP);
          if (ok) {
            uint16_t cache_idx = Bytes::get_native_u2((address)(_code + bci + 1));
            TosState tos = cp->cache()->entry_at(cache_idx)->flag_state();
            if (tos == ltos) ok = push2(SLOT_LONG);
            else if (tos == dtos) ok = push2(SLOT_DOUBLE);
            else if (tos == ftos) ok = push(SLOT_FLOAT);
            else if (tos == atos) { _has_oops = true; ok = push(SLOT_OOP); }
            else ok = push(SLOT_INT);
          }
          break;
        }
        case 0xB3: case 0xB5: { // putstatic, putfield
          uint16_t cache_idx = Bytes::get_native_u2((address)(_code + bci + 1));
          TosState tos = cp->cache()->entry_at(cache_idx)->flag_state();
          if (tos == ltos) ok = pop2(SLOT_LONG);
          else if (tos == dtos) ok = pop2(SLOT_DOUBLE);
          else if (tos == ftos) ok = (pop() == SLOT_FLOAT);
          else if (tos == atos) ok = (pop() == SLOT_OOP);
          else ok = (pop() == SLOT_INT);
          if (ok && op == 0xB5) ok = (pop() == SLOT_OOP);
          break;
        }
        case 0xBB: // new
          _has_oops = true;
          ok = push(SLOT_OOP);
          break;
        case 0xBC: case 0xBD: // newarray, anewarray
          _has_oops = true;
          ok = (pop() == SLOT_INT) && push(SLOT_OOP);
          break;
        case 0xC0: // checkcast
          ok = (pop() == SLOT_OOP) && push(SLOT_OOP);
          break;
        case 0xC1: // instanceof
          ok = (pop() == SLOT_OOP) && push(SLOT_INT);
          break;
        case 0xB6: case 0xB7: case 0xB8: case 0xB9: case 0xBA: { // invoke*
          Symbol* sig = nullptr;
          if (op == 0xBA) {
            int raw_idx = Bytes::get_native_u4((address)(_code + bci + 1));
            u4 indy_idx = cp->decode_invokedynamic_index(raw_idx);
            ResolvedIndyEntry* indy_info = cp->cache()->resolved_indy_entry_at(indy_idx);
            sig = cp->uncached_signature_ref_at(indy_info->constant_pool_index());
          } else {
            uint16_t cache_idx = Bytes::get_native_u2((address)(_code + bci + 1));
            ConstantPoolCacheEntry* ce = cp->cache()->entry_at(cache_idx);
            sig = cp->uncached_signature_ref_at(ce->constant_pool_index());
          }
          // Count and pop parameter types in reverse order
          BasicType param_types[64];
          int nparams = 0;
          BasicType ret_bt = T_VOID;
          for (SignatureStream ss(sig); ; ss.next()) {
            if (ss.at_return_type()) {
              ret_bt = ss.type();
              break;
            }
            if (nparams >= 64) { ok = false; break; }
            param_types[nparams++] = ss.type();
          }
          if (ok) {
            for (int p = nparams - 1; p >= 0 && ok; p--) {
              BasicType bt = param_types[p];
              if (bt == T_LONG) ok = pop2(SLOT_LONG);
              else if (bt == T_DOUBLE) ok = pop2(SLOT_DOUBLE);
              else if (bt == T_FLOAT) ok = (pop() == SLOT_FLOAT);
              else if (bt == T_OBJECT || bt == T_ARRAY) ok = (pop() == SLOT_OOP);
              else ok = (pop() == SLOT_INT);
            }
            if (ok && op != 0xB8 && op != 0xBA) {
              ok = (pop() == SLOT_OOP); // receiver
            }
            if (ok) {
              if (ret_bt == T_LONG) ok = push2(SLOT_LONG);
              else if (ret_bt == T_DOUBLE) ok = push2(SLOT_DOUBLE);
              else if (ret_bt == T_FLOAT) ok = push(SLOT_FLOAT);
              else if (ret_bt == T_OBJECT || ret_bt == T_ARRAY) { _has_oops = true; ok = push(SLOT_OOP); }
              else if (ret_bt != T_VOID) ok = push(SLOT_INT);
            }
          }
          break;
        }
        case 0xBF: // athrow
          ok = (pop() == SLOT_OOP);
          terminated = true;
          break;
        case 0xC2: case 0xC3: // monitorenter, monitorexit
          ok = (pop() == SLOT_OOP);
          break;

        case 0xC4: { // wide
          uint8_t sub = _code[bci + 1];
          if (sub == 0x15) ok = push(SLOT_INT);
          else if (sub == 0x16) ok = push2(SLOT_LONG);
          else if (sub == 0x17) ok = push(SLOT_FLOAT);
          else if (sub == 0x18) ok = push2(SLOT_DOUBLE);
          else if (sub == 0x19) {
            uint16_t widx = read_u16(_code + bci + 2);
            if (widx < _max_locals) { _local_is_oop[widx] = true; _has_oops = true; }
            ok = push(SLOT_OOP);
          }
          else if (sub == 0x36) ok = (pop() == SLOT_INT);
          else if (sub == 0x37) ok = pop2(SLOT_LONG);
          else if (sub == 0x38) ok = (pop() == SLOT_FLOAT);
          else if (sub == 0x39) ok = pop2(SLOT_DOUBLE);
          else if (sub == 0x3A) {
            uint16_t widx = read_u16(_code + bci + 2);
            if (widx < _max_locals) { _local_is_oop[widx] = true; _has_oops = true; }
            ok = (pop() == SLOT_OOP);
          }
          break;
        }

        // Branches & returns
        case 0x99: case 0x9A: case 0x9B: case 0x9C: case 0x9D: case 0x9E: {
          ok = (pop() == SLOT_INT);
          if (ok) {
            uint32_t t_blk = block_at_bci((uint32_t)((int32_t)bci + read_s16(_code + bci + 1)));
            uint32_t f_blk = block_at_bci(bci + len);
            if (t_blk == UINT32_MAX || f_blk == UINT32_MAX) ok = false;
            else {
              uint32_t succs[2] = { t_blk, f_blk };
              for (int s = 0; s < 2; s++) {
                bool changed = false;
                if (!merge_stack(_blocks[succs[s]], stack, sp, _max_stack, changed)) { ok = false; break; }
                if (changed) wl_push(succs[s]);
                if (succs[s] <= bid) _blocks[succs[s]].is_loop_header = true;
              }
            }
            terminated = true;
          }
          break;
        }
        case 0x9F: case 0xA0: case 0xA1: case 0xA2: case 0xA3: case 0xA4: {
          ok = (pop() == SLOT_INT) && (pop() == SLOT_INT);
          if (ok) {
            uint32_t t_blk = block_at_bci((uint32_t)((int32_t)bci + read_s16(_code + bci + 1)));
            uint32_t f_blk = block_at_bci(bci + len);
            if (t_blk == UINT32_MAX || f_blk == UINT32_MAX) ok = false;
            else {
              uint32_t succs[2] = { t_blk, f_blk };
              for (int s = 0; s < 2; s++) {
                bool changed = false;
                if (!merge_stack(_blocks[succs[s]], stack, sp, _max_stack, changed)) { ok = false; break; }
                if (changed) wl_push(succs[s]);
                if (succs[s] <= bid) _blocks[succs[s]].is_loop_header = true;
              }
            }
            terminated = true;
          }
          break;
        }
        case 0xA5: case 0xA6: {
          ok = (pop() == SLOT_OOP) && (pop() == SLOT_OOP);
          if (ok) {
            uint32_t t_blk = block_at_bci((uint32_t)((int32_t)bci + read_s16(_code + bci + 1)));
            uint32_t f_blk = block_at_bci(bci + len);
            if (t_blk == UINT32_MAX || f_blk == UINT32_MAX) ok = false;
            else {
              uint32_t succs[2] = { t_blk, f_blk };
              for (int s = 0; s < 2; s++) {
                bool changed = false;
                if (!merge_stack(_blocks[succs[s]], stack, sp, _max_stack, changed)) { ok = false; break; }
                if (changed) wl_push(succs[s]);
                if (succs[s] <= bid) _blocks[succs[s]].is_loop_header = true;
              }
            }
            terminated = true;
          }
          break;
        }
        case 0xC6: case 0xC7: {
          ok = (pop() == SLOT_OOP);
          if (ok) {
            uint32_t t_blk = block_at_bci((uint32_t)((int32_t)bci + read_s16(_code + bci + 1)));
            uint32_t f_blk = block_at_bci(bci + len);
            if (t_blk == UINT32_MAX || f_blk == UINT32_MAX) ok = false;
            else {
              uint32_t succs[2] = { t_blk, f_blk };
              for (int s = 0; s < 2; s++) {
                bool changed = false;
                if (!merge_stack(_blocks[succs[s]], stack, sp, _max_stack, changed)) { ok = false; break; }
                if (changed) wl_push(succs[s]);
                if (succs[s] <= bid) _blocks[succs[s]].is_loop_header = true;
              }
            }
            terminated = true;
          }
          break;
        }
        case 0xA7: case 0xC8: {
          int32_t target = (op == 0xA7) ? ((int32_t)bci + read_s16(_code + bci + 1))
                                        : ((int32_t)bci + read_s32(_code + bci + 1));
          uint32_t t_blk = block_at_bci((uint32_t)target);
          if (t_blk == UINT32_MAX) ok = false;
          else {
            bool changed = false;
            ok = merge_stack(_blocks[t_blk], stack, sp, _max_stack, changed);
            if (ok && changed) wl_push(t_blk);
            if (t_blk <= bid) _blocks[t_blk].is_loop_header = true;
          }
          terminated = true;
          break;
        }
        case 0xAA: { // tableswitch
          ok = (pop() == SLOT_INT);
          if (ok) {
            uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
            uint32_t pos = bci + 1 + pad;
            uint32_t def_blk = block_at_bci((uint32_t)((int32_t)bci + read_s32(_code + pos)));
            int32_t low = read_s32(_code + pos + 4);
            int32_t high = read_s32(_code + pos + 8);
            if (def_blk == UINT32_MAX) { ok = false; break; }
            bool changed = false;
            if (!merge_stack(_blocks[def_blk], stack, sp, _max_stack, changed)) { ok = false; break; }
            if (changed) wl_push(def_blk);
            if (def_blk <= bid) _blocks[def_blk].is_loop_header = true;
            uint32_t count = (uint32_t)(high - low + 1);
            for (uint32_t k = 0; k < count; k++) {
              uint32_t t_blk = block_at_bci((uint32_t)((int32_t)bci + read_s32(_code + pos + 12 + k * 4)));
              if (t_blk == UINT32_MAX || !merge_stack(_blocks[t_blk], stack, sp, _max_stack, changed)) { ok = false; break; }
              if (changed) wl_push(t_blk);
              if (t_blk <= bid) _blocks[t_blk].is_loop_header = true;
            }
            terminated = true;
          }
          break;
        }
        case 0xAB: { // lookupswitch
          ok = (pop() == SLOT_INT);
          if (ok) {
            uint32_t pad = (4 - ((bci + 1) & 3)) & 3;
            uint32_t pos = bci + 1 + pad;
            uint32_t def_blk = block_at_bci((uint32_t)((int32_t)bci + read_s32(_code + pos)));
            int32_t npairs = read_s32(_code + pos + 4);
            if (def_blk == UINT32_MAX) { ok = false; break; }
            bool changed = false;
            if (!merge_stack(_blocks[def_blk], stack, sp, _max_stack, changed)) { ok = false; break; }
            if (changed) wl_push(def_blk);
            if (def_blk <= bid) _blocks[def_blk].is_loop_header = true;
            for (int32_t k = 0; k < npairs; k++) {
              uint32_t t_blk = block_at_bci((uint32_t)((int32_t)bci + read_s32(_code + pos + 8 + k * 8 + 4)));
              if (t_blk == UINT32_MAX || !merge_stack(_blocks[t_blk], stack, sp, _max_stack, changed)) { ok = false; break; }
              if (changed) wl_push(t_blk);
              if (t_blk <= bid) _blocks[t_blk].is_loop_header = true;
            }
            terminated = true;
          }
          break;
        }
        case 0xAC: ok = (pop() == SLOT_INT); terminated = true; break;
        case 0xAD: ok = pop2(SLOT_LONG); terminated = true; break;
        case 0xAE: ok = (pop() == SLOT_FLOAT); terminated = true; break;
        case 0xAF: ok = pop2(SLOT_DOUBLE); terminated = true; break;
        case 0xB0: ok = (pop() == SLOT_OOP); terminated = true; break;
        case 0xB1: terminated = true; break;

        default: ok = false; break;
      }

      if (!ok) {
        os::free(worklist); os::free(in_worklist); os::free(stack); return false;
      }
      bci += len;
    }

    // Fallthrough to next block if not terminated by a branch/return
    if (!terminated) {
      if (bid + 1 >= _num_blocks) {
        os::free(worklist); os::free(in_worklist); os::free(stack); return false;
      }
      bool changed = false;
      if (!merge_stack(_blocks[bid + 1], stack, sp, _max_stack, changed)) {
        os::free(worklist); os::free(in_worklist); os::free(stack); return false;
      }
      if (changed) wl_push(bid + 1);
    }
  }

  os::free(worklist);
  os::free(in_worklist);
  os::free(stack);
  return true;
}

bool WasmMethodIR::build() {
  if (!discover_blocks()) {
    if (_fail_reason == WASM_IR_OK) _fail_reason = WASM_IR_FAIL_INVALID_BYTECODE;
    return false;
  }
  if (!simulate_types()) {
    _fail_reason = WASM_IR_FAIL_SIMULATE_TYPES;
    return false;
  }
  return true;
}
