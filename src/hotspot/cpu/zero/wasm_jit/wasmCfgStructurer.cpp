#include "precompiled.hpp"
#include "wasm_jit/wasmCfgStructurer.hpp"

bool WasmCfgStructurer::emit_cfg(const WasmMethodIR& ir, WasmCodegen& cg, WasmByteBuffer& out) {
  cg.emit_prologue_wrapper();

  uint32_t n = ir.num_blocks();
  if (n == 0) return false;

  if (n == 1) {
    // Single basic block: emit directly with no loop/dispatch overhead
    return cg.emit_block(0, 0, true);
  }

  // Multi-block PC-dispatch state machine:
  // $pc = 0;
  // block $exit
  //   loop $dispatch
  //     block $b_{n-1} ... block $b_1 ... block $b_0
  //       local.get $pc
  //       br_table 0 1 ... (n-1) $exit
  //     end ($b_0) -> BB 0 (sets $pc and br $dispatch)
  //     ...
  //     end ($b_{n-1}) -> BB n-1
  //   end ($dispatch)
  // end ($exit)

  // local.set $pc (i32.const 0)
  out.write_u8(0x41); out.write_s32_leb(0);
  out.write_u8(0x21); out.write_u32_leb(cg.pc_local());

  // block $exit (void)
  out.write_u8(0x02); out.write_u8(WASM_TYPE_VOID);
  // loop $dispatch (void)
  out.write_u8(0x03); out.write_u8(WASM_TYPE_VOID);

  for (uint32_t i = 0; i < n; i++) {
    out.write_u8(0x02); out.write_u8(WASM_TYPE_VOID); // block $b_{n-1-i}
  }

  // local.get $pc
  out.write_u8(0x20); out.write_u32_leb(cg.pc_local());
  // br_table 0 1 ... (n-1) default=(n+1 -> $exit)
  out.write_u8(0x0E);
  out.write_u32_leb(n);
  for (uint32_t i = 0; i < n; i++) {
    out.write_u32_leb(i);
  }
  out.write_u32_leb(n + 1); // default: break out of $dispatch and $exit

  for (uint32_t i = 0; i < n; i++) {
    out.write_u8(0x0B); // end block $b_i
    // Inside $dispatch, depth to $dispatch is (n - 1 - i)
    uint32_t dispatch_depth = n - 1 - i;
    if (!cg.emit_block(i, dispatch_depth, false)) {
      return false;
    }
  }

  out.write_u8(0x0B); // end loop $dispatch
  out.write_u8(0x0B); // end block $exit
  return true;
}
