#pragma once

#include "dolphin/gx/GXEnum.h"
#include "../internal.hpp"

namespace aurora::gx::fifo {

// Reset the CP write-deduplication state whenever the GX shadow state is reinitialized.
void reset_cp_register_cache();

// True while a recorded display list is being replayed. The game's SDK never flushes deferred state (genMode) into a
// list, so genMode copies Aurora recorded must not switch coplanar mode off (SPM mi1_01 front grass).
extern bool g_replayingDisplayList;

// Process a buffer of GX FIFO commands
uint32_t process(const uint8_t* data, uint32_t size, bool bigEndian);
// Process a streaming big-endian guest FIFO chunk, carrying any partial trailing packet to the next call.
void process_stream(const uint8_t* data, uint32_t size);
void reset_stream_carry() noexcept;

// Submit already-packed direct vertex bytes against the current GX state.
bool submit_raw_draw(GXPrimitive prim, GXVtxFmt fmt, const uint8_t* vertices, uint16_t vtxCount,
                     uint32_t vertexBytes);
// Drops cached compiled guest display lists (called on scene change).
void clear_compiled_draw_lists() noexcept;
// The part of submit_raw_draw that reads decoded state: inline, or on the GX thread for a queued raw draw.
bool submit_raw_draw_decoded(GXPrimitive prim, GXVtxFmt fmt, const uint8_t* vertices, uint16_t vtxCount,
                             uint32_t vertexBytes);
// GXApplyBPReg's decode of one BP register word (reg << 24 | value): inline, or on the GX thread in order.
void apply_bp_word(uint32_t word);

} // namespace aurora::gx::fifo
