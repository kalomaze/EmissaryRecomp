// SPDX-License-Identifier: GPL-2.0-or-later
//
// gc_host: a GX command-stream walker. It keeps the CP vertex-format state (VCD / VAT) so it can size draw commands,
// reports every BP register write (the PE token / draw-done / EFB copy registers live there) from the FIFO and from
// the display lists it calls, tracks the register state and TMEM a Dolphin FIFO log snapshots, and can record frames
// as one. It does not render.
#pragma once

#include "dff_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace gc {

class GxFifo {
public:
    // BP write (register, 24-bit value). `fromDl`: inside a called display list.
    void (*onBp)(void* user, uint8_t reg, uint32_t value, bool fromDl) = nullptr;
    void* onBpUser = nullptr;
    // Guest MEM1, read in place (display lists, TLUTs, indexed XF loads, frame images): `ram` + (physical address &
    // ramMask) must be readable for any in-range span (Poyo's guest window repeats MEM1 past its end).
    const uint8_t* ram = nullptr;
    uint32_t ramMask = 0x01FFFFFFu;

    // Appends FIFO bytes (gather-pipe runs) and walks every complete command.
    void Push(const uint8_t* bytes, uint32_t size);

    uint64_t draws = 0, vertices = 0, bpWrites = 0, dlCalls = 0, unknownOps = 0, xfbCopies = 0;

    // Records frames [from, from + count) (counted by EFB-to-XFB copies) as a Dolphin FIFO log: the register state
    // tracked so far as the header's snapshot, a full MEM1 image at the start of every frame, then the FIFO bytes.
    void RecordDff(const std::string& path, uint32_t from, uint32_t count, const std::string& gameId);
    bool recordDone = false;

    // GX state, as Dolphin's FIFO recorder snapshots it.
    uint32_t bp[256] = {}, cp[256] = {}, xf[4096] = {}, xfRegs[88] = {};
    std::vector<uint8_t> tmem = std::vector<uint8_t>(1u << 20);

private:
    void BeginDffFrame();
    void EndFrame();
    std::string dffPath_, dffGame_;
    uint32_t dffFrom_ = 0, dffCount_ = 0;
    bool recording_ = false;
    aurora::dff::DffFile dff_;
    uint32_t bpMask_ = 0xFFFFFF;
    bool frameEnd_ = false;

    // Length of the command at p (n bytes available), 0 when incomplete; walks it when complete.
    uint32_t Walk(const uint8_t* p, uint32_t n, bool fromDl, int depth);
    // Walks every complete command of [p, p + n) and returns the bytes walked (the rest is an incomplete command).
    uint32_t WalkRun(const uint8_t* p, uint32_t n);
    uint32_t VertexSize(uint32_t vat);       // cached per format until VCD / VAT change
    uint32_t ComputeVertexSize(uint32_t vat) const;
    const uint8_t* Ram(uint32_t address) const { return ram + (address & ramMask); }

    std::vector<uint8_t> pending_;  // an incomplete command carried to the next Push
    uint32_t vcdLo_ = 0, vcdHi_ = 0;
    uint32_t vatA_[8] = {}, vatB_[8] = {}, vatC_[8] = {};
    uint32_t vertexSize_[8] = {};
    uint8_t vertexSizeValid_ = 0;  // bit per format
};

}  // namespace gc
