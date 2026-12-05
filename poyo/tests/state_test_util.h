// Shared architectural State comparison and random State generation for Poyo tests.
#pragma once

#include "harness.h"

#include "isa/cr.h"
#include "poyo/state.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

namespace poyo_test {

inline bool SameState(const poyo::State& a, const poyo::State& b, std::string* diff = nullptr, bool comparePc = true) {
    char buf[200];
    auto fail = [&](const char* what, uint64_t x, uint64_t y) {
        std::snprintf(buf, sizeof buf, "%s: ref 0x%" PRIx64 " vs compiled 0x%" PRIx64, what, x, y);
        if (diff) *diff = buf;
        return false;
    };
    char name[32];
    for (int i = 0; i < 32; ++i) {
        if (a.gpr[i] != b.gpr[i]) {
            std::snprintf(name, sizeof name, "r%d", i);
            return fail(name, a.gpr[i], b.gpr[i]);
        }
    }
    for (int i = 0; i < 32; ++i) {
        if (a.fpr[i].ps0 != b.fpr[i].ps0) {
            std::snprintf(name, sizeof name, "f%d.ps0", i);
            return fail(name, a.fpr[i].ps0, b.fpr[i].ps0);
        }
        if (a.fpr[i].ps1 != b.fpr[i].ps1) {
            std::snprintf(name, sizeof name, "f%d.ps1", i);
            return fail(name, a.fpr[i].ps1, b.fpr[i].ps1);
        }
    }
    for (int i = 0; i < 8; ++i) {
        if (a.cr[i] != b.cr[i]) {
            std::snprintf(name, sizeof name, "cr%d", i);
            return fail(name, static_cast<uint64_t>(a.cr[i]), static_cast<uint64_t>(b.cr[i]));
        }
        if (a.gqr[i] != b.gqr[i]) {
            std::snprintf(name, sizeof name, "gqr%d", i);
            return fail(name, a.gqr[i], b.gqr[i]);
        }
    }
    if (a.lr != b.lr) return fail("lr", a.lr, b.lr);
    if (a.ctr != b.ctr) return fail("ctr", a.ctr, b.ctr);
    if (comparePc && a.pc != b.pc) return fail("pc", a.pc, b.pc);
    if (a.xerCa != b.xerCa) return fail("xer.ca", a.xerCa, b.xerCa);
    if (a.xerSoOv != b.xerSoOv) return fail("xer.soov", a.xerSoOv, b.xerSoOv);
    if (a.xerByteCount != b.xerByteCount) return fail("xer.bc", a.xerByteCount, b.xerByteCount);
    if (a.xerCmpByte != b.xerCmpByte) return fail("xer.cmp", a.xerCmpByte, b.xerCmpByte);
    if (a.fpscr != b.fpscr) return fail("fpscr", a.fpscr, b.fpscr);
    if (a.msr != b.msr) return fail("msr", a.msr, b.msr);
    if (a.reserve != b.reserve) return fail("reserve", a.reserve, b.reserve);
    if (a.reserveAddress != b.reserveAddress) return fail("reserveAddress", a.reserveAddress, b.reserveAddress);
    if (a.srr0 != b.srr0) return fail("srr0", a.srr0, b.srr0);
    if (a.srr1 != b.srr1) return fail("srr1", a.srr1, b.srr1);
    for (int i = 0; i < 1024; ++i) {
        if (a.spr[i] != b.spr[i]) {
            std::snprintf(name, sizeof name, "spr%d", i);
            return fail(name, a.spr[i], b.spr[i]);
        }
    }
    for (int i = 0; i < 16; ++i) {
        if (a.sr[i] != b.sr[i]) {
            std::snprintf(name, sizeof name, "sr%d", i);
            return fail(name, a.sr[i], b.sr[i]);
        }
    }
    return true;
}

inline void FillRandomState(poyo::State& s, Rng& rng, bool rawFpr = false) {
    static const uint32_t kVals[] = {0, 1, 2, 3, 31, 32, 33, 63, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu,
                                     0xFFFFFFFEu, 0x8000u, 0xFFFF8000u, 0x80u, 0xFFu, 0xFFFFu};
    auto val = [&]() -> uint32_t {
        switch (rng.Below(4)) {
            case 0: return kVals[rng.Below(sizeof kVals / sizeof kVals[0])];
            case 1: return rng.Below(64);
            default: return rng.U32();
        }
    };
    std::memset(&s, 0, sizeof s);
    for (uint32_t& g : s.gpr) g = val();
    for (int64_t& c : s.cr) c = poyo::isa::CrvFromNibble(rng.Below(16));
    s.xerCa = static_cast<uint8_t>(rng.Below(2));
    s.xerSoOv = static_cast<uint8_t>(rng.Below(4));
    s.xerByteCount = static_cast<uint8_t>(rng.Below(128));
    s.msr = 0x00002032u;
    for (uint32_t& g : s.gqr) g = rng.U32() & 0x3F073F07u;
    for (poyo::Fpr& f : s.fpr) {
        const auto d = [&]() -> uint64_t {
            if (rawFpr || rng.Chance(20)) return rng.Next();
            return (rng.Next() & 0x800FFFFFFFFFFFFFull) | (uint64_t{1023 - 8 + rng.Below(16)} << 52);
        };
        f.ps0 = d();
        f.ps1 = d();
    }
}

}  // namespace poyo_test
