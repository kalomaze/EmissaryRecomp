// SPDX-License-Identifier: GPL-2.0-or-later
//
// gc_host: boot a GameCube disc on Poyo with the hardware emulated at the register level. See README.md.
#include "machine.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace {

const char kUsage[] =
    "usage: gc_host <disc.iso> [options]\n"
    "  --seconds N              stop after N seconds (default: run until killed)\n"
    "  --pads FILE              controller script: lines 'FRAME PORT BUTTONS FRAMES [X Y]' (BUTTONS: A,B,X,Y,START,\n"
    "                           Z,R,L,DUP,DDOWN,DLEFT,DRIGHT joined by commas, or -; X Y: the main stick, 0..255)\n"
    "  --dff FILE FROM COUNT    record frames FROM..FROM+COUNT-1 as a Dolphin FIFO log (aurora_dff_runner draws it)\n"
    "  --ir                     run Poyo's IR interpreter instead of native code\n"
    "  --dump-threads           print the OS thread list at exit\n"
    "  --verbose                device notes (unhandled registers and commands, apploader reads)\n";

bool LoadPads(const char* path, std::vector<gc::Machine::PadStep>& out) {
    static const std::map<std::string, uint16_t> names = {
        {"A", 0x0100}, {"B", 0x0200}, {"X", 0x0400}, {"Y", 0x0800}, {"START", 0x1000}, {"Z", 0x0010},
        {"R", 0x0020}, {"L", 0x0040}, {"DLEFT", 0x0001}, {"DRIGHT", 0x0002}, {"DDOWN", 0x0004}, {"DUP", 0x0008},
        {"-", 0}};
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long frame;
        int port, x = -1, y = -1;
        char buttons[128];
        unsigned frames;
        if (line[0] == '#' || std::sscanf(line, "%llu %d %127s %u %d %d", &frame, &port, buttons, &frames, &x, &y) < 4)
            continue;
        uint16_t b = 0;
        for (char* t = std::strtok(buttons, ","); t; t = std::strtok(nullptr, ",")) {
            const auto it = names.find(t);
            if (it == names.end()) {
                std::fprintf(stderr, "%s: unknown button %s\n", path, t);
                std::fclose(f);
                return false;
            }
            b |= it->second;
        }
        out.push_back({frame, port & 3, b, frames, x, y});
    }
    std::fclose(f);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fputs(kUsage, stderr);
        return 1;
    }
    gc::Options o;
    const char* pads = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) o.seconds = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--pads") && i + 1 < argc) pads = argv[++i];
        else if (!std::strcmp(argv[i], "--dff") && i + 3 < argc) {
            o.dffPath = argv[++i];
            o.dffFrom = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            o.dffCount = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(argv[i], "--ir")) o.ir = true;
        else if (!std::strcmp(argv[i], "--dump-threads")) o.dumpThreads = true;
        else if (!std::strcmp(argv[i], "--verbose")) gc::g_verbose = true;
        else {
            std::fprintf(stderr, "unknown option %s\n%s", argv[i], kUsage);
            return 1;
        }
    }
    auto m = std::make_unique<gc::Machine>();
    if (pads && !LoadPads(pads, m->padScript)) {
        std::fprintf(stderr, "cannot read %s\n", pads);
        return 1;
    }
    if (!m->Init(argv[1], o) || !m->Boot()) return 2;
    return m->Run();
}
