// Poyo loader: the formats game code arrives in, and finding the function entries to compile ahead of time.
//   - DOL (main.dol): 7 text + 11 data sections, bss, entry point.
//   - REL (Wii / GameCube relocatable modules, OSModuleHeader versions 1-3): sections, imports and relocation lists in
//     a file image; and a module as OSLink leaves it in guest memory (header and section table with absolute
//     addresses; the relocation data may already be freed, OSLinkFixed).
//   - symbol maps (CodeWarrior linker maps, Dolphin .map files, plain "address [size] name" lines), optional.
// Nothing is embedded: the embedder reads files from the disc at run time and hands their bytes here.
// Typical use: ParseDol + LoadDol, then engine.Precompile(DolFunctionEntries(...)); after the game links a module,
// ReadLinkedRel(memory, moduleAddress) + engine.Precompile(RelFunctionEntries(...)).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace poyo {
class Engine;
class GuestMemory;
}  // namespace poyo

namespace poyo::loader {

struct CodeSpan {
    uint32_t start = 0;
    uint32_t end = 0;  // exclusive
};

// ---- DOL
struct DolSection {
    uint32_t fileOffset = 0;
    uint32_t address = 0;
    uint32_t size = 0;
    bool text = false;
    uint8_t index = 0;  // header slot: 0-6 text, 7-17 data
};
struct DolImage {
    std::vector<DolSection> sections;  // non-empty sections in header order
    uint32_t bssAddress = 0;
    uint32_t bssSize = 0;
    uint32_t entry = 0;
};
// Validates every section against the file (offsets past the header, inside the file, no address wrap).
bool ParseDol(const uint8_t* data, size_t size, DolImage& out, std::string* error = nullptr) noexcept;
// Zeroes bss, then copies the sections into guest memory (as the apploader does) through Engine::Write (so it may run
// while Precompile works on other code).
void LoadDol(Engine& engine, const uint8_t* data, const DolImage& image) noexcept;
std::vector<CodeSpan> DolTextSpans(const DolImage& image);
std::vector<CodeSpan> DolDataSpans(const DolImage& image);

// ---- REL
enum RelType : uint8_t {
    kRelNone = 0,
    kRelAddr32 = 1,
    kRelAddr24 = 2,
    kRelAddr16 = 3,
    kRelAddr16Lo = 4,
    kRelAddr16Hi = 5,
    kRelAddr16Ha = 6,
    kRelAddr14 = 7,
    kRelAddr14BrTaken = 8,
    kRelAddr14BrNotTaken = 9,
    kRelRel24 = 10,
    kRelRel14 = 11,
    kRelRel14BrTaken = 12,
    kRelRel14BrNotTaken = 13,
    kRelDolphinNop = 201,
    kRelDolphinSection = 202,
    kRelDolphinEnd = 203,
};
struct RelSection {
    uint32_t offset = 0;  // file image: offset in the file (0: bss or empty); linked: absolute address
    uint32_t size = 0;
    bool exec = false;
    bool bss = false;  // size without data (offset 0 in the file)
};
struct RelRelocation {
    uint8_t type = 0;
    uint8_t section = 0;        // the section being patched (this module)
    uint32_t offset = 0;        // byte offset of the patched field in `section`
    uint8_t targetSection = 0;  // section of the target in the imported module (0 for main.dol: absolute addend)
    uint32_t addend = 0;
};
struct RelImport {
    uint32_t module = 0;  // 0 = main.dol
    uint32_t offset = 0;  // of its relocation list
    std::vector<RelRelocation> relocations;
};
struct RelModule {
    uint32_t id = 0;
    uint32_t version = 0;
    uint32_t nameOffset = 0, nameSize = 0;
    uint32_t bssSize = 0;
    uint32_t relOffset = 0, impOffset = 0, impSize = 0;
    uint8_t prologSection = 0, epilogSection = 0, unresolvedSection = 0, bssSection = 0;
    uint32_t prolog = 0, epilog = 0, unresolved = 0;  // section-relative in a file image, absolute once linked
    uint32_t align = 0, bssAlign = 0, fixSize = 0;
    std::vector<RelSection> sections;
    std::vector<RelImport> imports;  // file images only
};
bool ParseRel(const uint8_t* data, size_t size, RelModule& out, std::string* error = nullptr) noexcept;
// The module header OSLink linked at `moduleAddress` in guest memory: sections, prolog / epilog / unresolved as
// absolute addresses (fields still relative are rebased onto the module). No imports.
bool ReadLinkedRel(const GuestMemory& memory, uint32_t moduleAddress, RelModule& out,
                   std::string* error = nullptr) noexcept;
std::vector<CodeSpan> RelTextSpans(const RelModule& linked);
std::vector<CodeSpan> RelDataSpans(const RelModule& linked);

// ---- symbol maps
struct MapSymbol {
    uint32_t address = 0;
    uint32_t size = 0;
    std::string name;
};
// Lines of `.text` / `.init` section layouts (or every line when the text has no section headers) whose leading hex
// columns give an address: "offset size vaddr [align] name" (CodeWarrior, Dolphin) or "address [size] [name]".
void ParseSymbolMap(const char* text, size_t size, std::vector<MapSymbol>& out);

// ---- function entries (sorted, unique, word aligned, inside `text`)
// Targets of every `bl` (relative, linking) inside `scanText` whose target lies inside `targetText`, read from guest memory.
void FindCallTargets(const GuestMemory& memory, const std::vector<CodeSpan>& scanText,
                     const std::vector<CodeSpan>& targetText, std::vector<uint32_t>& out);
void FindCallTargets(const GuestMemory& memory, const std::vector<CodeSpan>& text, std::vector<uint32_t>& out);
// Aligned 32-bit pointers in `data` sections pointing to valid instructions inside `text` (vtables, function tables).
void FindDataCodePointers(const GuestMemory& memory, const std::vector<CodeSpan>& data,
                          const std::vector<CodeSpan>& text, std::vector<uint32_t>& out);
// The DOL's entry point, its call targets, and the map's symbols inside its text (map optional).
std::vector<uint32_t> DolFunctionEntries(const GuestMemory& memory, const DolImage& image,
                                         const std::vector<MapSymbol>* map = nullptr);
// A linked module's prolog / epilog / unresolved, executable section starts and call targets; with the module's file
// image also the targets of its relocations against its own executable sections (function pointers, vtables).
std::vector<uint32_t> RelFunctionEntries(const GuestMemory& memory, const RelModule& linked,
                                         const RelModule* file = nullptr, const std::vector<MapSymbol>* map = nullptr);

}  // namespace poyo::loader
