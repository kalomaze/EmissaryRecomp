#include "game_folder.h"

#include "dvd_root.h"
#include "runtime_config.h"
#include "runtime_log.h"

#include <fstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shobjidl.h>
#endif

namespace GameFolder {
namespace {

namespace fs = std::filesystem;

bool IsExtractedDisc(const fs::path& path) {
    std::error_code ec;
    return fs::is_directory(path / "files", ec) && fs::is_regular_file(path / "sys" / "fst.bin", ec);
}

#if defined(_WIN32)
#if MKW_BRAWL_ONLINE_CORE
constexpr const wchar_t* kTitle = L"Emissary";
#else
constexpr const wchar_t* kTitle = L"Super Smash Bros. Brawl";
#endif

constexpr const wchar_t* kSteps =
    L"This port runs your own copy of Super Smash Bros. Brawl (USA, RSBE01, revision 1 or 2): its disc image "
    L"(.iso, .ciso, .wbfs, .gcz, .wia or .rvz), or a folder Dolphin extracted it to (right-click the game, "
    L"Properties, Filesystem tab, right-click the disc, Extract Entire Disc).\n\n"
    L"Click Yes to choose the disc image, or No to choose an extracted folder. Keep it where it is: the game "
    L"reads it every time.\n\n"
    L"(Dolphin shows the revision under Properties > Info. Or put the extracted folder next to this "
    L"program and name it \"game\".)";

fs::path ProgramDirectory() {
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    return fs::path(exe).parent_path();
}

// The Windows file picker, for a disc image or (image false) an extracted folder; empty when cancelled.
fs::path PickGame(bool image) {
    fs::path result;
    const HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) {
        DWORD options = 0;
        dialog->GetOptions(&options);
        options |= FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST;
        if (image) {
            const COMDLG_FILTERSPEC types[] = {
                {L"Disc images", L"*.iso;*.ciso;*.wbfs;*.gcz;*.wia;*.rvz"},
                {L"All files", L"*.*"},
            };
            dialog->SetFileTypes(2, types);
            dialog->SetOptions(options | FOS_FILEMUSTEXIST);
            dialog->SetTitle(L"Choose your Super Smash Bros. Brawl disc image");
        } else {
            dialog->SetOptions(options | FOS_PICKFOLDERS);
            dialog->SetTitle(L"Choose the folder Dolphin extracted Super Smash Bros. Brawl to");
        }
        if (SUCCEEDED(dialog->Show(nullptr))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dialog->GetResult(&item))) {
                PWSTR path = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path != nullptr) {
                    result = fs::path(path);
                    CoTaskMemFree(path);
                }
                item->Release();
            }
        }
        dialog->Release();
    }
    if (SUCCEEDED(init)) {
        CoUninitialize();
    }
    return result;
}

std::wstring Widen(const std::string& utf8) {
    const int length = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), nullptr, 0);
    std::wstring wide(static_cast<size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), wide.data(), length);
    return wide;
}
#endif

} // namespace

fs::path Find(const fs::path& path) {
    if (path.empty()) {
        return {};
    }
    if (DvdRoot::IsImage(path)) {
        return path;
    }
    if (IsExtractedDisc(path)) {
        return path;
    }
    if (IsExtractedDisc(path / "DATA")) {
        return path / "DATA";
    }
    return {};
}

std::string Problem(const fs::path& root) {
    char header[8] = {};
    if (DvdRoot::IsImage(root)) {
        std::string message;
        const auto disc = DvdRoot::OpenImage(root, &message);
        if (!disc) {
            return "That file isn't a disc image the game can read (" + message + ").";
        }
        const DiscImage::DiscFile* boot = disc->Find("sys/boot.bin");
        if (!boot || !disc->Read(*boot, 0, sizeof(header), reinterpret_cast<uint8_t*>(header))) {
            return "That disc image's boot.bin can't be read, so the game can't be identified.";
        }
    } else {
        if (!IsExtractedDisc(root)) {
            return "That folder isn't an extracted game: it needs the files and sys folders Dolphin's Extract "
                   "Entire Disc makes.";
        }
        std::ifstream boot(root / "sys" / "boot.bin", std::ios::binary);
        if (!boot.read(header, sizeof(header))) {
            return "That folder has no sys/boot.bin, so the game can't be identified.";
        }
    }
    const std::string id(header, 6);
    const int revision = static_cast<unsigned char>(header[7]);
    constexpr const char* kGameId = "RSBE01";
    if (id != kGameId) {
        return "That is " + id + ", not Super Smash Bros. Brawl " + kGameId + ". This engine runs only that disc.";
    }
    // Revision 2 is revision 1 with the revision number changed (one byte of boot.bin, one of main.dol);
    // the port runs either.
    if (revision != 1 && revision != 2) {
        return "That is Super Smash Bros. Brawl revision " + std::to_string(revision) +
               ". This port runs revision 1 or 2 (Dolphin shows it under Properties > Info).";
    }
    return {};
}

bool EnsureConfigured() {
#if defined(_WIN32)
    // A "game" folder next to the program needs no questions, and wins over the saved folder: every
    // install shares Documents\MarioWiiSaveData, so this is how two installs play two games (say the
    // original and a mod), each with its own saves (nand_path.h keeps saves per game).
    if (const fs::path beside = Find(ProgramDirectory() / "game"); !beside.empty() && Problem(beside).empty()) {
        if (RuntimeConfigFile::DvdRoot().empty()) {
            RuntimeConfigFile::SetDvdRoot(beside);
        } else {
            RuntimeConfigFile::UseDvdRootForThisRun(beside);
        }
        RT_LOGF(RT_TAG_RUNTIME, "game folder: %s\n", RuntimeConfigFile::PathToUtf8(beside).c_str());
        return true;
    }
#endif
    const fs::path configured = Find(RuntimeConfigFile::ResolvedDvdRoot());
    if (!configured.empty() && Problem(configured).empty()) {
        return true;
    }
#if defined(_WIN32)
    // A program that runs unseen (AURORA_HIDDEN_WINDOW, Brawl Online's game switch snapshot maker) asks
    // nobody: its question box came up over whatever the player was doing, again each time the launcher
    // ran it (bug report #592). Its runner gave it the game; without one it ends.
    if (const char* hidden = std::getenv("AURORA_HIDDEN_WINDOW"); hidden != nullptr && hidden[0] == '1') {
        RT_LOGF(RT_TAG_RUNTIME, "game folder: none usable (%s) and the window is hidden: not asking\n",
                RuntimeConfigFile::PathToUtf8(RuntimeConfigFile::ResolvedDvdRoot()).c_str());
        return false;
    }
    std::wstring message = kSteps;
    if (!configured.empty()) {
        message = Widen(Problem(configured)) + L"\n\n" + message;
    } else if (const fs::path missing = RuntimeConfigFile::ResolvedDvdRoot(); !missing.empty()) {
        message = L"The game isn't at " + missing.wstring() +
                  L" any more (moved, renamed, or on a drive that isn't connected).\n\n" + message;
    }
    for (;;) {
        const int answer = MessageBoxW(nullptr, message.c_str(), kTitle, MB_YESNOCANCEL | MB_ICONINFORMATION);
        if (answer != IDYES && answer != IDNO) {
            return false;
        }
        const fs::path picked = PickGame(answer == IDYES);
        if (picked.empty()) {
            continue;
        }
        const fs::path root = Find(picked);
        const std::string problem = Problem(root.empty() ? picked : root);
        if (!problem.empty()) {
            message = Widen(problem) + L"\n\n" + kSteps;
            continue;
        }
        RuntimeConfigFile::SetDvdRoot(root);
        RT_LOGF(RT_TAG_RUNTIME, "game folder: %s\n", RuntimeConfigFile::PathToUtf8(root).c_str());
        return true;
    }
#else
    return true;  // the app chose and checked the folder
#endif
}

} // namespace GameFolder
