#!/usr/bin/env python3
"""Build driver for Linux, Windows and macOS. All mutable state belongs to the build directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SDK = '8.0.425'
# Keyed by .NET runtime identifier; Windows ships the SDK as a .zip, Linux and macOS as a .tar.gz.
SDK_HASHES = {
    'linux-x64': '934b8060a7190e5909ad1fd0785db542f487b3bbf6cdd14826b02095fdd0d0394298b1634085eff302928fccc33f7c1a7253e9b87df555fc36fce819bcd2e798',
    'linux-arm64': '84a4d017d74d7aa842e981679d1b044e6be1f35b9b2b214021e30bc40871d016d29611cca373d8502ad5c890e3ad360ee698f9cf2d7a4d5a9fba102d88ba310f',
    'win-x64': 'f0b6f15bf6f1a0507205c0cb102ab99e1dee875c4682c8ed94665be1d580186a06b21455e83b3a01a0ff7f4cd887b67420f2e2fe09ed985534a4cea488ae1af9',
    'win-arm64': '2a75864daac54fe8360498d0a7260e3f8d851c3d811d864d7229f00ae51eac9e534998b7c3d221fc423319b9c8147dd43fa80690c969e43b2045cc2f1f93e537',
    'osx-arm64': 'd42156be70b489236479a415536013a89a9fd6eaca57d5716a7017612fcc65bdb459068973d7cffd6fe710f2799af8bee95b2046ba032762d47df176f5c4a7d6',
    'osx-x64': '3b27552358905f1bde600dd0315a23051ef1cbd055a50eb64c675ee25a04e658c2ed735177125436c5bec38dfcd958fee338299611348299cd34a9bea8b8011f',
}
DECOMP = '70744045f8ceba62d5a77c052c8f7bcb76fc21d1'


def run(*args, cwd=None):
    print('+', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def download(url, path, digest=None, algorithm='sha256'):
    if not path.exists():
        print(f'Downloading {url}', flush=True)
        temporary = path.with_suffix('.partial')
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(path)
    if digest:
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
        if actual != digest:
            path.unlink()
            raise RuntimeError(f'Checksum mismatch: {path}; retry to download again')


def unpack(archive, destination):
    if archive.suffix == '.zip':
        shutil.unpack_archive(archive, destination)  # zipfile drops absolute and .. members itself
    else:
        shutil.unpack_archive(archive, destination, filter='data')


def translation_fingerprint(sources):
    # The translator reads native registrations/effects from runtime/src, not the
    # renderer or runtime headers. Native CMake/Ninja tracks those separately.
    inputs = {name: digest for name, digest in sources.items()
              if name.startswith(('wiicompiled/translator/src/',
                                  'wiicompiled/projects/brawl/',
                                  'wiicompiled/runtime/src/')) or
              name == 'tools/build.py'}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, default=ROOT / 'Disc/DATA',  # where the launchers extract too
                        help='extracted disc: built from, and played')
    parser.add_argument('--extract', type=Path, help='disc image to extract to --game, instead of building')
    parser.add_argument('--disc', type=Path,
                        help='disc image (.iso, .ciso, .wbfs, .rvz, .wia) to build from and play instead of --game: '
                             'only the code the build translates is extracted (into the build directory); the game '
                             'reads the rest from the image, which has to stay where it is')
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build')
    parser.add_argument('--cmake', required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--native-arg', action='append', default=[],
                        help='extra argument for the native CMake configure; repeatable')
    parser.add_argument('--brawl-online', default='off', metavar='off|lock|PATH',
                        help="Brawl Online's online core, linked in-process: off (the standalone game), lock (fetched at "
                             'brawl_online.lock, Brawl Online releases) or a brawlonline.net checkout')
    parser.add_argument('--brawl-online-dir', type=Path, default=ROOT / 'build/brawl-online',
                        help='where --brawl-online=lock fetches the core (shared by build directories)')
    parser.add_argument('--release-version', default='',
                        help='the release this build is (v0.7.0), built in and logged; default: none (a dev build)')
    parser.add_argument('--code-variants', type=Path,
                        help="a mod's code-variant spec (projects/brawl/tools/gen_variant_spec.py): its patched "
                             'functions are translated as it patches them, beside the unmodified translation')
    pgo = parser.add_mutually_exclusive_group()
    pgo.add_argument('--pgo-generate', action='store_true', help='build with frontend PGO instrumentation')
    pgo.add_argument('--pgo-profile', type=Path, help='build using a merged llvm-profdata training profile')
    args = parser.parse_args()
    # EMISSARY_CODE_VARIANTS=<spec.txt>: the same as --code-variants, for builds made by scripts that don't pass it
    # (release CI sets it to Project+'s spec when the game-data repository has one; docs/performance.md). Empty: none.
    if args.code_variants is None and os.environ.get('EMISSARY_CODE_VARIANTS'):
        args.code_variants = Path(os.environ['EMISSARY_CODE_VARIANTS'])
    if args.code_variants:
        print(f'build.py: code variants from {args.code_variants}', flush=True)
    if args.pgo_generate:
        args.native_arg += ['-DMKW_PGO_GENERATE=ON', '-DMKW_PGO_PROFILE=']
    elif args.pgo_profile:
        args.native_arg += ['-DMKW_PGO_GENERATE=OFF', f'-DMKW_PGO_PROFILE={args.pgo_profile.resolve(strict=True)}']
    # The memory model: lean unless a native argument picks one. Passed every time, because CMake keeps a build
    # folder's cached options: a folder first configured with the old flat default (an earlier checkout's build/, the
    # release workflow's restored cache) switches too. Picking one side alone turns the other off.
    picked = {m.group(1): m.group(2).upper() in ('ON', '1', 'TRUE', 'YES')
              for a in args.native_arg if (m := re.fullmatch(r'-DMKW_(FLAT|LEAN)_MEMORY(?::BOOL)?=(\w+)', a))}
    if not picked:
        args.native_arg += ['-DMKW_FLAT_MEMORY=OFF', '-DMKW_LEAN_MEMORY=ON']
    elif picked.get('FLAT') and 'LEAN' not in picked:
        args.native_arg.append('-DMKW_LEAN_MEMORY=OFF')
    elif picked.get('LEAN') and 'FLAT' not in picked:
        args.native_arg.append('-DMKW_FLAT_MEMORY=OFF')
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.release_version and not re.fullmatch(r'v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?', args.release_version):
        parser.error('--release-version must look like v1.2.3 or v1.2.3-rc.1')
    game, build = args.game.resolve(), args.build_dir.resolve()
    if args.disc and not args.extract:
        args.disc = args.disc.resolve(strict=True)
    if build == ROOT or ROOT.is_relative_to(build):
        parser.error('build directory must not contain the source checkout')
    build.mkdir(parents=True, exist_ok=True)
    # A second build must not overwrite extracted inputs while the first uses them.
    with (build / 'build.lock').open('w') as lock:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build_game(args, game, build)


def brawl_online_args(args):
    """The native configure's Brawl Online options (runtime/cmake/PublicProducts.cmake). Always all of them: the CMake
    cache keeps a value from the last configure, so `off` has to clear BRAWL_ONLINE_ROOT."""
    choice = args.brawl_online
    if choice == 'off':
        return ['-DBRAWL_ONLINE_ROOT=', '-DBRAWL_ONLINE_APP_VERSION=']
    app_version = ''
    if choice == 'lock':
        sys.path.insert(0, str(ROOT / 'tools'))
        import fetch_brawl_online
        lock = fetch_brawl_online.read_lock()
        app_version = lock.get('appVersion', '')
        print(f"Brawl Online core: {lock['repo']} {lock['commit']} (appVersion {app_version or 'not stamped'})",
              flush=True)
        core = fetch_brawl_online.fetch(args.brawl_online_dir.resolve(), lock['repo'], lock['commit'], app_version)
    else:
        core = Path(choice).resolve()
        if not (core / 'core/standalone/CMakeLists.txt').is_file():
            raise RuntimeError(f'--brawl-online={choice}: not a brawlonline.net checkout (no core/standalone)')
    return [f'-DBRAWL_ONLINE_ROOT={core.as_posix()}', f'-DBRAWL_ONLINE_APP_VERSION={app_version}']


def damaged_code(game, decomp):
    """The code modules (files/module/*.rel) in `game` that are missing or aren't the retail ones, by the SHA-1s in the
    decompilation's config. An image with blocks left out reads as zeros there, so extracting it succeeds; nothing
    later would notice in most modules (recomp.yml pins only the DOL and the modules linked into it)."""
    config = (decomp / 'config/RSBE01_02/config.yml').read_text()
    known = re.findall(r'object: files/module/(\S+)\s+hash: ([0-9a-f]{40})', config)
    if not known:
        raise RuntimeError(f'{decomp}: no module hashes in config/RSBE01_02/config.yml')
    paths = [(game / 'files/module' / name, digest) for name, digest in known]
    return [path.name for path, digest in paths
            if not path.is_file() or hashlib.sha1(path.read_bytes()).hexdigest() != digest]


def extract_code_tool(cmake, work, build, jobs):
    """Build the small image-code extractor linked against the runtime's DiscImage reader."""
    tool_build = build / 'disc-tool'
    tool_build.mkdir(parents=True, exist_ok=True)
    compilers = f'{shutil.which("clang")}\n{shutil.which("clang++")}'
    stamp = tool_build / 'compilers.txt'
    if stamp.exists() and stamp.read_text() != compilers:
        (tool_build / 'CMakeCache.txt').unlink(missing_ok=True)
        (tool_build / 'build.ninja').unlink(missing_ok=True)
    stamp.write_text(compilers)
    if not (tool_build / 'build.ninja').exists():
        run(cmake, '-S', work / 'wiicompiled/runtime/tools/disc_extract_code', '-B', tool_build, '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_C_COMPILER={shutil.which("clang")}',
            f'-DCMAKE_CXX_COMPILER={shutil.which("clang++")}')
    run(cmake, '--build', tool_build, '--target', 'disc-extract-code', '--parallel', jobs)
    return tool_build / ('disc-extract-code.exe' if os.name == 'nt' else 'disc-extract-code')


def extract_code(image, cmake, work, build, jobs):
    """The disc's code from an image, into <build>/disc; extracted again when the image changes."""
    if not image.is_file():
        raise RuntimeError(f'{image}: not a disc image file')
    inputs, stamp = build / 'disc', build / 'disc.json'
    status = image.stat()
    with image.open('rb') as stream:
        sample = stream.read(1 << 20)
        if sample[:4] == b'\x01\xc0\x0b\xb1':  # the extractor has no zlib (the game does, from aurora)
            raise RuntimeError(f"{image} is a GCZ image. The built game plays those, but the build can't take the "
                               f'code out of one: convert it to RVZ or ISO in Dolphin (right-click the game, Convert '
                               f'File).')
        stream.seek(max(0, status.st_size - (1 << 20)))
        sample += stream.read(1 << 20)
    siblings = []
    if image.suffix.lower() == '.wbfs':
        for index in range(1, 100):
            part = image.with_suffix(f'.wbf{index}')
            if not part.exists():
                break
            siblings.append([part.stat().st_size, part.stat().st_mtime_ns])
    identity = json.dumps([str(image), status.st_size, status.st_mtime_ns, siblings,
                           hashlib.sha256(sample).hexdigest()])
    if stamp.exists() and stamp.read_text() == identity and (inputs / 'sys/main.dol').is_file():
        return inputs
    stamp.unlink(missing_ok=True)
    partial = build / 'disc.partial'
    for folder in (inputs, partial):
        if folder.exists():
            shutil.rmtree(folder)
    tool = extract_code_tool(cmake, work, build, jobs)
    try:
        run(tool, image, partial)
        partial.rename(inputs)
        stamp.write_text(identity)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return inputs


def build_game(args, game, build):
    for tool in ('git', 'clang', 'clang++', 'ninja'):
        if not shutil.which(tool):
            raise RuntimeError(f'Missing {tool} on PATH. See "Building from source" in README.md for the prerequisites.')
    downloads = build / 'downloads'
    downloads.mkdir(exist_ok=True)
    arch = {'x86_64': 'x64', 'amd64': 'x64', 'aarch64': 'arm64', 'arm64': 'arm64'}[platform.machine().lower()]
    rid = f'{"win" if os.name == "nt" else "osx" if sys.platform == "darwin" else "linux"}-{arch}'
    dotnet_dir = build / 'dotnet'
    sdk_stamp = dotnet_dir / '.sdk-ready'
    if not sdk_stamp.exists():
        name = f'dotnet-sdk-{SDK}-{rid}.{"zip" if os.name == "nt" else "tar.gz"}'
        archive = downloads / name
        download(f'https://builds.dotnet.microsoft.com/dotnet/Sdk/{SDK}/{name}', archive, SDK_HASHES[rid], 'sha512')
        staging = build / 'dotnet.partial'
        if staging.exists():
            shutil.rmtree(staging)
        unpack(archive, staging)
        (staging / '.sdk-ready').write_text(SDK)
        if dotnet_dir.exists():
            shutil.rmtree(dotnet_dir)
        staging.rename(dotnet_dir)
    dotnet = shutil.which('dotnet', path=dotnet_dir)  # dotnet.exe on Windows
    os.environ.update(DOTNET_ROOT=str(dotnet_dir), DOTNET_CLI_HOME=str(build / 'dotnet-home'),
                      NUGET_PACKAGES=str(build / 'nuget'), DOTNET_CLI_TELEMETRY_OPTOUT='1',
                      DOTNET_SKIP_FIRST_TIME_EXPERIENCE='1', DOTNET_NOLOGO='1')
    # Track source hashes separately from staged files, which upstream generators modify.
    # Preserve generated code and timestamps so Ninja can reuse unchanged objects.
    source_files = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-co', '--exclude-standard', '-z']).split(b'\0')
    source_files = [os.fsdecode(raw) for raw in source_files if raw and
                    not (ROOT / os.fsdecode(raw)).is_relative_to(build) and
                    (raw.startswith((b'wiicompiled/', b'tools/disc-extract/')) or
                     raw in (b'launcher/WiiDisc.cs', b'tools/build.py'))]
    work = build / 'source'
    source_stamp = build / 'sources.json'
    previous = json.loads(source_stamp.read_text()) if source_stamp.exists() else {}
    current = {}
    for name in sorted(source_files):
        source, target = ROOT / name, work / name
        if not source.is_file():
            continue
        current[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        if current[name] != previous.get(name) or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != current[name]:
                # New content needs a new mtime: copying an older checkout timestamp
                # can leave Ninja using a Clang precompiled header for stale contents.
                shutil.copyfile(source, target)
    for name in previous.keys() - current.keys():
        (work / name).unlink(missing_ok=True)
    source_stamp.write_text(json.dumps(current, sort_keys=True))
    fingerprint = translation_fingerprint(current)
    wc = work / 'wiicompiled'
    tools = (['tools/disc-extract/DiscExtract'] if args.extract else []) + \
        ([] if args.extract else ['wiicompiled/translator/src/Translator.Cli/Translator.Cli'])
    for tool in tools:
        run(dotnet, 'build', work / f'{tool}.csproj', '-c', 'Release', '--nologo', '--disable-build-servers')
    if args.extract:
        if game.exists():
            raise RuntimeError(f'{game} already exists; delete it to extract again')
        partial = game.with_name(game.name + '.partial')  # rerun to resume: the extractor overwrites
        run(dotnet, work / 'tools/disc-extract/bin/Release/net8.0/DiscExtract.dll', args.extract.resolve(strict=True), partial)
        partial.rename(game)
        print(f'Extracted: {game}', flush=True)
        return
    play = game  # what the built game reads: the extracted disc, or the image the code came from
    if args.disc:
        play, game = args.disc, extract_code(args.disc, args.cmake, work, build, args.jobs)
    translator = wc / 'translator/src/Translator.Cli/bin/Release/net8.0/Translator.Cli.dll'
    dol = game / 'sys/main.dol'
    if not dol.is_file():
        raise RuntimeError(f'No extracted disc in {game}: run extract.cmake first, or pass -DGAME=<folder>')
    modules = sorted((game / 'files/module').glob('*.rel'))
    if not modules:
        raise RuntimeError(f'No extracted modules in {game}: run extract.cmake first, or pass -DGAME=<folder>')
    game_inputs = hashlib.sha256()
    for path in (dol, *modules):
        game_inputs.update(path.name.encode() + path.read_bytes())
    decomp = build / f'brawl-{DECOMP}'
    if not (decomp / '.ready').exists():
        archive = downloads / f'brawl-{DECOMP}.tar.gz'
        download(f'https://codeload.github.com/doldecomp/brawl/tar.gz/{DECOMP}', archive,
                 '1ae548ca5d22859e9475d3af47bc2b63a33a63c16d9e0ad61d2579b70b9806b8')
        unpack(archive, build)
        (decomp / '.ready').touch()
    if damaged := damaged_code(game, decomp):
        names = ', '.join(damaged[:5]) + (f' and {len(damaged) - 5} more' if len(damaged) > 5 else '')
        problem = f"{play}: {len(damaged)} of the game's code modules are missing or damaged ({names})"
        if args.disc:
            (build / 'disc.json').unlink(missing_ok=True)
            raise RuntimeError(f'{problem}. The image is incomplete or modified; dump the disc again.')
        print(f'warning: {problem}', flush=True)
    translated_stamp = build / 'translated.json'
    variants = []
    if args.code_variants:
        spec = args.code_variants.resolve(strict=True)
        for path in sorted(spec.parent.iterdir()):  # the spec and the region dumps beside it
            game_inputs.update(path.name.encode() + path.read_bytes())
        variants = ['--code-variants', spec, '--code-variants-out', 'generated/code_variants']
    translation_key = json.dumps([fingerprint, game_inputs.hexdigest()])
    if not translated_stamp.exists() or translated_stamp.read_text() != translation_key:
        inputs = work / 'game'
        inputs.mkdir(exist_ok=True)
        shutil.copy2(dol, inputs / 'main.dol')
        run(sys.executable, wc / 'projects/brawl/tools/build_modules.py', game / 'files/module',
            decomp / 'config/RSBE01_02', inputs / 'brawl_modules.rel', wc, inputs / 'main.dol')
        project = 'projects/brawl/recomp.yml'
        # Rev 2 matches doldecomp's 127 input hashes and the checked-in runtime module
        # layout. Retain upstream's rev 1 pin; select this additional known executable
        # only in the staged build configuration. Unknown images still fail validation. Starting from the
        # checked-in file each time lets a build directory switch between the two revisions.
        actual = hashlib.sha256((inputs / 'main_translate.dol').read_bytes()).hexdigest()
        config = (ROOT / 'wiicompiled' / project).read_text()
        if actual == '27e3afd3e877e64c84cad2de5f0c0b04fe338813aa7aea5d8b19b509b7ab2ac6':
            config = re.sub(r'(?m)^(    sha256:) [a-f0-9]+$', rf'\1 {actual}', config, count=1)
        (wc / project).write_text(config)
        run(dotnet, translator, 'translate-recursive', '0x8000403C', '--project', project,
            '--outdir', 'generated/functions', '--output-metadata', 'generated/base_translation_output.json',
            '--production-source-bundle', 'generated/base_translation_sources.bin', '--no-function-files',
            '--no-state-free-abi', '--data-in-text', 'projects/brawl/resident_data_ranges.txt',
            '--prune-stale', '--threads', args.jobs, *variants, cwd=wc)
        run(dotnet, translator, 'generate-data-init', '--project', project, cwd=wc)
        run(dotnet, translator, 'emit-build-shards', '--project', project,
            '--base-metadata', 'generated/base_translation_output.json', '--base-functions-dir', 'generated/functions',
            '--native-source-dir', 'runtime/src', '--out', 'generated/build_shards', '--base-shards', '600',
            *(['--code-variants', 'generated/code_variants'] if variants else []), cwd=wc)
        translated_stamp.write_text(translation_key)
    compilers = f'{shutil.which("clang")}\n{shutil.which("clang++")}'
    compilers_stamp = build / 'native-compilers.txt'
    if compilers_stamp.exists() and compilers_stamp.read_text() != compilers:
        # CMake would reset the cache itself on a compiler change and drop the -D options below with it.
        (build / 'native/CMakeCache.txt').unlink(missing_ok=True)
    compilers_stamp.write_text(compilers)
    # Windows: SDL built from source, with libusb inside (aurora's AURORA_SDL3_LIBUSB, and its SDL patches). The
    # prebuilt package aurora picks for MinGW is the official SDL3, which has no libusb: it never sees the official
    # GameCube adapter (WUP-028, a WinUSB device, not HID), so its controllers did nothing in the game.
    sdl = ['-DAURORA_SDL3_PROVIDER=vendor', '-DAURORA_SDL3_LIBUSB=ON'] if os.name == 'nt' else []
    if sys.platform == 'darwin':
        # macOS: a program that runs on other Macs. SDL, abseil, FreeType and libpng are built from source rather
        # than found in Homebrew or XQuartz (/opt/X11, also as /usr/X11R6), whose libraries exist only on the build
        # Mac and target its own macOS version.
        sdl = ['-DAURORA_SDL3_PROVIDER=vendor', '-DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew;/usr/local;/opt/X11;/usr/X11R6']
    run(args.cmake, '-S', wc / 'runtime', '-B', build / 'native', '-G', 'Ninja', *sdl,
        '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_C_COMPILER={Path(shutil.which("clang")).as_posix()}',
        f'-DCMAKE_CXX_COMPILER={Path(shutil.which("clang++")).as_posix()}', f'-DMKW_TRANSLATED_COMPILE_JOBS={args.jobs}',
        *brawl_online_args(args), f'-DMKW_RELEASE_VERSION={args.release_version}', *args.native_arg)
    run(args.cmake, '--build', build / 'native', '--target', 'WiiCompiled', '--parallel', args.jobs)
    # Portable like Play\: settings, saves and logs go to native/UserData, whose config points the game at the disc.
    (build / 'native/portable.txt').write_text('Settings, saves and logs stay in the UserData folder next to this file.\n')
    config = build / 'native/UserData/Config.toml'
    config.parent.mkdir(exist_ok=True)
    text = config.read_text() if config.exists() else ''
    setting = f'dvd_root = {json.dumps(str(play))}'  # the build owns this one setting: -DGAME or -DDISC changes it
    text, found = re.subn(r'(?m)^dvd_root\s*=.*$', lambda _: setting, text)
    if not found:
        text, found = re.subn(r'(?m)^\[paths\]\s*$', lambda _: f'[paths]\n{setting}', text, count=1)
    config.write_text(text if found else f'{text}\n[paths]\n{setting}\n')
    print(f'Built: {build / "native/WiiCompiled"}, playing {play}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError, KeyError) as error:
        raise SystemExit(f'Build failed: {error}')
