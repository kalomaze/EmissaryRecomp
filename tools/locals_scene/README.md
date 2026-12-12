# Locals Mode's room

The still behind Locals Mode (Options > Graphics > CRT filter > LOCALS MODE; `runtime/include/locals_mode.h`): a
13" CRT on a table under a window, rendered offline in Blender 4.5 (Cycles), and the four pictures the recomp reads
from `Sys/Resources` (820 KB in all; the game draws them in one full-window pass, no geometry):

| File | What |
|---|---|
| `locals_room.jpg` | the room (AgX, Medium High Contrast), JPEG quality 95, 4:4:4 (the PNG was 3.9 MB, this 0.55 MB) |
| `locals_cover.png` | the TV glass's coverage, grey, the room's size (the recomp makes it the room's alpha) |
| `locals_light.jpg` | the light a white screen throws on the room (Standard view, linear enough to scale by the picture's mean), half size |
| `locals_glass.png` | the glass's own UVs per pixel, 16 bits each packed in RGBA8 (u = R*256+G, v = B*256+A, v up), half size |

- `scene.py`: the scene. Run it as `blender -b -P scene.py -- <base|screenlight|uv|preview> <out.png> <w> <h> <samples>`.
- `debrand.py`: paints the maker's marks out of the TV model's texture maps (below).
- `gen_textures.py`: its procedural textures (the can's label, the bracket sheet).
- `make_outside.py`: the window view from the HDRI.
- `make_assets.py`: packs the passes.
- `render_all.sh`: renders all three passes and packs them.
- `joint.npy`: the camera and the TV, solved jointly against a reference shot.

The scripts were written for a scratch folder (`E:/brawl-online-testing/locals`, the model and its cleaned maps
beside `scene/`): adjust the paths at the top.

**Inputs, all CC0** (none are shipped; only the render is):
- Poly Haven: `beige_wall_001` (wall) and the `gray_pier` HDRI (the view out of the window, cropped to `tex/outside_hdri.png`).
- ambientCG: `Plastic011` (table), `Metal028` (window frame) and `Plaster002` (sill).

**The TV** is a bought, royalty-free model, *Vintage CRT TV 13in* (a Sony Trinitron: one mesh, 4K PBR maps). It is
not in this repo and must not be: only the render ships. `scene.py` imports its glTF (`CRT_MODEL`, default
`../crt/Vintage_CRT_TV_13in/gltf/crt_tv.glb`) with the maps from `CRT_TEX` (default `../crt_clean/`), made by
`python -I debrand.py <model>/textures ../crt_clean`. The model shows SONY and TRINITRON on its face: `debrand.py`
inpaints both out of every map, and `scene.py` presses the raised SONY letters flat into the bezel and maps them
like the bezel round them. The camera sees no other mark (the rear labels face the wall). Its screen faces, found
by their UV island, get the scene's glass; the uv pass maps that island to the tube's raster with 3.5% overscan.
The model is scaled so its screen is the solved screen's width (x1.16), stands on the table with its back 1.5 cm off
the wall (the wall moves to suit, `WALL_GAP`), and keeps its own charcoal finish.

The rest of the geometry is modelled in the script. The can has no label text.
