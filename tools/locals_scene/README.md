# Locals Mode's room

The still behind Locals Mode (Options > Graphics > CRT filter > LOCALS MODE; `runtime/include/locals_mode.h`): a
silver CRT on a table under a window, rendered offline in Blender 4.5 (Cycles), and the three pictures the recomp
reads from `Sys/Resources`:

| File | What |
|---|---|
| `locals_room.png` | the room (AgX, Medium High Contrast), alpha = the TV glass's coverage |
| `locals_light.png` | the light a white screen throws on the room (Standard view, linear enough to scale by the picture's mean) |
| `locals_glass.png` | the glass's own UVs per pixel, 16 bits each packed in RGBA8 (u = R*256+G, v = B*256+A, v up), half size |

- `scene.py`: the scene. Run it as `blender -b -P scene.py -- <base|screenlight|uv|preview> <out.png> <w> <h> <samples>`.
- `gen_textures.py`: its procedural textures (the can's label, the bracket sheet).
- `make_outside.py`: the window view from the HDRI.
- `make_assets.py`: packs the passes.
- `render_all.sh`: renders all three passes and packs them.
- `joint.npy`: the camera and the TV, solved jointly against a reference shot.

The scripts were written for a scratch folder (`E:/brawl-online-testing/locals`): adjust the paths at the top.

**Inputs, all CC0** (none are shipped; only the render is):
- Poly Haven: `beige_wall_001` (wall) and the `gray_pier` HDRI (the view out of the window, cropped to `tex/outside_hdri.png`).
- ambientCG: `Plastic018A` (the TV's casing), `Plastic011` (table), `Metal028` (window frame) and `Plaster002` (sill).

The geometry is modelled in the script. There's no brand on the TV, and the can has no label text.
