"""Locals Mode's room, built in Blender (4.5, Cycles) to match the POV shot of the EPITA Melee tournament video
(2:41-2:59): a 13" CRT (a bought model, see the TV section) on a light grey table under a window, an orange can on
the left, a GameCube and a bag of sweets on the right.

blender -b -P scene.py -- <pass> <out> <width> <height> <samples>
  pass: base         the room as lit, the CRT's glass dark (its reflections only)
        screenlight  only the CRT's face lights the room (a white emitter), everything else dark
        uv           the glass alone, emitting its own (u, v); everything in front of it holds it out
        preview      base at low samples
Coordinates: the TV's front face centre is the origin, metres. TV space (x right, y up, z toward the viewer) is
what the camera solve used; Blender's is (x, -z, y).
"""
import bpy, bmesh, math, sys, os
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
PASS, OUT = argv[0], argv[1]
RW, RH, SAMPLES = int(argv[2]), int(argv[3]), int(argv[4])
HERE = bpy.path.abspath("//") if bpy.data.filepath else __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0] + "/"
TEX = HERE + "tex/"
J = np.load(HERE + "../joint.npy")
CAM, HFOV_HALF, DIMS, WALL_YAW, WALL_DEPTH, HS = J[:6], J[6], J[7:11], J[11], J[12], J[13:16]
# The solve's wall depth is loose (a long lens hardly shows depth); the TV stands against the wall, so the wall comes
# forward and everything on it moves along its camera ray, landing where the shot shows it.
OLD_WALL = float(WALL_DEPTH)
WALL_DEPTH = None  # set below from the TV's depth
_c, _sn = math.cos(WALL_YAW), math.sin(WALL_YAW)


def remap_wall(s, y):
    """(s, y) on the solved wall -> (s, y) on the wall where it now is, the same point in the picture."""
    p = np.array((s * _c, y, -OLD_WALL - s * _sn))
    cpos = np.array(CAM[:3], dtype=float)
    d = p - cpos
    n = np.array((_sn, 0.0, _c))
    t = (-WALL_DEPTH * _c - n.dot(cpos)) / n.dot(d)
    q = cpos + t * d
    return float(q[0] * _c - q[2] * _sn - WALL_DEPTH * _sn * _c), float(q[1])


FW, SW, SY, SX = DIMS
CRT_MODEL = os.environ.get("CRT_MODEL", HERE + "../crt/Vintage_CRT_TV_13in/gltf/crt_tv.glb")
CRT_TEX = os.environ.get("CRT_TEX", HERE + "../crt_clean/")
# the model's own measures (metres): its screen faces' UV island, the screen's width, its front and back
ISL_U0, ISL_U1, ISL_V0, ISL_V1 = 537 / 1024, 705 / 1024, 1 - 655 / 1024, 1 - 430 / 1024
ISL_UV = (0.52128, 0.69315, 0.35876, 0.58029)  # the island's exact UV bounds: u runs down the screen, v across
CRT_SCREEN_W, CRT_FRONT_Y, CRT_BACK_Y = float(os.environ.get("CRT_SCREEN_W", "0.2718")), -0.17394, 0.24585
CRT_S = SW / CRT_SCREEN_W
BODY_BACK = -CRT_S * (CRT_BACK_Y - CRT_FRONT_Y)
TABLE = -0.18  # the table top, TV space y (set from the model below: the TV's feet)
WALL_DEPTH = -BODY_BACK + float(os.environ.get("WALL_GAP", "0.015"))  # the TV's back just off the wall
HS = [remap_wall(0.0, h)[1] for h in HS]


def V(x, y, z):  # TV space -> Blender
    return Vector((x, -z, y))


# ---------------------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for backend in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = backend
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = dev.type != "CPU"
        break
    except Exception:
        continue
scene.cycles.device = "GPU"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = PASS in ("base", "screenlight", "preview")
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 4
scene.cycles.transmission_bounces = 8
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.cycles.sample_clamp_indirect = 60.0
scene.render.resolution_x, scene.render.resolution_y = RW, RH
scene.render.resolution_percentage = 100
scene.render.film_transparent = PASS == "uv"
scene.view_settings.view_transform = "Raw" if PASS == "uv" else os.environ.get("VIEW", "Standard")
if PASS != "uv" and os.environ.get("LOOK"):
    scene.view_settings.look = os.environ["LOOK"]
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0 if PASS == "uv" else -0.5
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA" if PASS == "uv" else "RGB"
scene.render.image_settings.color_depth = "16" if PASS in ("uv",) else "8"
scene.render.filepath = OUT


# ---- materials ----------------------------------------------------------------------------------------------
def principled(name, color, rough=0.5, metal=0.0, spec=0.5, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    return m


def add_noise_bump(m, scale, strength, detail=8.0):
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = 0.0005
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return n


def add_rough_variation(m, scale, lo, hi):
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 6
    r = nt.nodes.new("ShaderNodeMapRange")
    r.inputs["To Min"].default_value = lo
    r.inputs["To Max"].default_value = hi
    nt.links.new(n.outputs["Fac"], r.inputs["Value"])
    nt.links.new(r.outputs["Result"], b.inputs["Roughness"])


def add_color_grime(m, scale, color_a, color_b, amount=1.0):
    """Mixes the base colour between a and b by a noise: a surface that isn't one flat colour."""
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 10
    n.inputs["Roughness"].default_value = 0.65
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = (*color_a, 1)
    mix.inputs[7].default_value = (*color_b, 1)
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = 0.35
    ramp.inputs["From Max"].default_value = 0.75
    ramp.inputs["To Max"].default_value = amount
    nt.links.new(n.outputs["Fac"], ramp.inputs["Value"])
    nt.links.new(ramp.outputs["Result"], mix.inputs[0])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])


def image_material(name, path, rough=0.5, metal=0.0, emission=0.0, non_color=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(path)
    if non_color:
        t.image.colorspace_settings.name = "Non-Color"
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emission > 0:
        nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = emission
    return m, t


def emission_material(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1)
    e.inputs["Strength"].default_value = strength
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
    return m


# The CRT's glass: a grey-green phosphor face under a polished glass skin, a few smudges in its roughness.
glass = principled("crt_glass", (0.018, 0.022, 0.020), rough=0.05, spec=0.6, coat=1.0)
glass.node_tree.nodes["Principled BSDF"].inputs["Coat Roughness"].default_value = 0.02
add_rough_variation(glass, 14, 0.03, 0.16)
# The table: light grey laminate, cool in the daylight, a dark PVC edge band, fine scuffs.
table_m = principled("laminate", (0.05, 0.049, 0.044), rough=0.5, spec=0.4)
add_rough_variation(table_m, 60, 0.38, 0.6)
add_color_grime(table_m, 3, (0.05, 0.049, 0.044), (0.042, 0.041, 0.037), 0.5)
add_noise_bump(table_m, 2500, 0.02)
edge_m = principled("edge", (0.07, 0.07, 0.075), rough=0.4)
steel = principled("steel", (0.04, 0.04, 0.045), rough=0.35, metal=0.9)
# The wall: cream paint, roller texture, a little dirtier low down.
wall_m = principled("paint", (0.36, 0.325, 0.235), rough=0.88, spec=0.3)
add_noise_bump(wall_m, 300, 0.08)
add_color_grime(wall_m, 2, (0.36, 0.325, 0.235), (0.32, 0.29, 0.205), 0.5)
sill_m = principled("sill", (0.36, 0.33, 0.26), rough=0.7)
add_noise_bump(sill_m, 500, 0.05)
frame_m = principled("frame", (0.004, 0.004, 0.0037), rough=0.55, metal=0.2)
add_rough_variation(frame_m, 30, 0.35, 0.55)
window_glass = principled("window_glass", (1, 1, 1), rough=0.0)
wg = window_glass.node_tree.nodes["Principled BSDF"]
wg.inputs["Transmission Weight"].default_value = 1.0
wg.inputs["IOR"].default_value = 1.5
outside_m, outside_tex = image_material("outside", TEX + "outside_hdri.png", emission=float(os.environ.get("OUT_EM","2.4")))
outside_tex.extension = "EXTEND"
outside_m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 0, 0, 1)
can_label, _ = image_material("can_label", TEX + "can_label.png", rough=0.22, metal=0.35)
alu = principled("alu", (0.75, 0.75, 0.76), rough=0.25, metal=1.0)
paper_m, _ = image_material("paper", TEX + "bracket.png", rough=0.85)
gc_black = principled("gc_black", (0.005, 0.005, 0.006), rough=0.45, spec=0.35)
add_noise_bump(gc_black, 1200, 0.03)
gc_grey = principled("gc_grey", (0.2, 0.2, 0.21), rough=0.35, metal=0.4)
card_m = principled("card", (0.8, 0.8, 0.78), rough=0.8)
cable_white = principled("cable_white", (0.75, 0.74, 0.70), rough=0.45)
cable_black = principled("cable_black", (0.015, 0.015, 0.015), rough=0.45)
bag_m = principled("bag", (0.80, 0.74, 0.66), rough=0.3, spec=0.6)
bgm = bag_m.node_tree.nodes["Principled BSDF"]
bgm.inputs["Transmission Weight"].default_value = 0.7
bgm.inputs["Subsurface Weight"].default_value = 0.2
candy_m = principled("candy", (0.75, 0.12, 0.06), rough=0.3, coat=0.6)
candy2_m = principled("candy2", (0.95, 0.55, 0.08), rough=0.3, coat=0.6)
strip_m = principled("strip", (0.85, 0.85, 0.83), rough=0.5)
switch_m = emission_material("switch_glow", (1.0, 0.35, 0.05), 6.0)
pen_m = principled("pen", (0.02, 0.02, 0.05), rough=0.3)
screen_emit = emission_material("screen_emit", (1, 1, 1), 1.0)


MODELS = HERE + "../models/"


def make_pbr(m, color_path, rough_path, normal_path, tile, tint=None, tint_amount=1.0, rough_lo=0.0, rough_hi=1.0,
             metal=0.0, normal_strength=1.0, coat=0.0, spec=0.5):
    """Rebuilds `m` as a Principled BSDF over photo-scanned maps, box-projected in object space (the boxes here have
    no useful UVs), `tile` metres per repeat; the colour map multiplied toward `tint`."""
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / tile, 1 / tile, 1 / tile)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    def tex(path, non_color):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(path, check_existing=True)
        if non_color:
            t.image.colorspace_settings.name = "Non-Color"
        t.projection = "BOX"
        t.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t
    if color_path:
        c = tex(color_path, False)
        if tint is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = tint_amount
            nt.links.new(c.outputs["Color"], mix.inputs[6])
            mix.inputs[7].default_value = (*tint, 1)
            nt.links.new(mix.outputs[2], b.inputs["Base Color"])
        else:
            nt.links.new(c.outputs["Color"], b.inputs["Base Color"])
    elif tint is not None:
        b.inputs["Base Color"].default_value = (*tint, 1)
    if rough_path:
        r = tex(rough_path, True)
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = rough_lo
        mr.inputs["To Max"].default_value = rough_hi
        nt.links.new(r.outputs["Color"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    if normal_path:
        nm = tex(normal_path, True)
        nn = nt.nodes.new("ShaderNodeNormalMap")
        nn.inputs["Strength"].default_value = normal_strength
        nt.links.new(nm.outputs["Color"], nn.inputs["Color"])
        nt.links.new(nn.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Specular IOR Level"].default_value = spec
    return b


def add_dust(m, amount=0.5, scale=40.0):
    """Dust where it settles (on faces turned up) and in a blotchy noise elsewhere: lighter, rougher."""
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], sep.inputs["Vector"])
    up = nt.nodes.new("ShaderNodeMapRange")
    up.inputs["From Min"].default_value = 0.3
    up.inputs["From Max"].default_value = 1.0
    up.inputs["To Min"].default_value = 0.15
    up.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], up.inputs["Value"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 12
    noise.inputs["Roughness"].default_value = 0.7
    blot = nt.nodes.new("ShaderNodeMapRange")
    blot.inputs["From Min"].default_value = 0.42
    blot.inputs["From Max"].default_value = 0.72
    nt.links.new(noise.outputs["Fac"], blot.inputs["Value"])
    mask = nt.nodes.new("ShaderNodeMath")
    mask.operation = "MULTIPLY"
    nt.links.new(up.outputs["Result"], mask.inputs[0])
    nt.links.new(blot.outputs["Result"], mask.inputs[1])
    amt = nt.nodes.new("ShaderNodeMath")
    amt.operation = "MULTIPLY"
    amt.inputs[1].default_value = amount
    nt.links.new(mask.outputs[0], amt.inputs[0])
    # colour: mix whatever feeds Base Color toward a light grey dust
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    src = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].is_linked else None
    if src is not None:
        nt.links.new(src, mix.inputs[6])
    else:
        mix.inputs[6].default_value = b.inputs["Base Color"].default_value
    mix.inputs[7].default_value = (0.42, 0.40, 0.36, 1)
    nt.links.new(amt.outputs[0], mix.inputs[0])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    # roughness up under the dust
    rmix = nt.nodes.new("ShaderNodeMix")
    rmix.data_type = "FLOAT"
    rsrc = b.inputs["Roughness"].links[0].from_socket if b.inputs["Roughness"].is_linked else None
    if rsrc is not None:
        nt.links.new(rsrc, rmix.inputs[2])
    else:
        rmix.inputs[2].default_value = b.inputs["Roughness"].default_value
    rmix.inputs[3].default_value = 0.9
    nt.links.new(amt.outputs[0], rmix.inputs[0])
    nt.links.new(rmix.outputs[0], b.inputs["Roughness"])


def add_smudges(m, lo=0.03, hi=0.32, scale=5.0):
    """Fingerprints and wiped smears on glass: a roughness that is mostly polished, blotchy in places."""
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = scale
    n1.inputs["Detail"].default_value = 3
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = scale * 9
    n2.inputs["Detail"].default_value = 8
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(n1.outputs["Fac"], mul.inputs[0])
    nt.links.new(n2.outputs["Fac"], mul.inputs[1])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.22
    mr.inputs["From Max"].default_value = 0.42
    mr.inputs["To Min"].default_value = lo
    mr.inputs["To Max"].default_value = hi
    nt.links.new(mul.outputs[0], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    if "Coat Roughness" in b.inputs:
        nt.links.new(mr.outputs["Result"], b.inputs["Coat Roughness"])


P011 = MODELS + "acg-plastic011/Plastic011_2K-JPG_"
M028 = MODELS + "acg-metal028/Metal028_2K-JPG_"
PL2 = MODELS + "acg-plaster002/Plaster002_2K-JPG_"
BW = MODELS + "ph-beige-wall-001/beige_wall_001_"
make_pbr(wall_m, BW + "diff_2k.jpg", BW + "rough_2k.jpg", BW + "nor_gl_2k.jpg", 1.2, tint=(1.25, 1.50, 1.45),
         rough_lo=0.75, rough_hi=0.95, normal_strength=0.6, spec=0.3)
add_dust(wall_m, 0.12, 3.0)
make_pbr(table_m, None, P011 + "Roughness.jpg", P011 + "NormalGL.jpg", 0.5, tint=(0.17, 0.17, 0.165),
         rough_lo=0.32, rough_hi=0.55, normal_strength=0.25, spec=0.45)
add_dust(table_m, 0.25, 12.0)
make_pbr(frame_m, M028 + "Color.jpg", M028 + "Roughness.jpg", M028 + "NormalGL.jpg", 0.4, tint=(0.8, 0.8, 0.8),
         rough_lo=0.35, rough_hi=0.6, metal=0.3, normal_strength=0.4)
make_pbr(sill_m, PL2 + "Color.jpg", PL2 + "Roughness.jpg", PL2 + "NormalGL.jpg", 0.6, tint=(0.62, 0.57, 0.45),
         rough_lo=0.6, rough_hi=0.85, normal_strength=0.5)
add_dust(sill_m, 0.3, 8.0)
add_smudges(glass, 0.03, 0.16, 3.0)


def link(obj):
    bpy.context.collection.objects.link(obj)
    return obj


def mesh_obj(name, bm, mat=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = link(bpy.data.objects.new(name, me))
    if mat:
        o.data.materials.append(mat)
    return o


def box(name, cx, cy, cz, sx, sy, sz, mat, bevel=0.0, segs=3):
    """A box in TV space: centre (cx, cy, cz), size (sx, sy, sz) along TV x, y, z."""
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    bmesh.ops.scale(bm, vec=(sx, sz, sy), verts=bm.verts)
    o = mesh_obj(name, bm, mat)
    o.location = V(cx, cy, cz)
    if bevel > 0:
        b = o.modifiers.new("bevel", "BEVEL")
        b.width = bevel
        b.segments = segs
        b.limit_method = "ANGLE"
    for p in o.data.polygons:
        p.use_smooth = True
    return o


def rounded_rect(w, h, r, n=8):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def prism(name, outline, z0, z1, mat=None, scale1=1.0):
    """An extruded outline (TV x, y) from z0 to z1 (TV z), the far end scaled by scale1."""
    bm = bmesh.new()
    a = [bm.verts.new(V(x, y, z0)) for x, y in outline]
    b = [bm.verts.new(V(x * scale1, y * scale1, z1)) for x, y in outline]
    n = len(outline)
    bm.faces.new(a[::-1])
    bm.faces.new(b)
    for i in range(n):
        bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh_obj(name, bm, mat)


def boolean(target, cutter, op="DIFFERENCE"):
    m = target.modifiers.new("bool", "BOOLEAN")
    m.object = cutter
    m.operation = op
    m.solver = "EXACT"
    cutter.hide_render = True
    cutter.hide_viewport = True


def cylinder(name, cx, cy, cz, r, depth, axis, mat, verts=48, bevel=0.0):
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=verts, radius1=r, radius2=r, depth=depth, calc_uvs=True)
    o = mesh_obj(name, bm, mat)
    o.location = V(cx, cy, cz)
    if axis == "z":  # along TV z (toward the viewer) = Blender -y
        o.rotation_euler = (math.radians(90), 0, 0)
    elif axis == "x":
        o.rotation_euler = (0, math.radians(90), 0)
    if bevel:
        b = o.modifiers.new("bevel", "BEVEL")
        b.width = bevel
        b.segments = 2
    for p in o.data.polygons:
        p.use_smooth = True
    return o


def curve(name, points, radius, mat, res=8):
    cd = bpy.data.curves.new(name, "CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = radius
    cd.bevel_resolution = 4
    sp = cd.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points):
        bp.co = V(*p)
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    cd.resolution_u = res
    o = link(bpy.data.objects.new(name, cd))
    o.data.materials.append(mat)
    return o


# ---- the TV --------------------------------------------------------------------------------------------------
# A bought, royalty-free model of a 13" Trinitron (Vintage_CRT_TV_13in; not in this repo: CRT_MODEL points at its
# glTF, CRT_TEX at its texture maps with the maker's marks painted out by debrand.py). Its raised SONY letters are
# pressed flat, its screen faces (their own UV island) get the glass, and it is scaled so its screen is the solved one's
# width, placed with the screen where the solve put it and its front face at the origin.
bpy.ops.import_scene.gltf(filepath=CRT_MODEL)
crt = [o for o in scene.objects if o.type == "MESH" and o.name.startswith("crt_tv")][0]
crt.rotation_mode = "XYZ"
crt.rotation_euler = (0, 0, 0)
cme = crt.data
bm = bmesh.new()
bm.from_mesh(cme)
logo = []  # loose parts lying wholly in the box round the SONY under the screen
seen = set()
for v in bm.verts:
    if v in seen:
        continue
    comp, stack = [], [v]
    seen.add(v)
    while stack:
        x = stack.pop()
        comp.append(x)
        for e in x.link_edges:
            w = e.other_vert(x)
            if w not in seen:
                seen.add(w)
                stack.append(w)
    if all(abs(p.co.x) < 0.024 and 0.045 < p.co.z < 0.058 and p.co.y < -0.1715 for p in comp):
        logo += comp
uvl = bm.loops.layers.uv.active
# the letters sit in letter-shaped holes in the face: they are pressed flat into it instead, and take the face's own
# texture mapping there (both fitted to the face round them), so they read as plain bezel
logo_set = set(logo)
near = [f for f in bm.faces if not any(v in logo_set for v in f.verts)
        and all(abs(v.co.x) < 0.03 and 0.040 < v.co.z < 0.063 and v.co.y < -0.17 for v in f.verts)]
pts = np.array([(l.vert.co.x, l.vert.co.z, 1.0) for f in near for l in f.loops])
plane = np.linalg.lstsq(pts, np.array([l.vert.co.y for f in near for l in f.loops]), rcond=None)[0]
uvfit = np.linalg.lstsq(pts, np.array([l[uvl].uv[:] for f in near for l in f.loops]), rcond=None)[0]
for v in logo:
    v.co.y = float(np.dot((v.co.x, v.co.z, 1.0), plane)) - 0.00002
    for l in v.link_loops:
        l[uvl].uv = tuple(np.dot((v.co.x, v.co.z, 1.0), uvfit))
for f in {f for v in logo for f in v.link_faces}:
    f.smooth = False
bm.normal_update()
scr_faces = []
for f in bm.faces:
    u = sum((l[uvl].uv for l in f.loops), Vector((0, 0))) / len(f.loops)
    if ISL_U0 < u.x < ISL_U1 and ISL_V0 < u.y < ISL_V1:
        f.material_index = 1
        scr_faces.append(f)
scr = np.array([v.co[:] for f in scr_faces for v in f.verts])
bm.to_mesh(cme)
bm.free()
print("crt: flattened", len(logo), "logo verts from", len(near), "faces round them;", len(scr_faces), "screen faces; screen x", scr[:, 0].min(), scr[:, 0].max(),
      "z", scr[:, 2].min(), scr[:, 2].max())
assert len(logo) > 1000 and len(near) > 4 and 250 < len(scr_faces) < 400
assert abs((scr[:, 0].max() - scr[:, 0].min()) - CRT_SCREEN_W) < 0.003
crt_mat = cme.materials[0]
nt = crt_mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
for n in list(nt.nodes):
    if n.type in ("TEX_IMAGE", "SEPARATE_COLOR", "NORMAL_MAP"):
        nt.nodes.remove(n)


def crt_tex(name, socket, non_color=True):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(CRT_TEX + f"crt_tv_{name}.png")
    if non_color:
        t.image.colorspace_settings.name = "Non-Color"
    if socket == "Normal":
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        nt.links.new(t.outputs["Color"], bsdf.inputs[socket])
    return t


crt_tex("BaseColor", "Base Color", non_color=False)
crt_tex("Roughness", "Roughness")
crt_tex("Metallic", "Metallic")
crt_tex("Normal", "Normal")
# its emissive map is test bars on the screen and the power LED: the screen faces are glass here, so only the LED shows
crt_tex("Emissive", "Emission Color", non_color=False)
bsdf.inputs["Emission Strength"].default_value = 2.0
cme.materials.append(glass)
sx, sz = (scr[:, 0].min() + scr[:, 0].max()) / 2, (scr[:, 2].min() + scr[:, 2].max()) / 2
crt.scale = (CRT_S, CRT_S, CRT_S)
crt.location = Vector((SX - CRT_S * sx, -CRT_S * CRT_FRONT_Y, SY - CRT_S * sz))
TABLE = SY - CRT_S * sz  # its feet (the model's z 0) stand on the table
glass_o = crt
tv_parts = [crt]
print("crt: scale", CRT_S, "table", TABLE, "back", BODY_BACK, "wall", WALL_DEPTH)

# ---- the room ------------------------------------------------------------------------------------------------
def wall_point(s, y, off=0.0):
    """TV space point on the wall s along it (s=0 straight behind the TV), at height y, off toward the room."""
    return (s * math.cos(WALL_YAW) + off * math.sin(WALL_YAW), y, -WALL_DEPTH - s * math.sin(WALL_YAW) + off * math.cos(WALL_YAW))


def wall_box(name, s0, s1, y0, y1, off0, off1, mat, bevel=0.0):
    sx, sy, sz = s1 - s0, y1 - y0, off1 - off0
    cs, cy, co = (s0 + s1) / 2, (y0 + y1) / 2, (off0 + off1) / 2
    o = box(name, 0, 0, 0, sx, sy, sz, mat, bevel=bevel)
    p = wall_point(cs, cy, co)
    o.location = V(*p)
    o.rotation_euler = (0, 0, WALL_YAW)
    return o


TOP_BAND, BOT_BAND, SILL = HS  # the window frame's top and bottom, the sill's lower edge (TV y)
wall_box("wall_low", -3, 3, TABLE - 0.9, SILL, -0.05, 0.0, wall_m)
wall_box("sill", -3, 3, SILL, BOT_BAND, 0.0, 0.035, sill_m, bevel=0.004)
wall_box("frame_band", -3, 3, BOT_BAND, TOP_BAND, -0.01, 0.022, frame_m, bevel=0.003)
wall_box("frame_groove", -3, 3, BOT_BAND + 0.045, BOT_BAND + 0.062, 0.018, 0.024, principled("groove", (0.01, 0.01, 0.01), 0.6))
wall_box("frame_top_lip", -3, 3, TOP_BAND - 0.012, TOP_BAND, 0.022, 0.03, frame_m, bevel=0.002)
# the window: mullions every 1.25 m (one at x 0.74 as in the shot), glass, the outside
for s in [remap_wall(m, HS[0] + 0.1)[0] for m in (-1.76, -0.51, 0.74, 1.99)]:
    wall_box(f"mullion{s}", s - 0.028, s + 0.028, TOP_BAND, TOP_BAND + 1.4, -0.01, 0.03, frame_m, bevel=0.003)
wg_o = wall_box("window_glass", -3, 3, TOP_BAND, TOP_BAND + 1.4, 0.004, 0.009, window_glass)
wg_o.visible_shadow = False
wg_o.visible_camera = False
outside = wall_box("outside", -6, 6, TOP_BAND - 0.4, TOP_BAND + 2.4, -2.6, -2.59, outside_m)
# planar UVs over the whole face (a box's own UVs give each face a small patch of the image)
for poly in outside.data.polygons:
    for li in poly.loop_indices:
        v = outside.data.vertices[outside.data.loops[li].vertex_index].co
        outside.data.uv_layers.active.data[li].uv = (v.x / 6.0 + 0.5, v.z / 1.5 + 1.1)
# a vertical conduit on the wall, right of the GameCube
cond_p = wall_point(remap_wall(0.93, (TABLE + SILL) / 2)[0], (TABLE + SILL) / 2, 0.012)
cylinder("conduit", cond_p[0], cond_p[1], cond_p[2], 0.011, SILL - TABLE, "y", cable_white)
bpy.data.objects["conduit"].rotation_euler = (0, 0, 0)

# the table: laminate top, dark edge band, a black steel frame below the front edge
TD_FRONT = 0.62
table = box("table", 0, TABLE - 0.0125, (-WALL_DEPTH - 0.2 + TD_FRONT) / 2, 4.0, 0.025, WALL_DEPTH + 0.2 + TD_FRONT, table_m, bevel=0.002)
box("table_edge", 0, TABLE - 0.0125, TD_FRONT - 0.002, 4.0, 0.027, 0.004, edge_m, bevel=0.0015)
box("apron", 0, TABLE - 0.06, TD_FRONT - 0.04, 3.9, 0.07, 0.03, steel, bevel=0.004)
for lx in (-1.3, 1.3):
    box(f"leg{lx}", lx, TABLE - 0.45, TD_FRONT - 0.06, 0.04, 0.85, 0.04, steel, bevel=0.003)

# ---- on the table --------------------------------------------------------------------------------------------
# the can (33 cl): label body, aluminium shoulder and lid
def toward(x, z, new_z):
    """The x that keeps a point at (x, z) where the picture shows it, moved to depth new_z (along its camera ray)."""
    return float(CAM[0] + (x - CAM[0]) * (new_z - CAM[2]) / (z - CAM[2]))


# the wall is nearer now: the can and the GameCube come forward along their rays, in front of it
can_z = -0.40
can_x = toward(-0.207, -0.615, can_z)
cyl = cylinder("can_body", can_x, TABLE + 0.0575, can_z, 0.033, 0.103, "y", can_label, verts=64)
bpy.data.objects["can_body"].rotation_euler = (0, 0, math.radians(-30))
cylinder("can_bottom", can_x, TABLE + 0.004, can_z, 0.030, 0.008, "y", alu, verts=64, bevel=0.002)
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=0.033, radius2=0.027, depth=0.009)
neck = mesh_obj("can_neck", bm, alu)
neck.location = V(can_x, TABLE + 0.1135, can_z)
for p in neck.data.polygons:
    p.use_smooth = True
cylinder("can_rim", can_x, TABLE + 0.1185, can_z, 0.0275, 0.002, "y", alu, verts=64, bevel=0.0008)
# the can reads 15% bigger in the shot than a 33 cl can there: scaled about its foot
can_base = V(can_x, TABLE, can_z)
for nm in ("can_body", "can_bottom", "can_neck", "can_rim"):
    ob = bpy.data.objects[nm]
    ob.location = can_base + (ob.location - can_base) * 1.07
    ob.scale = ob.scale * 1.07
# the GameCube, its back to us (we see its rear, as in the shot), a white card on the lid
gc_z = -0.29
gc_x = toward(0.505, -0.40, gc_z)
gc = box("gc", gc_x, TABLE + 0.056 + 0.035, gc_z, 0.150, 0.110, 0.160, gc_black, bevel=0.006)
box("gbp", gc_x, TABLE + 0.018, gc_z, 0.150, 0.036, 0.160, gc_black, bevel=0.004).rotation_euler = (0, 0, math.radians(-8))
box("gbp_seam", gc_x, TABLE + 0.0365, gc_z, 0.152, 0.002, 0.162, principled("seam2", (0.0, 0.0, 0.0), 0.8)).rotation_euler = (0, 0, math.radians(-8))
gc.rotation_euler = (0, 0, math.radians(-8))
box("gc_lid_ring", gc_x, TABLE + 0.1465, gc_z, 0.13, 0.002, 0.13, gc_grey, bevel=0.001).rotation_euler = (0, 0, math.radians(-8))
box("gc_card", gc_x - 0.025, TABLE + 0.1485, gc_z + 0.04, 0.11, 0.0015, 0.078, card_m).rotation_euler = (0, 0, math.radians(4))
# the bag of sweets against the wall behind it: a crumpled translucent bag, a few sweets inside
bag_p = wall_point(remap_wall(0.66, TABLE + 0.11)[0], TABLE + 0.11, 0.045)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=0.1, location=V(*bag_p))
bag = bpy.context.active_object
bag.name = "bag"
bag.scale = (1.25, 0.8, 1.15)
disp = bag.modifiers.new("crumple", "DISPLACE")
tx = bpy.data.textures.new("crumple", "VORONOI")
tx.noise_scale = 0.06
disp.texture = tx
disp.strength = 0.03
disp2 = bag.modifiers.new("crumple2", "DISPLACE")
tx2 = bpy.data.textures.new("crumple2", "CLOUDS")
tx2.noise_scale = 0.03
disp2.texture = tx2
disp2.strength = 0.012
bag.data.materials.append(bag_m)
for p in bag.data.polygons:
    p.use_smooth = True
import random
random.seed(3)
for k in range(14):
    px = bag_p[0] + random.uniform(-0.08, 0.08)
    py = TABLE + 0.03 + random.uniform(0, 0.12)
    pz = bag_p[2] + random.uniform(-0.05, 0.05)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=random.uniform(0.012, 0.02), location=V(px, py, pz))
    s = bpy.context.active_object
    s.scale = (1.0, 1.0, random.uniform(0.5, 0.9))
    s.data.materials.append(candy_m if k % 2 else candy2_m)
# the bag's knot on top
knot_p = (bag_p[0] + 0.03, TABLE + 0.205, bag_p[2] + 0.02)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.025, location=V(*knot_p))
bpy.context.active_object.scale = (1.0, 1.0, 0.6)
bpy.context.active_object.data.materials.append(bag_m)
# a power strip on the right with its switch lit, cables to it
strip_p = wall_point(0.98, TABLE + 0.022, 0.12)
st = box("strip", strip_p[0], strip_p[1], strip_p[2], 0.30, 0.04, 0.055, strip_m, bevel=0.006)
st.rotation_euler = (0, 0, -WALL_YAW + math.radians(6))
box("switch", strip_p[0] - 0.12, strip_p[1] + 0.021, strip_p[2], 0.022, 0.006, 0.016, switch_m, bevel=0.002)
for k in range(3):
    box(f"plug{k}", strip_p[0] - 0.06 + k * 0.06, strip_p[1] + 0.03, strip_p[2], 0.035, 0.03, 0.04, cable_black, bevel=0.005)
# cables: the TV's white mains lead along the wall to the left; black AV and power leads from the GameCube
def wpt(s_old, y_old, off):
    s_new, y_new = remap_wall(s_old, y_old)
    return wall_point(s_new, y_new, off)


curve("tv_mains", [(-0.05, TABLE + 0.08, BODY_BACK + 0.06), (-0.10, TABLE + 0.05, BODY_BACK + 0.005), wpt(-0.30, TABLE + 0.105, 0.012),
                   wpt(-0.9, TABLE + 0.11, 0.025), wpt(-1.6, TABLE + 0.115, 0.05)], 0.0035, cable_white)
curve("gc_av", [(gc_x - 0.04, TABLE + 0.04, gc_z + 0.08), (0.30, TABLE + 0.005, -0.25), (0.10, TABLE + 0.004, -0.33), (0.02, TABLE + 0.08, -0.37)], 0.0028, cable_black)
curve("gc_power", [(gc_x + 0.03, TABLE + 0.03, gc_z + 0.08), (0.62, TABLE + 0.004, -0.30), (0.85, TABLE + 0.004, -0.36), (strip_p[0] + 0.06, TABLE + 0.03, strip_p[2])], 0.0032, cable_black)
curve("strip_lead", [(strip_p[0] + 0.15, TABLE + 0.02, strip_p[2]), (1.3, TABLE + 0.005, -0.30), (1.5, TABLE + 0.01, -0.33), (1.7, TABLE - 0.3, -0.33)], 0.0035, cable_black)
curve("controller_cable", [(gc_x - 0.06, TABLE + 0.02, gc_z + 0.09), (0.35, TABLE + 0.004, -0.10), (0.25, TABLE + 0.004, 0.25), (0.15, TABLE + 0.003, 0.55)], 0.0022, cable_black)
# a bracket sheet and a pen at the front left
paper = box("paper", -0.52, TABLE + 0.0004, 0.16, 0.21, 0.0006, 0.297, paper_m)
paper.rotation_euler = (0, 0, math.radians(14))
pen = cylinder("pen", -0.40, TABLE + 0.0045, 0.10, 0.0045, 0.14, "x", pen_m, verts=16)
pen.rotation_euler = (0, math.radians(90), math.radians(-25))
# a second sheet under it, slightly askew
box("paper2", -0.60, TABLE + 0.0002, 0.20, 0.21, 0.0004, 0.297, principled("paper2", (0.85, 0.85, 0.82), 0.85)).rotation_euler = (0, 0, math.radians(-8))

# ---- light ---------------------------------------------------------------------------------------------------
world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.75, 0.72, 0.68, 1)
bg.inputs["Strength"].default_value = 0.012


def area(name, loc, size, energy, color, rot):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = size
    ld.energy = energy
    ld.color = color
    o = link(bpy.data.objects.new(name, ld))
    o.location = V(*loc)
    o.rotation_euler = rot
    o.visible_camera = False
    return o


# overcast daylight coming in through the window behind the TV, from above
area("window_sky", (0.0, TOP_BAND + 0.7, -WALL_DEPTH + 0.05), (5.0, 1.2), 170, (0.92, 0.96, 1.0), (math.radians(-125), 0, 0))
# the room's fluorescent ceiling panels, in front and above (they light the TV's face evenly)
area("ceiling_a", (0.7, 1.25, 0.7), (1.2, 0.3), 48, (1.0, 0.92, 0.80), (0, 0, 0))
area("ceiling_b", (0.9, 1.25, -0.5), (1.2, 0.3), 28, (1.0, 0.92, 0.80), (0, 0, 0))
area("ceiling_c", (-1.4, 1.25, 1.6), (1.2, 0.3), 0.5, (1.0, 0.92, 0.80), (0, 0, 0))
# the room behind the camera bouncing light back
area("room_bounce", (-1.2, 0.3, 3.2), (3.0, 1.5), 0.0, (1.0, 0.95, 0.88), (math.radians(90), 0, math.radians(200)))

# ---- camera --------------------------------------------------------------------------------------------------
def rot(r):
    rx, ry, rz = r
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


cd = bpy.data.cameras.new("cam")
cam = link(bpy.data.objects.new("cam", cd))
scene.camera = cam
Rw = rot(CAM[3:6])  # world -> camera (TV space)
M = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # TV space -> Blender
Rb = M @ Rw.T
mw = Matrix(((Rb[0, 0], Rb[0, 1], Rb[0, 2], 0), (Rb[1, 0], Rb[1, 1], Rb[1, 2], 0), (Rb[2, 0], Rb[2, 1], Rb[2, 2], 0), (0, 0, 0, 1)))
mw.translation = V(*CAM[:3])
cam.matrix_world = mw
# the solve's 4:3 frame: its vertical field of view kept, wider frames see more to the sides
vfov = 2 * math.atan(math.tan(math.radians(HFOV_HALF)) * 0.75)
cd.sensor_fit = "VERTICAL"
cd.sensor_height = 24.0
cd.lens = 12.0 / math.tan(vfov / 2)
cd.clip_start = 0.05
cd.dof.use_dof = PASS != "uv"
cd.dof.focus_distance = float(np.linalg.norm(CAM[:3]))
cd.dof.aperture_fstop = 4.0

# ---- passes --------------------------------------------------------------------------------------------------
everything = [o for o in scene.objects if o.type in ("MESH", "CURVE")]
if PASS == "screenlight":
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    for o in scene.objects:
        if o.type == "LIGHT":
            o.hide_render = True
    outside.hide_render = True
    bpy.data.objects["switch"].hide_render = True
    bsdf.inputs["Emission Strength"].default_value = 0.0  # the TV's LED
    glass_o.data.materials[1] = screen_emit
elif PASS == "uv":
    m = bpy.data.materials.new("uv_emit")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    # the island's UVs -> the tube's raster (u right, v up), the picture a little past the glass's edge (overscan)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
    u0, u1, v0, v1 = ISL_UV
    OVERSCAN = 1.035

    def lin(src, a, b):  # (src - a) / (b - a), shrunk about 0.5 by the overscan
        m1 = nt.nodes.new("ShaderNodeMath")
        m1.operation = "MULTIPLY_ADD"
        m1.inputs[1].default_value = 1.0 / ((b - a) * OVERSCAN)
        m1.inputs[2].default_value = 0.5 - (a + b) / 2 / ((b - a) * OVERSCAN)
        nt.links.new(src, m1.inputs[0])
        return m1.outputs[0]
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(lin(sep.outputs["Y"], v0, v1), comb.inputs["X"])
    nt.links.new(lin(sep.outputs["X"], u1, u0), comb.inputs["Y"])
    e = nt.nodes.new("ShaderNodeEmission")
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(comb.outputs["Vector"], e.inputs["Color"])
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
    hold = bpy.data.materials.new("hold")
    hold.use_nodes = True
    hn = hold.node_tree
    for n in list(hn.nodes):
        hn.nodes.remove(n)
    hn.links.new(hn.nodes.new("ShaderNodeHoldout").outputs[0], hn.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    glass_o.data.materials[0] = hold
    glass_o.data.materials[1] = m
    for ob in everything:
        if ob is not glass_o:
            ob.hide_render = True
    for ob in scene.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 1.0

if PASS in ("base", "preview"):
    scene.use_nodes = True
    nt = scene.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.inputs["Threshold"].default_value = 0.9
    glare.inputs["Strength"].default_value = 0.12
    glare.inputs["Size"].default_value = 0.6
    lens = nt.nodes.new("CompositorNodeLensdist")
    lens.inputs["Dispersion"].default_value = 0.006
    lens.inputs["Distortion"].default_value = 0.0
    mask = nt.nodes.new("CompositorNodeEllipseMask")
    mask.inputs["Size"].default_value = (1.25, 1.35)
    blur = nt.nodes.new("CompositorNodeBlur")
    blur.size_x = blur.size_y = 400
    blur.use_relative = False
    vig = nt.nodes.new("CompositorNodeMixRGB")
    vig.blend_type = "MULTIPLY"
    ramp = nt.nodes.new("CompositorNodeMapRange")
    ramp.inputs["To Min"].default_value = 0.82
    ramp.inputs["To Max"].default_value = 1.0
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], lens.inputs["Image"])
    nt.links.new(mask.outputs["Mask"], blur.inputs["Image"])
    nt.links.new(blur.outputs["Image"], ramp.inputs["Value"])
    nt.links.new(lens.outputs["Image"], vig.inputs[1])
    nt.links.new(ramp.outputs["Value"], vig.inputs[2])
    nt.links.new(vig.outputs["Image"], comp.inputs["Image"])
bpy.ops.render.render(write_still=True)
print("rendered", PASS, OUT)
