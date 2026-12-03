import random
import sys
from pathlib import Path
import time
from collections import deque
import numpy as np
import pygame
import moderngl
from scipy.spatial import cKDTree

# ====================== WINDOW ====================== #

WIDTH, HEIGHT = 1280, 720

BG_COLOR = (40 / 255, 40 / 255, 60 / 255)

# NOTE: FOV depends on WIDTH; recomputed on resize (see main loop).
FOV = WIDTH * (np.tan(np.radians(30)) * 0.0425)
NEAR = 0.1
FAR = 10000.0

# shadow intensity for making sure shadows have variable darkness for different users; 0.0 = no shadows at all, 1.0 = maximum shadow darkness
SHADOW_INTENSITY = 1.0

# list of .obj files to choose from; make sure they are in the same directory as this script and are refrenced correctly if you add them
filename_current_bank = [
    "ruined-dragonlord-of-lightning.obj",
    "Shading-Tester.obj"
]

# === DFAO (Distance Field Ambient Occlusion) === #
# The model is baked into a 3D distance field once at startup; the fragment
# shader marches a few directions around the normal and checks how much
# geometry sits within DFAO_RADIUS of each sample point.
SDF_RESOLUTION = 64        # voxels per axis for the baked distance field
DFAO_RADIUS = 0.35         # world-space sampling radius (tweak to taste)
DFAO_INTENSITY = 0.85      # 0.0 = no AO, 1.0 = full AO
DFAO_BIAS_SCALE = 1.5      # normal-offset bias, in voxels (self-occlusion guard)
# === DFAO === #

# === SHADOW MAPPING === #
SHADOW_MAP_SIZE = 2048
LIGHT_DIR = np.array([0.0, -1.0, 0.0], dtype=np.float32)
# Depth bias for shadow-map comparison (raised slightly to fight acne).
SHADOW_DEPTH_BIAS = 0.012
# === SHADOW MAPPING === #

# ====================== OBJ + MTL LOADING ====================== #

def resolve_obj_index(raw_index, count):
    """OBJ indices are 1-based; negative indices count backward."""
    index = int(raw_index)
    return index - 1 if index > 0 else count + index

def load_mtl(filename):
    """Load diffuse material colors and map_Kd texture paths from an MTL."""
    materials = {}
    current = None
    mtl_dir = Path(filename).resolve().parent

    with open(filename, "r", encoding="utf-8", errors="replace") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            command = parts[0]

            if command == "newmtl" and len(parts) >= 2:
                current = parts[1]
                materials[current] = {
                    "color": (1.0, 1.0, 1.0),
                    "texture_path": None
                }

            elif current is not None and command == "Kd" and len(parts) >= 4:
                materials[current]["color"] = tuple(
                    max(0.0, min(1.0, float(value))) for value in parts[1:4]
                )

            elif current is not None and command == "map_Kd" and len(parts) >= 2:
                texture_name = " ".join(parts[1:])
                if texture_name.startswith("-"):
                    option_parts = parts[1:]
                    i = 0
                    while i < len(option_parts) and option_parts[i].startswith("-"):
                        option = option_parts[i]
                        i += 1
                        if option in ("-o", "-s", "-t"):
                            consumed = 0
                            while i < len(option_parts) and consumed < 3:
                                try:
                                    float(option_parts[i])
                                    i += 1
                                    consumed += 1
                                except ValueError:
                                    break
                        elif option in ("-mm",):
                            i = min(i + 2, len(option_parts))
                        elif option in ("-clamp", "-blendu", "-blendv",
                                        "-boost", "-bm", "-texres", "-type"):
                            i = min(i + 1, len(option_parts))
                        else:
                            break
                    texture_name = " ".join(option_parts[i:])

                if texture_name:
                    materials[current]["texture_path"] = str(
                        (mtl_dir / texture_name).resolve()
                    )

    return materials

def load_obj(filename):
    vertices = []
    texcoords = []
    faces_by_material = {}
    materials = {}
    current_material = "__default__"
    obj_dir = Path(filename).resolve().parent

    with open(filename, "r", encoding="utf-8", errors="replace") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            command = parts[0]

            if command == "v" and len(parts) >= 4:
                vertices.append([float(v) for v in parts[1:4]])

            elif command == "vt" and len(parts) >= 3:
                texcoords.append([float(parts[1]), float(parts[2])])

            elif command == "mtllib" and len(parts) >= 2:
                for library in parts[1:]:
                    mtl_path = obj_dir / library
                    if mtl_path.exists():
                        materials.update(load_mtl(mtl_path))
                    else:
                        print(f"Warning: MTL file not found: {mtl_path}")

            elif command == "usemtl" and len(parts) >= 2:
                current_material = parts[1]

            elif command == "f" and len(parts) >= 4:
                corners = []
                for token in parts[1:]:
                    fields = token.split("/")
                    vi = resolve_obj_index(fields[0], len(vertices))
                    ti = None
                    if len(fields) > 1 and fields[1]:
                        ti = resolve_obj_index(fields[1], len(texcoords))
                    corners.append((vi, ti))

                target = faces_by_material.setdefault(current_material, [])
                for i in range(1, len(corners) - 1):
                    target.append((corners[0], corners[i], corners[i + 1]))

    return {
        "vertices": np.asarray(vertices, dtype=np.float32),
        "texcoords": np.asarray(texcoords, dtype=np.float32).reshape(-1, 2),
        "faces_by_material": faces_by_material,
        "materials": materials
    }


# ====================== CAMERA ====================== #

def get_camera_basis(yaw, pitch):
    forward = np.array([
        np.sin(yaw + 0.15) * np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw + 0.15) * np.cos(pitch)
    ], dtype=np.float32)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    right = np.cross(world_up, forward)
    right_norm = np.linalg.norm(right)

    if right_norm > 1e-6:
        right /= right_norm

    up = np.cross(forward, right)

    return forward, right, up

def fit_camera_distance(vertices, focal_pixels, width, height, padding=1.15):
    if len(vertices) == 0:
        return 6.75

    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    center = (mins + maxs) * 0.5
    radius = float(np.linalg.norm(maxs - mins) * 0.5)

    tan_half_y = height / (2.0 * focal_pixels)
    tan_half_x = width / (2.0 * focal_pixels)
    tan_half = min(tan_half_x, tan_half_y)

    distance = radius / max(tan_half, 1e-6)

    return distance * padding

# === SHADOW MAPPING === #
def make_light_view_projection(vertices, light_dir):
    """
    Build a view*projection matrix for a directional light.
    Standard OpenGL orthographic that produces NDC z in [-1, 1].
    """
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    center = (mins + maxs) * 0.5
    radius = float(np.linalg.norm(maxs - mins) * 0.5) * 1.5

    light_dir = np.asarray(light_dir, dtype=np.float32)
    light_dir = light_dir / np.linalg.norm(light_dir)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(light_dir, world_up))) > 0.99:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    right = np.cross(world_up, light_dir)
    right /= np.linalg.norm(right)
    up = np.cross(light_dir, right)

    eye = center + light_dir * (radius * 3.0)

    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = up
    view[2, :3] = -light_dir
    view[0, 3] = -np.dot(right, eye)
    view[1, 3] = -np.dot(up, eye)
    view[2, 3] = -np.dot(-light_dir, eye)

    near = 0.5
    far  = radius * 8.0

    ortho = np.zeros((4, 4), dtype=np.float32)
    ortho[0, 0] =  1.0 / radius
    ortho[1, 1] =  1.0 / radius
    # The light view rows place geometry at +z in front of the eye (same
    # convention as make_view_matrix / make_projection_matrix), so the depth
    # row must use the positive-z form z_ndc = 2z/(f-n) - (f+n)/(f-n).
    # The standard negative-z form pushed the entire model to z_ndc < -1,
    # clipping every triangle out of the shadow map (empty shadow map).
    ortho[2, 2] =  2.0 / (far - near)
    ortho[2, 3] = -(far + near) / (far - near)
    ortho[3, 3] =  1.0

    return (ortho @ view).astype(np.float32)
# === SHADOW MAPPING === #

# ====================== DFAO: DISTANCE FIELD BAKE ====================== #

def build_sdf(vertices, faces_by_material, resolution=SDF_RESOLUTION,
              max_surface_samples=250_000, sample_radius=DFAO_RADIUS):
    """
    Bake an UNSIGNED 3D distance field of the mesh into a voxel grid.

    Strategy: sample a dense, area-weighted point cloud on all triangle
    surfaces, build a KD-tree over it, then query nearest-surface distance
    at every voxel center. AO only needs distances (never signs), so an
    unsigned field is enough and avoids expensive inside/outside tests.
    """
    tri_idx = np.asarray(
        [tri for tris in faces_by_material.values() for tri in tris],
        dtype=np.int64,
    )[:, :, 0]

    if len(tri_idx) == 0:
        return None

    v0 = vertices[tri_idx[:, 0]]
    v1 = vertices[tri_idx[:, 1]]
    v2 = vertices[tri_idx[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())

    if total_area <= 0.0:
        return None

    print("Baking distance field for DFAO...")

    # Area-weighted sample counts per triangle (at least 1 each).
    counts = np.maximum(
        1,
        np.round(areas / total_area * max_surface_samples).astype(np.int64)
    )

    rng = np.random.default_rng(7)
    sample_chunks = []
    # Vectorize across triangles that share the same sample count.
    for k in np.unique(counts):
        mask = counts == k
        t0, t1, t2 = v0[mask], v1[mask], v2[mask]
        m = len(t0)
        r1 = np.sqrt(rng.random((m, k, 1))).astype(np.float32)
        r2 = rng.random((m, k, 1)).astype(np.float32)
        # Uniform barycentric coordinates on each triangle.
        pts = (t0[:, None, :] * (1.0 - r1)
               + t1[:, None, :] * (r1 * (1.0 - r2))
               + t2[:, None, :] * (r1 * r2))
        sample_chunks.append(pts.reshape(-1, 3))

    surface_points = np.vstack(sample_chunks).astype(np.float32)
    tree = cKDTree(surface_points)

    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    extent = maxs - mins

    # Pad the grid so sampling slightly outside the mesh still works.
    margin = extent * 0.1 + sample_radius
    origin = mins - margin
    extent = extent + 2.0 * margin

    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = (origin[None, :]
            + np.stack([gx, gy, gz], axis=-1).reshape(-1, 3) * extent[None, :])

    distances = tree.query(grid, k=1)[0].astype(np.float32)
    distances = distances.reshape(resolution, resolution, resolution)

    return {
        "data": distances,
        "origin": origin.astype(np.float32),
        "extent": extent.astype(np.float32)
    }

# ====================== MODEL ====================== #

filename = random.choice(filename_current_bank)

obj = load_obj(filename)
obj["vertices"] *= 1 / 16

triangle_count = sum(len(group) for group in obj["faces_by_material"].values())
print("Vertices:", len(obj["vertices"]))
print("UV coordinates:", len(obj["texcoords"]))
print("Triangles:", triangle_count)
print("Materials:", len(obj["materials"]))
print("Material groups:", len(obj["faces_by_material"]))

objects = [obj]

# Bake the distance field once; the model is static.
sdf = build_sdf(obj["vertices"], obj["faces_by_material"])

# === SHADOW MAPPING === #
# Precompute the light view-projection since the model and light are static.
light_view_projection = make_light_view_projection(obj["vertices"], LIGHT_DIR)
# === SHADOW MAPPING === #

# ====================== CAMERA VARIABLES ====================== #

_model_min = obj["vertices"].min(axis=0)
_model_max = obj["vertices"].max(axis=0)
_model_center = (_model_min + _model_max) * 0.5

camerax = float(_model_center[0])
cameray = float(_model_center[1])

yaw = 3
pitch = 0.0
zoom = 10

_initial_focal_pixels = FOV * zoom
cameraz = float(
    _model_center[2] + fit_camera_distance(
        obj["vertices"],
        _initial_focal_pixels,
        WIDTH,
        HEIGHT,
    )
)

# ====================== SHADERS ====================== #

# === SHADOW MAPPING === #
SHADOW_VERTEX_SHADER = """
#version 330

in vec3 in_pos;

uniform mat4 light_view_projection;

void main() {
    gl_Position = light_view_projection * vec4(in_pos, 1.0);
}
"""

SHADOW_FRAGMENT_SHADER = """
#version 330

void main() {
    // Depth-only pass; nothing to write.
}
"""
# === SHADOW MAPPING === #

VERTEX_SHADER = """
#version 330

in vec3 in_pos;
in vec2 in_uv;
in vec3 in_normal;

uniform mat4 view;
uniform mat4 projection;
uniform mat4 light_view_projection;

out vec2 uv;
out vec3 world_pos;
out vec3 world_normal;
out vec4 light_space_pos;

void main() {
    uv = in_uv;
    world_pos = in_pos;                       // model matrix is identity
    world_normal = normalize(in_normal);
    vec4 clip = projection * view * vec4(in_pos, 1.0);
    gl_Position = clip;
    light_space_pos = light_view_projection * vec4(in_pos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330

in vec2 uv;                         // interpolated UV coordinates
in vec3 world_pos;                  // model-space position (model matrix is identity)
in vec3 world_normal;               // model-space normal (model matrix is identity)
in vec4 light_space_pos;            // position in light's clip space

uniform sampler2D diffuse_texture;  // diffuse texture for the model
uniform sampler2D shadow_map;       // pre-rendered shadow map from light's POV
uniform sampler3D sdf_tex;          // baked object-space distance field
uniform mat4 light_view_projection; // precomputed light view-projection for shadow mapping
uniform vec3 light_dir;             // normalized light direction in world space
uniform vec3 camera_pos;            // world-space camera position
uniform vec3 sdf_origin;            // world-space min corner of the grid
uniform vec3 sdf_extent;            // world-space size of the grid
uniform float dfao_radius;          // world-space AO sample radius
uniform float dfao_intensity;       // 0 = off, 1 = full AO
uniform float dfao_bias;            // normal-offset to avoid self-shadowing
uniform int use_texture;            // 0 = no texture, 1 = use texture
uniform float cast_shadow_intensity;// 0 = no shadow, 1 = full shadow
uniform float shadow_depth_bias;    // depth bias for shadow map comparison
uniform vec3 bounds_center;         // world-space center of the bounding sphere for shadow casting
uniform float bounds_radius;        // world-space radius of the bounding sphere for shadow casting

out vec4 fragColor;                 // final output color

float shadow_at_proj(vec3 proj_coords) {
    if (proj_coords.z > 1.0 || proj_coords.z < 0.0) return 0.0;
    if (proj_coords.x < 0.0 || proj_coords.x > 1.0 ||
        proj_coords.y < 0.0 || proj_coords.y > 1.0) return 0.0;

    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    float shadow = 0.0;
    float current = proj_coords.z;
    float softness = max(shadow_depth_bias * 0.5, 0.002);

    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float closest = texture(shadow_map,
                proj_coords.xy + vec2(x, y) * texel).r;
            shadow += smoothstep(
                closest + shadow_depth_bias - softness,
                closest + shadow_depth_bias + softness,
                current
            );
        }
    }
    return shadow / 9.0;
}

// Nearest-surface distance at a world position (dfao_radius outside the grid).
float sdf_distance(vec3 p) {
    vec3 uvw = (p - sdf_origin) / sdf_extent;
    if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) {
        return dfao_radius;
    }
    return texture(sdf_tex, uvw).r;
}

// DFAO: march a small fixed hemisphere around the normal. Each direction is occluded in proportion to how much geometry crowds within dfao_radius.
float dfao(vec3 p, vec3 n) {
    const vec3 offsets[8] = vec3[8](
        vec3( 1.0,  0.0,  0.0),
        vec3(-1.0,  0.0,  0.0),
        vec3( 0.0,  1.0,  0.0),
        vec3( 0.0, -1.0,  0.0),
        vec3( 0.0,  0.0,  1.0),
        vec3( 0.0,  0.0, -1.0),
        vec3( 0.7,  0.7,  0.0),
        vec3(-0.7, -0.7,  0.0)
    );

    float occ = 0.0;
    for (int i = 0; i < 8; ++i) {
        vec3 d = n + offsets[i] * 0.9;
        float len = length(d);
        vec3 dir = len > 1e-4 ? d / len : n;
        float dist = sdf_distance(p + n * dfao_bias + dir * dfao_radius);
        occ += clamp(1.0 - dist / dfao_radius, 0.0, 1.0);
    }

    // Blend between no AO (1.0) and full AO based on intensity
    float ao_amount = occ / 8.0;
    return clamp(1.0 - (ao_amount * clamp(dfao_intensity, 0.0, 1.0)), 0.6, 1.0); 
}

void main() {
    vec4 texel = use_texture == 1
        ? texture(diffuse_texture, uv)
        : vec4(1.0);

    // 1. Get the vertex normal
    vec3 n = normalize(world_normal);
    
    // 2. Calculate the TRUE direction from the surface to the camera
    vec3 view_dir = normalize(camera_pos - world_pos);
    
    // 3. If the normal points away from the camera, flip it.
    // This forces all visible polygons to face the viewer, killing the stripes.
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }

    vec3 ldir = normalize(light_dir);

    // 1. Calculate the base light hitting this surface
    float NdotL = max(dot(n, ldir),0.0);
    
    // wrap lighting + small ambient floor
    float base_light = (NdotL * 0.6) + 0.6;

    // 2. Raycast for shadows
    float lit_visibility = 1.0; // Default to lit unless we hit something

    // Only cast shadows if the surface is actually facing the light
    // (This stops the inside of the wings from casting shadows on themselves)
    float facing = dot(n, ldir);
    if (facing > 0.0) {
        vec3 oc = world_pos - bounds_center;
        float b = dot(oc, ldir);
        float c = dot(oc, oc) - bounds_radius * bounds_radius;
        float disc = b * b - c;

        if (disc >= 0.0) {
            float sqrt_disc = sqrt(disc);
            float t_enter = -b - sqrt_disc;
            float t_exit  = -b + sqrt_disc;

            if (t_exit > 0.0) {
                float voxel = max(sdf_extent.x, max(sdf_extent.y, sdf_extent.z))
                    / float(textureSize(sdf_tex, 0).x);
                float hit_threshold = voxel * 1.5;

                float start_t = max(0.0, max(t_enter, 0.0) + dfao_bias);
                vec3 n_offset = n * dfao_bias;
                float march_len = max(t_exit - start_t, 0.0);
                
                float step_size = max(voxel * 0.5, 1e-5);
                int max_steps = int(clamp(ceil(march_len / step_size), 1.0, 128.0));

                float occluded = 0.0;
                for (int i = 0; i < 128; ++i) {
                    if (i >= max_steps) break;
                    float t = start_t + float(i) * step_size;
                    if (t > t_exit) break;

                    vec3 sample_pt = world_pos + ldir * t + n_offset;
                    if (sdf_distance(sample_pt) < hit_threshold) {
                        occluded = 1.0;
                        break;
                    }
                }

                lit_visibility = 1.0 - occluded;
            }
        }
    }

    float in_shadow = 1.0 - lit_visibility;
    
    // Soften the SDF shadow so it blends with the shadow map
    float shadow_mult = 1.0 - (in_shadow * clamp(cast_shadow_intensity, 0.0, 1.0) * 0.7);
    
    // Keep AO active on the body, but limit how dark it gets
    float ao = (facing > 0.0) ? dfao(world_pos, n) : 1.0;
    ao = max(ao, 0.5); // AO will never make a surface darker than 50%

    // 4. Final color output
    float light_mask = ao * shadow_mult; 

    vec3 final_color = texel.rgb * 1.3 * base_light * light_mask;

    fragColor = vec4(final_color, texel.a);
}
"""

# ====================== MATRIX FUNCTIONS ====================== #

def make_view_matrix(cam, right, up, forward):
    view = np.eye(4, dtype=np.float32)

    view[0, :3] = right
    view[1, :3] = up
    view[2, :3] = forward

    view[0, 3] = -np.dot(right, cam)
    view[1, 3] = -np.dot(up, cam)
    view[2, 3] = -np.dot(forward, cam)

    return view


def make_projection_matrix(focal_pixels, width, height, near, far):
    projection = np.zeros((4, 4), dtype=np.float32)

    projection[0, 0] = 2 * focal_pixels / width
    projection[1, 1] = 2 * focal_pixels / height

    projection[2, 2] = (far + near) / (far - near)
    projection[2, 3] = -(2 * far * near) / (far - near)

    projection[3, 2] = 1.0

    return projection


# ====================== GPU GEOMETRY ====================== #

def build_gpu_geometry(obj):
    vertices = obj["vertices"]
    texcoords = obj["texcoords"]
    materials = obj["materials"]
    batches = []

    if len(vertices) == 0:
        return batches

    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    ranges = np.maximum(maxs - mins, 1e-6)

    # Match the shadow map light direction
    light_dir = np.asarray(LIGHT_DIR, dtype=np.float32)
    light_dir = light_dir / np.linalg.norm(light_dir)
    fill_dir = -light_dir

    vertex_normals = np.zeros_like(vertices, dtype=np.float32)

    for material_name, triangles in obj["faces_by_material"].items():
        if not triangles:
            continue
        tri_idx = np.asarray(triangles, dtype=np.int64)
        v0 = vertices[tri_idx[:, 0, 0]]
        v1 = vertices[tri_idx[:, 1, 0]]
        v2 = vertices[tri_idx[:, 2, 0]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        np.add.at(vertex_normals, tri_idx[:, 0, 0], face_normals)
        np.add.at(vertex_normals, tri_idx[:, 1, 0], face_normals)
        np.add.at(vertex_normals, tri_idx[:, 2, 0], face_normals)

    lengths = np.linalg.norm(vertex_normals, axis=1)
    lengths[lengths < 1e-8] = 1.0
    vertex_normals /= lengths[:, None]

    # --- LIGHTING --- #
    shade = np.ones(len(vertices), dtype=np.float32)

    np.clip(shade, 0.0, 1.0, out=shade)

    # --- EMIT BATCHES ---
    for material_name, triangles in obj["faces_by_material"].items():
        if not triangles:
            continue

        material = materials.get(material_name, {
            "color": (1.0, 1.0, 1.0),
            "texture_path": None
        })
        material_color = np.asarray(material["color"], dtype=np.float32)
        textured = bool(material.get("texture_path"))

        batch_positions = []
        batch_uvs = []
        batch_normals = []

        for tri in triangles:
            for vi, ti in tri:
                batch_positions.append(vertices[vi])
                if ti is not None and 0 <= ti < len(texcoords):
                    batch_uvs.append(texcoords[ti])
                else:
                    batch_uvs.append((0.0, 0.0))

                batch_normals.append(vertex_normals[vi])

        interleaved = np.column_stack((
            np.asarray(batch_positions, dtype=np.float32),
            np.asarray(batch_uvs, dtype=np.float32),
            np.asarray(batch_normals, dtype=np.float32)
        )).astype(np.float32)

        batches.append({
            "material_name": material_name,
            "data": interleaved,
            "texture_path": material.get("texture_path")
        })

    return batches

def load_texture(ctx, texture_path):
    if not texture_path:
        return None

    path = Path(texture_path)
    if not path.exists():
        print(f"Warning: texture not found: {path}")
        return None

    try:
        surface = pygame.image.load(str(path)).convert_alpha()
        width, height = surface.get_size()
        image_data = pygame.image.tostring(surface, "RGBA", True)
        texture = ctx.texture((width, height), 4, image_data)
        texture.build_mipmaps()
        texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        texture.repeat_x = True
        texture.repeat_y = True
        return texture
    except Exception as error:
        print(f"Warning: could not load texture {path}: {error}")
        return None

def make_sdf_texture(ctx, sdf, resolution=SDF_RESOLUTION):
    """Upload the baked distance field as a 3D float texture."""
    tex = ctx.texture3d(
        (resolution, resolution, resolution),
        1,
        # GL 3D textures expect x to vary fastest in memory; the baked grid
        # is (x, y, z) with z fastest, so transpose to (z, y, x) or the
        # shader samples an x/z-mirrored (wrong-side) distance field.
        np.ascontiguousarray(sdf["data"].transpose(2, 1, 0)).tobytes(),
        dtype='f4'
    )
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False
    tex.repeat_z = False
    return tex


# === SHADOW MAPPING === #
def make_shadow_fbo(ctx, size):
    """Depth-only framebuffer for shadow mapping."""
    shadow_tex = ctx.depth_texture((size, size))
    shadow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    # Manual comparison in the shader (sampler2D), not hardware compare.
    shadow_tex.compare_func = ''
    shadow_fbo = ctx.framebuffer(depth_attachment=shadow_tex)
    return shadow_fbo, shadow_tex
# === SHADOW MAPPING === #


# ====================== SIMULATION ====================== #



def main():
    global yaw, pitch
    global camerax, cameray, cameraz, zoom
    global WIDTH, HEIGHT, FOV

    pygame.init()

    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_MAJOR_VERSION, 3
    )
    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_MINOR_VERSION, 3
    )
    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_PROFILE_MASK,
        pygame.GL_CONTEXT_PROFILE_CORE
    )

    pygame.display.set_mode(
        (WIDTH, HEIGHT),
        pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
    )

    pygame.display.set_caption("ModernGL 3D Engine")

    ctx = moderngl.create_context()

    ctx.enable(moderngl.DEPTH_TEST)

    # Shader programs
    program = ctx.program(
        vertex_shader=VERTEX_SHADER,
        fragment_shader=FRAGMENT_SHADER
    )

    # === SHADOW MAPPING === #
    shadow_program = ctx.program(
        vertex_shader=SHADOW_VERTEX_SHADER,
        fragment_shader=SHADOW_FRAGMENT_SHADER
    )
    # === SHADOW MAPPING === #

    # Precalculate geometry and create one draw batch per material.
    batches = []
    for model in objects:
        batches.extend(build_gpu_geometry(model))

    for batch in batches:
        data = batch["data"]
        vbo = ctx.buffer(data.tobytes())
        # === SHADOW MAPPING === #
        # Store so the shadow VAO doesn't reference a garbage-collected buffer.
        batch["vbo"] = vbo
        # === SHADOW MAPPING === #

        # Full main-pass VAO (pos + uv + normal)
        main_vao = ctx.vertex_array(
            program,
            [(vbo, "3f 2f 3f", "in_pos", "in_uv", "in_normal")]
        )
        batch["vao"] = main_vao

        # === SHADOW MAPPING === #
        # Depth-only shadow pass VAO (positions only; skip uv+normal
        # = 2 + 3 + 3 floats = 32 bytes).
        shadow_vao = ctx.vertex_array(
            shadow_program,
            [(vbo, "3f 24x", "in_pos")]
        )
        batch["shadow_vao"] = shadow_vao
        # === SHADOW MAPPING === #

        batch["vertex_count"] = len(data)
        texture = load_texture(ctx, batch["texture_path"])
        batch["texture"] = texture

    # Upload the baked distance field for DFAO.
    sdf_tex = make_sdf_texture(ctx, sdf)

    # === SHADOW MAPPING === #
    shadow_fbo, shadow_tex = make_shadow_fbo(ctx, SHADOW_MAP_SIZE)
    # === SHADOW MAPPING === #

    # Set constant uniform values
    if "diffuse_texture" in program:
        program["diffuse_texture"].value = 0
    if "shadow_map" in program:                        # === SHADOW MAPPING === #
        program["shadow_map"].value = 2   
    if "sdf_tex" in program:                  
        program["sdf_tex"].value = 3                        # === DFAO === #
    if "cast_shadow_intensity" in program:
        program["cast_shadow_intensity"].value = SHADOW_INTENSITY
    if "shadow_depth_bias" in program:
        program["shadow_depth_bias"].value = SHADOW_DEPTH_BIAS

    # === DFAO === #
    program["sdf_origin"].write(sdf["origin"].tobytes())
    program["sdf_extent"].write(sdf["extent"].tobytes())
    program["dfao_radius"].value = DFAO_RADIUS
    program["dfao_intensity"].value = DFAO_INTENSITY
    program["dfao_bias"].value = DFAO_BIAS_SCALE * (
        float(sdf["extent"].max()) / SDF_RESOLUTION
    )
    # === DFAO === #

    # === SHADOW MAPPING === #
    # Static light, so write the light matrix once.
    if "light_view_projection" in program:
        shadow_program["light_view_projection"].write(
            light_view_projection.T.tobytes()
        )
        program["light_view_projection"].write(
            light_view_projection.T.tobytes()
        )
    _ldir = np.asarray(LIGHT_DIR, dtype=np.float32)
    _ldir /= np.linalg.norm(_ldir)
    _mins = obj["vertices"].min(axis=0)
    _maxs = obj["vertices"].max(axis=0)
    _center = ((_mins + _maxs) * 0.5).astype(np.float32)
    _radius = float(np.linalg.norm(_maxs - _mins) * 0.5)

    program["light_dir"].write(_ldir.tobytes())
    program["bounds_center"].write(_center.tobytes())
    program["bounds_radius"].value = _radius
    # === SHADOW MAPPING === #

    clock = pygame.time.Clock()

    frame_times = deque(maxlen=120)
    last_time = time.perf_counter()
    last_caption_time = time.perf_counter()
    avg_fps = 0.0

    move_speed = 3.0
    turn_speed = 1.6
    zoom_speed = 18.0
    pitch_limit = 1.57

    while True:

        # ====================== INPUT ====================== #

        dt = min(clock.tick(2400) / 1000.0, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            elif event.type == pygame.VIDEORESIZE:
                WIDTH, HEIGHT = event.w, event.h
                FOV = WIDTH * (np.tan(np.radians(30)) * 0.0425)

        keys = pygame.key.get_pressed()

        if keys[pygame.K_DOWN] or keys[pygame.K_k]:
            pitch -= turn_speed * dt

        if keys[pygame.K_UP] or keys[pygame.K_i]:
            pitch += turn_speed * dt

        if keys[pygame.K_RIGHT] or keys[pygame.K_l]:
            yaw += turn_speed * dt

        if keys[pygame.K_LEFT] or keys[pygame.K_j]:
            yaw -= turn_speed * dt

        pitch = np.clip(pitch, -pitch_limit, pitch_limit)

        forward, right, up = get_camera_basis(yaw, pitch)

        cam = np.array(
            [camerax, cameray, cameraz],
            dtype=np.float32
        )

        move_input = np.zeros(3, dtype=np.float32)

        if keys[pygame.K_w]:
            move_input += forward
        if keys[pygame.K_s]:
            move_input -= forward
        if keys[pygame.K_d]:
            move_input += right
        if keys[pygame.K_a]:
            move_input -= right
        if keys[pygame.K_e]:
            move_input[1] += 1.0
        if keys[pygame.K_q]:
            move_input[1] -= 1.0

        input_length = np.linalg.norm(move_input)
        if input_length > 1e-6:
            move_input /= input_length

        movement_multiplier_0 = 8.0 if keys[pygame.K_LSHIFT] else 1.0
        movement_multiplier_1 = 16.0 if keys[pygame.K_LCTRL] else 1.0

        cam += move_input * move_speed * movement_multiplier_0 * movement_multiplier_1 * dt

        camerax, cameray, cameraz = cam

        if keys[pygame.K_EQUALS] or keys[pygame.K_KP_PLUS]:
            zoom += zoom_speed * dt

        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            zoom -= zoom_speed * dt

        zoom = np.clip(zoom, 10, 300)


        # ====================== MATRICES ====================== #

        view = make_view_matrix(
            cam,
            right,
            up,
            forward
        )

        focal_pixels = FOV * zoom

        projection = make_projection_matrix(
            focal_pixels,
            WIDTH,
            HEIGHT,
            NEAR,
            FAR
        )

        # OpenGL expects column-major matrices
        program["view"].write(view.T.tobytes())
        program["projection"].write(projection.T.tobytes())

        # Pass the real camera position to the shader for normal flipping
        program["camera_pos"].write(cam.astype(np.float32).tobytes())

        # ====================== SHADOW PASS ====================== #

        # === SHADOW MAPPING === #
        shadow_fbo.use()
        ctx.viewport = (0, 0, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE)
        ctx.clear(depth=1.0)
        for batch in batches:
            batch["shadow_vao"].render(mode=moderngl.TRIANGLES)
        # === SHADOW MAPPING === #

        # ====================== RENDER ====================== #

        ctx.screen.use()
        ctx.viewport = (0, 0, WIDTH, HEIGHT)
        ctx.clear(
            BG_COLOR[0],
            BG_COLOR[1],
            BG_COLOR[2],
            1.0,
            depth=1.0
        )

        # === SHADOW MAPPING === #
        # Bind the shadow map to unit 2 for the main fragment shader.
        shadow_tex.use(location=2)
        # === SHADOW MAPPING === #

        # === DFAO === #
        # Distance field stays on unit 3 for the main fragment shader.
        sdf_tex.use(location=3)
        # === DFAO === #

        for batch in batches:
            texture = batch["texture"]
            if texture is not None:
                texture.use(location=0)
                program["use_texture"].value = 1
            else:
                program["use_texture"].value = 0

            batch["vao"].render(mode=moderngl.TRIANGLES)


        # ====================== WINDOW INFO ====================== #

        now = time.perf_counter()
        dt = now - last_time
        last_time = now
        frame_times.append(dt)

        if now - last_caption_time > 0.5:
            total_time = sum(frame_times)
            avg_fps = len(frame_times) / total_time if total_time > 0 else 0.0

            pygame.display.set_caption(
                f"ModernGL 3D Engine | "
                f"FPS: {clock.get_fps():.0f} | "
                f"Average FPS: {avg_fps:.0f} | "
                f"Yaw (Degrees): {((yaw * 180/np.pi + 180.0) % 360 - 180.0):.2f} | "
                f"Pitch (Degrees): {(pitch*180/np.pi):.2f} | "
                f"Cam: ({camerax:.2f}, {cameray:.2f}, {cameraz:.2f}) | "
                f"Zoom: {zoom:.1f} | "
                f"Size: {WIDTH}x{HEIGHT}"
            )
            last_caption_time = now

        pygame.display.flip()




if __name__ == "__main__":
    main()