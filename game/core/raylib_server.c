/**
 * @brief Headless raylib render server.
 *
 * All integers are little-endian int32, floats are IEEE-754 float32.
 *
 * stdin - init:
 *   [6 x int32]      render_width, render_height, map_width,
 *                    map_height, map_layers, is_arena_mode
 *   [w*h*l x int32]  map tiles, only when map_width/height/layers > 0.
 *                    tile 0 = empty; tile N renders wall texture (N-1),
 *                    clamped to 0..8
 *   [5 x float32]    camera x, y, z, pitch (degrees), yaw (degrees)
 *   [int32]          num_enemies (clamped to MAX_ENEMIES), then per
 *                    enemy: [float32 x, float32 z, int32 type, int32
 *                    state] (state is ignored: forced to 1/active)
 *   [int32]          num_static_sprites (clamped to MAX_SPRITES), then
 *                    per sprite: [float32 x, float32 z, int32 type]
 *   [int32]          num_spawn_points (clamped to 64), then per point:
 *                    [float32 x, float32 z]
 *
 * stdin - input stream (after init, read by a dedicated thread):
 *   Repeated raw InputPacket structs, sizeof(InputPacket) bytes each
 *   (all fields are 4 bytes, no padding). On EOF or any short read the
 *   process exits.
 *
 * stdout - frames - one per rendered frame:
 *   [int32 msg_type=0] [int32 dataSize = w*h*4] [dataSize bytes RGBA8]
 *   Rows are top-to-bottom; the image is already vertically flipped
 *   for direct blitting on the host side.
 *
 * stdout - events (interspersed between frames):
 *   [int32 msg_type=1] [int32 event_id] [int32 event_value]
 *
 * Event ids (event_value meaning):
 *   1   item picked up           value = sprite type
 *   10  player damaged           value = damage dealt (int)
 *   11  enemy killed             value = enemy type
 *   12  enemy projectile hit     value = incoming world angle, degrees
 *   20  player fired             value = weapon index (weapons[] slot)
 *   30  arena round started      value = round number
 *   31  arena intermission       value = countdown seconds (10)
 *
 * stderr - raylib trace log (LOG_ALL) via CustomLog.
 *
 * Input thread: input_listener() reads InputPackets from stdin and
 * publishes them behind input_mutex. mouse_dx/mouse_dy are
 * accumulated on the server and reset by the main thread each frame;
 * all other fields are overwritten.
 *
 * -------------------------------------------------------------------
 * ARENA MODES (init header field is_arena_mode)
 * -------------------------------------------------------------------
 *   0  voxel map (dynamic_map): cube walls + floor tiles
 *   1  voxel map + arena rounds: wave spawning, weather, day/night
 *   2  3D world model (construction-school.glb)
 *   3  3D world model (minecraft-city.glb)
 *
 * -------------------------------------------------------------------
 * UNITS
 * -------------------------------------------------------------------
 * World: 1 voxel tile = 2.0 units, y is up.
 * Angles: camera pitch/yaw, weapon pose angles (wp_*, stance angles)
 * and mouse deltas are DEGREES; internal math uses radians
 * (DEG2RAD at the boundary).
 */

#include "rb_server/types.h"
#include "rb_server/render_utils.c"
#include "rb_server/ipc.c"
#include "rb_server/world_collision.c"
#include "rb_server/enemy_arena.c"
#include "rb_server/weapon_m1911.c"
#include "rb_server/sayori_ik.c"

/**
 * @brief Entry point: reads the init header from stdin, builds the scene, and runs the render loop until stdin closes.
 *
 * Per-frame pipeline: main scene -> `target` FBO -> post-processing
 * (lighting.fs) -> `final_target` FBO -> RGBA8 frame to stdout (events
 * interspersed). The final frame is also drawn to the off-screen debug
 * window (the window itself stays hidden).
 *
 * @param[in] argc, argv  Unused.
 * @return 0 on clean shutdown (stdin closed by the host).
 * @note If the init header is missing or short (EOF before 6 ints),
 *       the server still starts, with defaults: 800x600, no map,
 *       arena mode 0.
 * @note All assets (textures, models, shaders) load from paths relative
 *       to the process working directory, i.e. the game root.
 */
int main(int argc, char *argv[]) {
#ifdef _WIN32
  _setmode(_fileno(stdout), _O_BINARY);
  _setmode(_fileno(stdin), _O_BINARY);
#endif

  int render_width = 800;
  int render_height = 600;

  int init_header[6];
  size_t header_read = fread(init_header, sizeof(int), 6, stdin);

  if (header_read == 6) {
    render_width = init_header[0];
    render_height = init_header[1];
    map_width = init_header[2];
    map_height = init_header[3];
    map_layers = init_header[4];
    is_arena_mode = init_header[5];

    if (map_width > 0 && map_height > 0 && map_layers > 0) {
      int total_tiles = map_width * map_height * map_layers;
      dynamic_map = (int *)malloc(total_tiles * sizeof(int));
      if (dynamic_map != NULL) {
        size_t items_read = 0;
        while (items_read < (size_t)total_tiles) {
          size_t r = fread(dynamic_map + items_read, sizeof(int),
                           total_tiles - items_read, stdin);
          if (r <= 0)
            break;
          items_read += r;
        }
      }
    }

    float start_cam[5];
    fread(start_cam, sizeof(float), 5, stdin);
    current_cam.x = start_cam[0];
    current_cam.y = start_cam[1];
    current_cam.z = start_cam[2];
    current_cam.pitch = start_cam[3];
    current_cam.yaw = start_cam[4];

    fread(&num_enemies, sizeof(int), 1, stdin);
    if (num_enemies > MAX_ENEMIES)
      num_enemies = MAX_ENEMIES;
    fread(&num_static_sprites, sizeof(int), 1, stdin);
    if (num_static_sprites > MAX_SPRITES)
      num_static_sprites = MAX_SPRITES;
    fread(&num_spawn_points, sizeof(int), 1, stdin);

    for (int i = 0; i < num_enemies; i++) {
      fread(&enemies[i].x, sizeof(float), 1, stdin);
      fread(&enemies[i].z, sizeof(float), 1, stdin);
      fread(&enemies[i].type, sizeof(int), 1, stdin);
      fread(&enemies[i].state, sizeof(int), 1, stdin);
      enemies[i].state = 1;
      enemies[i].hp = 100.0f;
      enemies[i].max_hp = 100.0f;
      enemies[i].y = 2.0f;
      enemies[i].move_timer = 0.0f;
      enemies[i].anim_frame = 0;
      enemies[i].burst_count = 0;
      enemies[i].reload_timer = 0.0f;
      enemies[i].dodge_timer = 0.0f;
      enemies[i].timer = (float)(rand() % 100) / 100.0f;

      if (enemies[i].type == 1 || enemies[i].type == 9) { // yuritler
        enemies[i].hp = 150.0f;
        enemies[i].max_hp = 150.0f;
        enemies[i].move_speed = 1.8f;
        enemies[i].damage = 5.0f;
        enemies[i].attack_range = 20.0f;
      } else if (enemies[i].type == 2) { // elite enemies
        enemies[i].move_speed = 1.5f;
        enemies[i].damage = 4.0f;
        enemies[i].attack_range = 16.0f;
      } else if (enemies[i].type == 3) { // sniper
        enemies[i].move_speed = 3.0f;
        enemies[i].damage = 20.0f;
        enemies[i].attack_range = 28.0f;
      } else { // standard enemy
        enemies[i].move_speed = 1.5f;
        enemies[i].damage = 10.0f;
        enemies[i].attack_range = 15.0f;
      }
    }

    for (int i = 0; i < num_static_sprites; i++) {
      fread(&static_sprites[i].x, sizeof(float), 1, stdin);
      fread(&static_sprites[i].z, sizeof(float), 1, stdin);
      fread(&static_sprites[i].type, sizeof(int), 1, stdin);
      static_sprites[i].state = 0;
      static_sprites[i].y = 0.0f;
    }

    if (num_spawn_points > 64)
      num_spawn_points = 64;
    for (int i = 0; i < num_spawn_points; i++) {
      fread(&spawn_points[i].x, sizeof(float), 1, stdin);
      fread(&spawn_points[i].z, sizeof(float), 1, stdin);
    }
  }

  SetTraceLogCallback(CustomLog);
  SetTraceLogLevel(LOG_ALL);

  SetConfigFlags(FLAG_WINDOW_HIDDEN);
  InitWindow(render_width, render_height, "Raylib Server");
  SetTargetFPS(60);

  Texture2D wall_textures[9];
  wall_textures[0] = LoadFlippedTexture("game/pics/walls/eagle.png");
  wall_textures[1] = LoadFlippedTexture("game/pics/walls/redbrick.png");
  wall_textures[2] = LoadFlippedTexture("game/pics/walls/purplestone.png");
  wall_textures[3] = LoadFlippedTexture("game/pics/walls/greystone.png");
  wall_textures[4] = LoadFlippedTexture("game/pics/walls/bluestone.png");
  wall_textures[5] = LoadFlippedTexture("game/pics/walls/mossy.png");
  wall_textures[6] = LoadFlippedTexture("game/pics/walls/wood.png");
  wall_textures[7] = LoadFlippedTexture("game/pics/walls/colorstone.png");
  wall_textures[8] = LoadFlippedTexture("game/pics/walls/cement.png");

  Texture2D floor_tex = LoadFlippedTexture("game/pics/walls/colorstone.png");

  Texture2D sprite_tex[16];
  sprite_tex[0] = LoadTexture("game/pics/items/barrel.png");
  sprite_tex[1] = LoadTexture("game/pics/items/pillar.png");
  sprite_tex[2] = LoadTexture("game/pics/items/greenlight.png");
  sprite_tex[3] = LoadTexture("game/pics/items/pillar_destroyed.png");
  sprite_tex[4] = LoadTexture("game/pics/enemies/guard.png");
  sprite_tex[5] = LoadTexture("game/pics/enemies/guard_d.png");
  sprite_tex[6] = LoadTexture("game/pics/items/bullet.png");
  sprite_tex[7] = LoadTexture("game/pics/items/medkit.png");
  sprite_tex[8] = LoadTexture("game/pics/items/cookie.png");
  sprite_tex[9] = LoadTexture("game/pics/enemies/yuritler.png");
  sprite_tex[10] = LoadTexture("game/pics/enemies/yuritler_d.png");
  sprite_tex[11] = LoadTexture("game/pics/items/coins.png");
  sprite_tex[12] = LoadTexture("game/pics/items/coins.png");
  sprite_tex[13] = LoadTexture("game/pics/items/random_gun_i.png");
  sprite_tex[14] = LoadTexture("game/pics/items/bullet_red.png");
  sprite_tex[15] = LoadTexture("game/pics/items/minigun.png");

  Model guyModel = LoadModel("game/models/monika_walk.glb");
  
  Model weaponModels[4];
  const char *weapon_model_paths[4] = {
      "game/models/crimson.glb",
      "game/models/m1911.glb",
      "game/models/shotgun.glb",
      "game/models/minigun.glb"
  };
  for (int i = 0; i < 4; i++) {
      if (FileExists(weapon_model_paths[i])) {
          weaponModels[i] = LoadModel(weapon_model_paths[i]);
      } else {
          weaponModels[i] = LoadModel("game/models/hk_usp.glb");
      }
  }

  ModelAnimation m1911_anim = {0};
  bool has_m1911_anim = false;
  int m1911_b_slide = 1, m1911_b_hammer = 2, m1911_b_trigger = 3;
  int m1911_b_magazine = 4, m1911_b_grip_safety = 5, m1911_b_barrel = 6;
  int m1911_b_slide_stop = 7, m1911_b_thumb_safety = 8;
  if (weaponModels[1].skeleton.boneCount >= 6) {
      for (int b = 0; b < weaponModels[1].skeleton.boneCount; b++) {
          const char *bn = weaponModels[1].skeleton.bones[b].name;
          if (strcmp(bn, "bone_slide") == 0) m1911_b_slide = b;
          else if (strcmp(bn, "bone_hammer") == 0) m1911_b_hammer = b;
          else if (strcmp(bn, "bone_trigger") == 0) m1911_b_trigger = b;
          else if (strcmp(bn, "bone_magazine") == 0) m1911_b_magazine = b;
          else if (strcmp(bn, "bone_grip_safety") == 0) m1911_b_grip_safety = b;
          else if (strcmp(bn, "bone_barrel") == 0) m1911_b_barrel = b;
          else if (strcmp(bn, "bone_slide_stop") == 0) m1911_b_slide_stop = b;
          else if (strcmp(bn, "bone_thumb_safety") == 0) m1911_b_thumb_safety = b;
      }
      m1911_anim.boneCount = weaponModels[1].skeleton.boneCount;
      m1911_anim.keyframeCount = 1;
      m1911_anim.keyframePoses = (ModelAnimPose *)malloc(sizeof(ModelAnimPose));
      if (m1911_anim.keyframePoses != NULL) {
          m1911_anim.keyframePoses[0] = (Transform *)malloc(m1911_anim.boneCount * sizeof(Transform));
          for (int b = 0; b < (int)m1911_anim.boneCount; b++) {
              m1911_anim.keyframePoses[0][b] = weaponModels[1].skeleton.bindPose[b];
          }
          if (m1911_b_hammer < m1911_anim.boneCount) {
              m1911_anim.keyframePoses[0][m1911_b_hammer].rotation =
                  QuaternionFromAxisAngle((Vector3){1, 0, 0}, 48.0f * DEG2RAD);
          }
          if (m1911_b_grip_safety < m1911_anim.boneCount) {
              m1911_anim.keyframePoses[0][m1911_b_grip_safety].rotation =
                  QuaternionFromAxisAngle((Vector3){1, 0, 0}, 5.0f * DEG2RAD);
          }
          UpdateModelAnimation(weaponModels[1], m1911_anim, 0);
          has_m1911_anim = true;
      }
  }

  int guyAnimsCount = 0;
  ModelAnimation *guyAnims =
      LoadModelAnimations("game/models/monika_walk.glb", &guyAnimsCount);

  Mesh cubeMesh = GenMeshCube(2.0f, 2.0f, 2.0f);
  Model cubeModel = LoadModelFromMesh(cubeMesh);

  Mesh floorMesh = GenMeshCube(2.0f, 1.0f, 2.0f);
  Model floorModel = LoadModelFromMesh(floorMesh);

  RenderTexture2D target = LoadSceneTargetWithDepth(render_width, render_height);
  RenderTexture2D final_target = LoadRenderTexture(render_width, render_height);

  int bloom_w = (render_width / 4 > 16) ? (render_width / 4) : 16;
  int bloom_h = (render_height / 4 > 16) ? (render_height / 4) : 16;
  RenderTexture2D bloom_a = LoadRenderTexture(bloom_w, bloom_h);
  RenderTexture2D bloom_b = LoadRenderTexture(bloom_w, bloom_h);
  SetTextureFilter(bloom_a.texture, TEXTURE_FILTER_BILINEAR);
  SetTextureWrap(bloom_a.texture, TEXTURE_WRAP_CLAMP);
  SetTextureFilter(bloom_b.texture, TEXTURE_FILTER_BILINEAR);
  SetTextureWrap(bloom_b.texture, TEXTURE_WRAP_CLAMP);

  int ssao_w = (render_width / 2 > 32) ? (render_width / 2) : 32;
  int ssao_h = (render_height / 2 > 32) ? (render_height / 2) : 32;
  RenderTexture2D ssao_a = LoadRenderTexture(ssao_w, ssao_h);
  RenderTexture2D ssao_b = LoadRenderTexture(ssao_w, ssao_h);
  SetTextureFilter(ssao_a.texture, TEXTURE_FILTER_BILINEAR);
  SetTextureWrap(ssao_a.texture, TEXTURE_WRAP_CLAMP);
  SetTextureFilter(ssao_b.texture, TEXTURE_FILTER_BILINEAR);
  SetTextureWrap(ssao_b.texture, TEXTURE_WRAP_CLAMP);

  Shader bloom_shader = LoadShader(0, "game/core/bloom_pass.fs");
  int bloom_mode_loc  = GetShaderLocation(bloom_shader, "u_mode");
  int bloom_texel_loc = GetShaderLocation(bloom_shader, "u_texel_size");

  Shader ssao_shader = LoadShader(0, "game/core/ssao_pass.fs");
  int ssao_depth_loc  = GetShaderLocation(ssao_shader, "u_depth_tex");
  int ssao_mode_loc   = GetShaderLocation(ssao_shader, "u_mode");
  int ssao_texel_loc  = GetShaderLocation(ssao_shader, "u_texel_size");
  int ssao_near_loc   = GetShaderLocation(ssao_shader, "u_near");
  int ssao_far_loc    = GetShaderLocation(ssao_shader, "u_far");
  int ssao_tanfov_loc = GetShaderLocation(ssao_shader, "u_tan_half_fov");
  int ssao_aspect_loc = GetShaderLocation(ssao_shader, "u_aspect");

  Texture2D smoke_puff_tex = CreateProceduralSmokeTexture();
  Mesh casing_mesh = GenMeshCylinder(0.0044f, 0.020f, 8);
  Material casing_mat = LoadMaterialDefault();
  casing_mat.maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 228, 188, 92, 255 };

  Mesh mag_mesh = GenMeshCube(0.0155f, 0.104f, 0.034f);
  Mesh mag_base_mesh = GenMeshCube(0.0175f, 0.009f, 0.039f);
  Material mag_mat = LoadMaterialDefault();
  mag_mat.maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 52, 56, 64, 255 };

  Shader lighting_shader = LoadShader(0, "game/core/lighting.fs");
  int bloom_tex_loc    = GetShaderLocation(lighting_shader, "u_bloom_tex");
  int ssao_tex_loc     = GetShaderLocation(lighting_shader, "u_ssao_tex");
  int ssao_enabled_loc = GetShaderLocation(lighting_shader, "u_ssao_enabled");
  int tod_loc = GetShaderLocation(lighting_shader, "time_of_day");
  int lq_loc = GetShaderLocation(lighting_shader, "lighting_quality");
  int sh_loc = GetShaderLocation(lighting_shader, "shadows_enabled");
  
  int time_loc = GetShaderLocation(lighting_shader, "u_time");
  int bloom_loc = GetShaderLocation(lighting_shader, "u_bloom");
  int clouds_loc = GetShaderLocation(lighting_shader, "u_clouds");
  int weather_loc = GetShaderLocation(lighting_shader, "u_rain_intensity");
  int yaw_loc = GetShaderLocation(lighting_shader, "u_yaw");
  int pitch_loc = GetShaderLocation(lighting_shader, "u_pitch");
  int roll_loc = GetShaderLocation(lighting_shader, "u_roll");
  int aspect_loc = GetShaderLocation(lighting_shader, "u_aspect");
  int cam_pos_loc = GetShaderLocation(lighting_shader, "u_cam_pos");
  int fov_loc = GetShaderLocation(lighting_shader, "u_fovy");
  int flash_loc = GetShaderLocation(lighting_shader, "u_flash_intensity");
  int fl_loc = GetShaderLocation(lighting_shader, "u_flashlight_active");
  int fl_offset_loc = GetShaderLocation(lighting_shader, "u_flashlight_offset");
  int mb_strength_loc = GetShaderLocation(lighting_shader, "u_motion_blur_strength");
  int cam_vel_loc = GetShaderLocation(lighting_shader, "u_cam_velocity");

  Shader cel_shader = LoadShader("game/core/cel_model.vs", "game/core/cel_model.fs");
  int cel_light_dir_loc   = GetShaderLocation(cel_shader, "u_light_dir");
  int cel_light_col_loc   = GetShaderLocation(cel_shader, "u_light_color");
  int cel_amb_col_loc     = GetShaderLocation(cel_shader, "u_ambient_color");
  int cel_gnd_amb_loc     = GetShaderLocation(cel_shader, "u_ground_ambient");
  int cel_view_pos_loc    = GetShaderLocation(cel_shader, "u_view_pos");
  int cel_rim_pow_loc     = GetShaderLocation(cel_shader, "u_rim_power");
  int cel_rim_col_loc     = GetShaderLocation(cel_shader, "u_rim_color");
  int cel_metal_gloss_loc = GetShaderLocation(cel_shader, "u_metal_gloss");
  int cel_fl_active_loc   = GetShaderLocation(cel_shader, "u_flashlight_active");
  int cel_fl_pos_loc      = GetShaderLocation(cel_shader, "u_flashlight_pos");
  int cel_fl_dir_loc      = GetShaderLocation(cel_shader, "u_flashlight_dir");
  int cel_fl_col_loc      = GetShaderLocation(cel_shader, "u_flashlight_color");
  int cel_muz_int_loc     = GetShaderLocation(cel_shader, "u_muzzle_flash_intensity");
  int cel_muz_pos_loc     = GetShaderLocation(cel_shader, "u_muzzle_flash_pos");
  int cel_muz_col_loc     = GetShaderLocation(cel_shader, "u_muzzle_flash_color");
  int cel_fog_col_loc     = GetShaderLocation(cel_shader, "u_fog_color");
  int cel_fog_sun_loc     = GetShaderLocation(cel_shader, "u_fog_sun_color");
  int cel_fog_den_loc     = GetShaderLocation(cel_shader, "u_fog_density");
  int cel_sh_map_loc      = GetShaderLocation(cel_shader, "u_shadow_map");
  int cel_light_vp_loc    = GetShaderLocation(cel_shader, "u_light_vp");
  int cel_sh_en_loc       = GetShaderLocation(cel_shader, "u_shadows_enabled");
  int cel_sh_soft_loc     = GetShaderLocation(cel_shader, "u_soft_shadows");
  int cel_sh_texel_loc    = GetShaderLocation(cel_shader, "u_shadow_texel_size");

  Shader dyn_light_shader = LoadShader("game/core/dynamic_lighting.vs", "game/core/dynamic_lighting.fs");
  int dyn_view_pos_loc  = GetShaderLocation(dyn_light_shader, "u_view_pos");
  int dyn_sun_dir_loc   = GetShaderLocation(dyn_light_shader, "u_sun_dir");
  int dyn_sun_col_loc   = GetShaderLocation(dyn_light_shader, "u_sun_color");
  int dyn_amb_col_loc   = GetShaderLocation(dyn_light_shader, "u_ambient_color");
  int dyn_gnd_amb_loc   = GetShaderLocation(dyn_light_shader, "u_ground_ambient");
  int dyn_fl_active_loc = GetShaderLocation(dyn_light_shader, "u_flashlight_active");
  int dyn_fl_pos_loc    = GetShaderLocation(dyn_light_shader, "u_flashlight_pos");
  int dyn_fl_dir_loc    = GetShaderLocation(dyn_light_shader, "u_flashlight_dir");
  int dyn_fl_col_loc    = GetShaderLocation(dyn_light_shader, "u_flashlight_color");
  int dyn_muz_int_loc   = GetShaderLocation(dyn_light_shader, "u_muzzle_flash_intensity");
  int dyn_muz_pos_loc   = GetShaderLocation(dyn_light_shader, "u_muzzle_flash_pos");
  int dyn_muz_col_loc   = GetShaderLocation(dyn_light_shader, "u_muzzle_flash_color");
  int dyn_flat_norm_loc = GetShaderLocation(dyn_light_shader, "u_use_flat_normals");
  int dyn_fog_col_loc   = GetShaderLocation(dyn_light_shader, "u_fog_color");
  int dyn_fog_sun_loc   = GetShaderLocation(dyn_light_shader, "u_fog_sun_color");
  int dyn_fog_den_loc   = GetShaderLocation(dyn_light_shader, "u_fog_density");
  int dyn_rain_loc      = GetShaderLocation(dyn_light_shader, "u_rain_intensity");
  int dyn_sh_map_loc    = GetShaderLocation(dyn_light_shader, "u_shadow_map");
  int dyn_light_vp_loc  = GetShaderLocation(dyn_light_shader, "u_light_vp");
  int dyn_sh_en_loc     = GetShaderLocation(dyn_light_shader, "u_shadows_enabled");
  int dyn_sh_soft_loc   = GetShaderLocation(dyn_light_shader, "u_soft_shadows");
  int dyn_sh_texel_loc  = GetShaderLocation(dyn_light_shader, "u_shadow_texel_size");

  const int SHADOW_MAP_RES = 1536;
  RenderTexture2D shadow_map = LoadShadowMapFBO(SHADOW_MAP_RES, SHADOW_MAP_RES);
  Shader shadow_depth_shader = LoadShader("game/core/shadow_depth.vs", "game/core/shadow_depth.fs");
  Material shadow_mat = LoadMaterialDefault();
  shadow_mat.shader = shadow_depth_shader;
  casing_mat.shader = dyn_light_shader;
  mag_mat.shader = dyn_light_shader;

  for (int m = 0; m < guyModel.materialCount; m++) {
    Texture2D *tex = &guyModel.materials[m].maps[MATERIAL_MAP_DIFFUSE].texture;
    if (tex->id > 1) {
      GenTextureMipmaps(tex);
      SetTextureFilter(*tex, TEXTURE_FILTER_ANISOTROPIC_8X);
    }
  }

  Model world3DModel = {0};
  bool has_world3d_model = false;
  BoundingBox *world3d_mesh_boxes = NULL;

  const char *model_path = NULL;
  float grid_cell_size = 2.0f;

  if (is_arena_mode == 3) {
    if (FileExists("game/models/minecraft-city.glb")) {
      model_path = "game/models/minecraft-city.glb";
    }
    grid_cell_size = 4.0f;
  } else if (is_arena_mode == 2) {
    if (FileExists("game/models/construction-school.glb")) {
      model_path = "game/models/construction-school.glb";
    }
    grid_cell_size = 2.0f;
  }

  if (model_path != NULL) {
    world3DModel = LoadModel(model_path);
    has_world3d_model = true;
    InitWorldGrid(world3DModel, grid_cell_size);
    world3d_mesh_boxes = (BoundingBox *)malloc(world3DModel.meshCount * sizeof(BoundingBox));
    for (int m = 0; m < world3DModel.meshCount; m++) {
      world3d_mesh_boxes[m] = GetMeshBoundingBox(world3DModel.meshes[m]);
    }
    for (int m = 0; m < world3DModel.materialCount; m++) {
      Texture2D *tex = &world3DModel.materials[m].maps[MATERIAL_MAP_DIFFUSE].texture;
      if (tex->id > 1) {
        GenTextureMipmaps(tex);
        SetTextureFilter(*tex, TEXTURE_FILTER_ANISOTROPIC_8X);
      }
    }
  }

  Model sayoriModel = {0};
  bool has_sayori_model = false;
  ModelAnimation sayori_anim = {0};
  int s_hip_l = -1, s_knee_l = -1, s_ankle_l = -1, s_toe_l = -1;
  int s_hip_r = -1, s_knee_r = -1, s_ankle_r = -1, s_toe_r = -1;
  int s_arm_l = -1, s_arm_r = -1;
  int s_lower_body = -1, s_upper_body = -1, s_upper_body2 = -1, s_neck = -1, s_head = -1;
  SayoriArmChainIdx s_chain_l = { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
  SayoriHandFingers s_fingers_l = { { -1, -1, -1 }, { -1, -1, -1 }, { -1, -1, -1 }, { -1, -1, -1 }, { -1, -1, -1 } };
  SayoriHandFingers s_fingers_r = { { -1, -1, -1 }, { -1, -1, -1 }, { -1, -1, -1 }, { -1, -1, -1 }, { -1, -1, -1 } };
  SayoriArmChainIdx s_chain_r = { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
  int s_skirt_bones[11][10];
  for (int c = 0; c < 11; c++) {
    for (int l = 0; l < 10; l++) s_skirt_bones[c][l] = -1;
  }
  static Vector3 skirt_particles_pos[11][10];
  static Vector3 skirt_particles_prev[11][10];
  static float skirt_vert_len[11][10];
  static float skirt_horiz_len[11][10];
  static bool skirt_cloth_inited = false;

  if (FileExists("game/models/sayori.glb")) {
    sayoriModel = LoadModel("game/models/sayori.glb");
    has_sayori_model = true;
    for (int m = 0; m < sayoriModel.materialCount; m++) {
      Texture2D *tex = &sayoriModel.materials[m].maps[MATERIAL_MAP_DIFFUSE].texture;
      if (tex->id > 1) {
        GenTextureMipmaps(tex);
        SetTextureFilter(*tex, TEXTURE_FILTER_ANISOTROPIC_8X);
      }
    }

    for (int b = 0; b < sayoriModel.skeleton.boneCount; b++) {
      const char *bname = sayoriModel.skeleton.bones[b].name;
      if (strcmp(bname, "LegD_L") == 0) s_hip_l = b;
      else if (strcmp(bname, "KneeD_L") == 0) s_knee_l = b;
      else if (strcmp(bname, "AnkleD_L") == 0) s_ankle_l = b;
      else if (strcmp(bname, "LegTipEX_L") == 0) s_toe_l = b;
      else if (strcmp(bname, "LegD_R") == 0) s_hip_r = b;
      else if (strcmp(bname, "KneeD_R") == 0) s_knee_r = b;
      else if (strcmp(bname, "AnkleD_R") == 0) s_ankle_r = b;
      else if (strcmp(bname, "LegTipEX_R") == 0) s_toe_r = b;
      else if (strcmp(bname, "Shoulder_L") == 0) s_chain_l.sh = b;
      else if (strcmp(bname, "ShoulderC_L") == 0) s_chain_l.sh_c = b;
      else if (strcmp(bname, "Arm_L") == 0) { s_arm_l = b; s_chain_l.arm = b; }
      else if (strcmp(bname, "ArmTwist1_L") == 0) s_chain_l.arm_tw1 = b;
      else if (strcmp(bname, "ArmTwist_L") == 0) s_chain_l.arm_tw = b;
      else if (strcmp(bname, "ArmTwist3_L") == 0) s_chain_l.arm_tw3 = b;
      else if (strcmp(bname, "Elbow_L") == 0) s_chain_l.elbow = b;
      else if (strcmp(bname, "HandTwist1_L") == 0) s_chain_l.hand_tw1 = b;
      else if (strcmp(bname, "HandTwist2_L") == 0) s_chain_l.hand_tw2 = b;
      else if (strcmp(bname, "HandTwist_L") == 0) s_chain_l.hand_tw = b;
      else if (strcmp(bname, "HandTwist3_L") == 0) s_chain_l.hand_tw3 = b;
      else if (strcmp(bname, "Wrist_L") == 0) s_chain_l.wrist = b;
      else if (strcmp(bname, "Shoulder_R") == 0) s_chain_r.sh = b;
      else if (strcmp(bname, "ShoulderC_R") == 0) s_chain_r.sh_c = b;
      else if (strcmp(bname, "Arm_R") == 0) { s_arm_r = b; s_chain_r.arm = b; }
      else if (strcmp(bname, "ArmTwist1_R") == 0) s_chain_r.arm_tw1 = b;
      else if (strcmp(bname, "ArmTwist_R") == 0) s_chain_r.arm_tw = b;
      else if (strcmp(bname, "ArmTwist3_R") == 0) s_chain_r.arm_tw3 = b;
      else if (strcmp(bname, "Elbow_R") == 0) s_chain_r.elbow = b;
      else if (strcmp(bname, "HandTwist1_R") == 0) s_chain_r.hand_tw1 = b;
      else if (strcmp(bname, "HandTwist2_R") == 0) s_chain_r.hand_tw2 = b;
      else if (strcmp(bname, "HandTwist_R") == 0) s_chain_r.hand_tw = b;
      else if (strcmp(bname, "HandTwist3_R") == 0) s_chain_r.hand_tw3 = b;
      else if (strcmp(bname, "Wrist_R") == 0) s_chain_r.wrist = b;
      else if (strcmp(bname, "Thumb0_L") == 0) s_fingers_l.thumb[0] = b;
      else if (strcmp(bname, "Thumb1_L") == 0) s_fingers_l.thumb[1] = b;
      else if (strcmp(bname, "Thumb2_L") == 0) s_fingers_l.thumb[2] = b;
      else if (strcmp(bname, "IndexFinger1_L") == 0) s_fingers_l.index[0] = b;
      else if (strcmp(bname, "IndexFinger2_L") == 0) s_fingers_l.index[1] = b;
      else if (strcmp(bname, "IndexFinger3_L") == 0) s_fingers_l.index[2] = b;
      else if (strcmp(bname, "MiddleFinger1_L") == 0) s_fingers_l.middle[0] = b;
      else if (strcmp(bname, "MiddleFinger2_L") == 0) s_fingers_l.middle[1] = b;
      else if (strcmp(bname, "MiddleFinger3_L") == 0) s_fingers_l.middle[2] = b;
      else if (strcmp(bname, "RingFinger1_L") == 0) s_fingers_l.ring[0] = b;
      else if (strcmp(bname, "RingFinger2_L") == 0) s_fingers_l.ring[1] = b;
      else if (strcmp(bname, "RingFinger3_L") == 0) s_fingers_l.ring[2] = b;
      else if (strcmp(bname, "LittleFinger1_L") == 0) s_fingers_l.little[0] = b;
      else if (strcmp(bname, "LittleFinger2_L") == 0) s_fingers_l.little[1] = b;
      else if (strcmp(bname, "LittleFinger3_L") == 0) s_fingers_l.little[2] = b;

      else if (strcmp(bname, "Thumb0_R") == 0) s_fingers_r.thumb[0] = b;
      else if (strcmp(bname, "Thumb1_R") == 0) s_fingers_r.thumb[1] = b;
      else if (strcmp(bname, "Thumb2_R") == 0) s_fingers_r.thumb[2] = b;
      else if (strcmp(bname, "IndexFinger1_R") == 0) s_fingers_r.index[0] = b;
      else if (strcmp(bname, "IndexFinger2_R") == 0) s_fingers_r.index[1] = b;
      else if (strcmp(bname, "IndexFinger3_R") == 0) s_fingers_r.index[2] = b;
      else if (strcmp(bname, "MiddleFinger1_R") == 0) s_fingers_r.middle[0] = b;
      else if (strcmp(bname, "MiddleFinger2_R") == 0) s_fingers_r.middle[1] = b;
      else if (strcmp(bname, "MiddleFinger3_R") == 0) s_fingers_r.middle[2] = b;
      else if (strcmp(bname, "RingFinger1_R") == 0) s_fingers_r.ring[0] = b;
      else if (strcmp(bname, "RingFinger2_R") == 0) s_fingers_r.ring[1] = b;
      else if (strcmp(bname, "RingFinger3_R") == 0) s_fingers_r.ring[2] = b;
      else if (strcmp(bname, "LittleFinger1_R") == 0) s_fingers_r.little[0] = b;
      else if (strcmp(bname, "LittleFinger2_R") == 0) s_fingers_r.little[1] = b;
      else if (strcmp(bname, "LittleFinger3_R") == 0) s_fingers_r.little[2] = b;
      else if (strcmp(bname, "LowerBody") == 0) s_lower_body = b;
      else if (strcmp(bname, "UpperBody") == 0) s_upper_body = b;
      else if (strcmp(bname, "UpperBody2") == 0) s_upper_body2 = b;
      else if (strcmp(bname, "Neck") == 0) s_neck = b;
      else if (strcmp(bname, "Head") == 0) s_head = b;
      else if (strncmp(bname, "Skirt_", 6) == 0) {
        int link = 0, col = 0;
        if (sscanf(bname, "Skirt_%d_%d", &link, &col) == 2) {
          if (link >= 0 && link < 10 && col >= 0 && col < 11) {
            s_skirt_bones[col][link] = b;
          }
        }
      }
    }

    sayori_anim.boneCount = sayoriModel.skeleton.boneCount;
    sayori_anim.keyframeCount = 1;
    sayori_anim.keyframePoses = (ModelAnimPose *)malloc(sizeof(ModelAnimPose));
    if (sayori_anim.keyframePoses != NULL) {
      sayori_anim.keyframePoses[0] = (Transform *)malloc(sayori_anim.boneCount * sizeof(Transform));
      for (int b = 0; b < (int)sayori_anim.boneCount; b++) {
        sayori_anim.keyframePoses[0][b] = sayoriModel.skeleton.bindPose[b];
      }
      if (s_arm_l >= 0) sayori_anim.keyframePoses[0][s_arm_l].rotation = QuaternionMultiply(sayori_anim.keyframePoses[0][s_arm_l].rotation, QuaternionFromAxisAngle((Vector3){0, 0, 1}, -70.0f * DEG2RAD));
      if (s_arm_r >= 0) sayori_anim.keyframePoses[0][s_arm_r].rotation = QuaternionMultiply(sayori_anim.keyframePoses[0][s_arm_r].rotation, QuaternionFromAxisAngle((Vector3){0, 0, 1}, 70.0f * DEG2RAD));
      UpdateModelAnimation(sayoriModel, sayori_anim, 0);
    }

    if (!skirt_cloth_inited) {
      for (int c = 0; c < 11; c++) {
        for (int l = 0; l < 10; l++) {
          int b = s_skirt_bones[c][l];
          if (b >= 0) {
            Vector3 bp = sayoriModel.skeleton.bindPose[b].translation;
            skirt_particles_pos[c][l] = bp;
            skirt_particles_prev[c][l] = bp;
            if (l > 0) {
              int pb = s_skirt_bones[c][l - 1];
              if (pb >= 0) skirt_vert_len[c][l] = Vector3Distance(bp, sayoriModel.skeleton.bindPose[pb].translation);
            } else {
              skirt_vert_len[c][l] = 0.0f;
            }
          }
        }
      }
      for (int l = 0; l < 10; l++) {
        for (int c = 0; c < 11; c++) {
          int c_next = (c + 1) % 11;
          int b1 = s_skirt_bones[c][l];
          int b2 = s_skirt_bones[c_next][l];
          if (b1 >= 0 && b2 >= 0) {
            skirt_horiz_len[c][l] = Vector3Distance(sayoriModel.skeleton.bindPose[b1].translation,
                                                    sayoriModel.skeleton.bindPose[b2].translation);
          }
        }
      }
      skirt_cloth_inited = true;
    }
  }

  for (int i = 0; i < 4; i++) {
    for (int m = 0; m < weaponModels[i].materialCount; m++) {
      Texture2D *tex = &weaponModels[i].materials[m].maps[MATERIAL_MAP_DIFFUSE].texture;
      if (tex->id > 1) {
        GenTextureMipmaps(tex);
        SetTextureFilter(*tex, TEXTURE_FILTER_ANISOTROPIC_8X);
      }
    }
  }

  for (int m = 0; m < cubeModel.materialCount; m++) {
    cubeModel.materials[m].shader = dyn_light_shader;
  }
  for (int m = 0; m < floorModel.materialCount; m++) {
    floorModel.materials[m].shader = dyn_light_shader;
  }
  for (int m = 0; m < guyModel.materialCount; m++) {
    guyModel.materials[m].shader = dyn_light_shader;
  }
  for (int i = 0; i < 4; i++) {
    for (int m = 0; m < weaponModels[i].materialCount; m++) {
      weaponModels[i].materials[m].shader = dyn_light_shader;
    }
  }
  if (has_world3d_model) {
    for (int m = 0; m < world3DModel.materialCount; m++) {
      world3DModel.materials[m].shader = dyn_light_shader;
    }
  }
  if (has_sayori_model) {
    for (int m = 0; m < sayoriModel.materialCount; m++) {
      sayoriModel.materials[m].shader = dyn_light_shader;
    }
  }

  bool enable_cel_shading = false;
  if (enable_cel_shading) {
    for (int m = 0; m < guyModel.materialCount; m++) {
      guyModel.materials[m].shader = cel_shader;
    }
    for (int i = 0; i < 4; i++) {
      for (int m = 0; m < weaponModels[i].materialCount; m++) {
        weaponModels[i].materials[m].shader = cel_shader;
      }
    }
    if (has_world3d_model) {
      for (int m = 0; m < world3DModel.materialCount; m++) {
        world3DModel.materials[m].shader = cel_shader;
      }
    }
    if (has_sayori_model) {
      for (int m = 0; m < sayoriModel.materialCount; m++) {
        sayoriModel.materials[m].shader = cel_shader;
      }
    }
  }

  Camera3D camera = {0};
  camera.up = (Vector3){0.0f, 1.0f, 0.0f};
  camera.fovy = 60.0f;
  camera.projection = CAMERA_PERSPECTIVE;

  pthread_t thread_id;
  pthread_create(&thread_id, NULL, input_listener, NULL);

  float arena_timer = 0.0f;
  int active_enemies = 0;
  float muzzle_flash_timer = 0.0f;
  float ads_lerp = 0.0f;
  float gait_cycle = 0.0f;
  float gait_weight = 0.0f;
  float prev_player_x = current_cam.x;
  float prev_player_z = current_cam.z;
  float pelvis_yaw = current_cam.yaw;
  bool pelvis_yaw_inited = false;

  while (!WindowShouldClose() && !g_server_should_exit) {
    pthread_mutex_lock(&input_mutex);
    float mdx = current_input.mouse_dx;
    float mdy = current_input.mouse_dy;
    int k_w = current_input.w | current_input.up;
    int k_s = current_input.s | current_input.down;
    int k_a = current_input.a | current_input.left;
    int k_d = current_input.d | current_input.right;
    int k_space = current_input.space;
    int k_shift = current_input.shift;
    int k_ctrl = current_input.ctrl;
    int k_shoot = current_input.shoot;
    int is_aiming = current_input.is_aiming;
    int k_inspect = (current_input.flashlight_active & 2) ? 1 : 0;
    int k_lean_left   = (current_input.flashlight_active & 4) ? 1 : 0;
    int k_lean_right  = (current_input.flashlight_active & 8) ? 1 : 0;
    int k_reload      = (current_input.flashlight_active & 16) ? 1 : 0;
    int k_stress_test = (current_input.flashlight_active & 32) ? 1 : 0;

    current_input.mouse_dx = 0.0f;
    current_input.mouse_dy = 0.0f;
    pthread_mutex_unlock(&input_mutex);

    float dt = GetFrameTime();
    if (dt > 0.1f)
      dt = 0.1f;

    if (muzzle_flash_timer > 0.0f)
      muzzle_flash_timer -= dt;

    int cur_wp = current_input.active_weapon;
    if (cur_wp < 0 || cur_wp >= 4) cur_wp = 1;

    ads_lerp = Lerp(ads_lerp, is_aiming ? 1.0f : 0.0f, fminf(1.0f, 13.5f * dt));
    static SpringDamper1D ads_rot_spring = {0};
    ads_rot_spring.target = is_aiming ? 1.0f : 0.0f;
    UpdateSpringDamper(&ads_rot_spring, 240.0f, 26.0f, dt);

    static float shoot_cooldown = 0.0f;
    static float recoil_offset_z = 0.0f;
    static float recoil_pitch = 0.0f;

    static SpringDamper1D lag_yaw = {0};
    static SpringDamper1D lag_pitch = {0};
    static SpringDamper1D lag_roll = {0};
    static SpringDamper1D lag_trans_x = {0};
    static SpringDamper1D lag_trans_y = {0};
    static SpringDamper1D recoil_pitch_spring = {0};
    static SpringDamper1D recoil_z_spring = {0};
    static SpringDamper1D recoil_roll_spring = {0};
    static SpringDamper1D recoil_yaw_spring = {0};
    static SpringDamper1D cam_recoil_pitch_spring = {0};
    static SpringDamper1D reload_cam_roll_spring = {0};
    static SpringDamper1D reload_cam_pitch_spring = {0};
    static SpringDamper1D wall_lift_spring = {0};
    static SpringDamper1D heel_shock_spring = {0};
    static float slide_blowback = 0.0f;
    static float trigger_pull = 0.0f;
    static float crouch_lerp = 0.0f;

    static int   m1911_mag_ammo       = 7;
    static int   m1911_chambered      = 1;
    static float slide_lock_lerp      = 0.0f;
    static float dry_fire_hammer_t    = 0.0f;
    static int   m1911_reload_mode    = M1911_ACT_NONE;
    static float m1911_reload_time    = 0.0f;
    static float mag_check_hold_p     = 0.0f;
    static float mag_check_ui_fade    = 0.0f;
    static bool  mag_check_was_pulled = false;
    static float r_hold_timer         = 0.0f;
    static bool  r_was_down           = false;
    static bool  r_consumed_as_hold   = false;
    static bool  ev_mag_dropped       = false;
    static bool  ev_mag_seated        = false;
    static bool  ev_slide_released    = false;
    static bool  ev_fumble_bump       = false;
    static bool  ev_slide_slip        = false;
    static M1911ReloadProfile m1911_reload_prof = { 0 };
    bool         pending_mag_drop_spawn = false;

    static float stress_level         = 0.0f;
    static float stress_decay_delay   = 0.0f;
    static bool  prev_k_stress_test   = false;
    static float stress_sim_time      = 0.0f;
    stress_sim_time += dt;

    static SpringDamper1D support_shear_z = {0};
    static SpringDamper1D support_shear_yaw = {0};
    static SpringDamper1D grip_reflex_spring = {0};
    static float grip_shock_timer = 0.0f;
    static SpringDamper1D lean_spring = {0};
    static float lean_hold_timer = 0.0f;

    static SpringDamper1D inertia_elbow_flex = {0};
    static float sprint_sul_t = 0.0f;

    static float trigger_travel = 0.0f;
    static bool trigger_sear_broken = false;
    static bool trigger_has_reset = true;

    static float heart_rate_bpm = 72.0f;
    static float cardio_phase = 0.0f;
    static float ads_steady_timer = 0.0f;
    static float breath_pause_factor = 1.0f;
    static float hypoxia_tremor_pitch = 0.0f;
    static float hypoxia_tremor_yaw   = 0.0f;
    static float tremor_time = 0.0f;

    if (shoot_cooldown > 0.0f) {
      shoot_cooldown -= dt;
      if (cur_wp == 1 && shoot_cooldown <= weapons[1].cooldown * 0.35f && !trigger_has_reset) {
        trigger_has_reset = true;
      }
    }

    recoil_offset_z = Lerp(recoil_offset_z, 0.0f, 15.0f * dt);
    recoil_pitch = Lerp(recoil_pitch, 0.0f, 15.0f * dt);

    float free_aim_scale = (1.0f - ads_lerp * 0.82f);
    lag_yaw.target = Clamp(-mdx * 0.40f * free_aim_scale, -12.0f, 12.0f);
    lag_pitch.target = Clamp(-mdy * 0.40f * free_aim_scale, -10.0f, 10.0f);
    lag_roll.target = Clamp(-mdx * 0.55f * free_aim_scale, -18.0f, 18.0f);
    lag_trans_x.target = Clamp(-mdx * 0.0016f * free_aim_scale, -0.020f, 0.020f);
    lag_trans_y.target = Clamp(-mdy * 0.0016f * free_aim_scale, -0.016f, 0.016f);

    float stiffness = Lerp(155.0f, 400.0f, ads_lerp);
    float damping = Lerp(19.0f, 34.0f, ads_lerp);

    UpdateSpringDamper(&lag_yaw, stiffness, damping, dt);
    UpdateSpringDamper(&lag_pitch, stiffness, damping, dt);
    UpdateSpringDamper(&lag_roll, stiffness, damping, dt);
    UpdateSpringDamper(&lag_trans_x, stiffness, damping, dt);
    UpdateSpringDamper(&lag_trans_y, stiffness, damping, dt);

    slide_blowback = Lerp(slide_blowback, 0.0f, fminf(1.0f, 28.0f * dt));
    trigger_pull = Lerp(trigger_pull, 0.0f, fminf(1.0f, 18.0f * dt));
    dry_fire_hammer_t = fmaxf(0.0f, dry_fire_hammer_t - 6.5f * dt);
    float slide_lock_target = (cur_wp == 1 && m1911_chambered == 0) ? 1.0f : 0.0f;
    slide_lock_lerp = Lerp(slide_lock_lerp, slide_lock_target, fminf(1.0f, 26.0f * dt));
    recoil_pitch_spring.target = 0.0f;
    recoil_z_spring.target = 0.0f;
    recoil_roll_spring.target = 0.0f;
    recoil_yaw_spring.target = 0.0f;
    cam_recoil_pitch_spring.target = 0.0f;
    reload_cam_roll_spring.target = (cur_wp == 1 && m1911_reload_mode == M1911_ACT_MAG_CHECK) ? (-0.65f * mag_check_hold_p) : 0.0f;
    reload_cam_pitch_spring.target = 0.0f;
    heel_shock_spring.target = 0.0f;

    UpdateSpringDamper(&recoil_pitch_spring, 540.0f, 38.0f, dt);
    UpdateSpringDamper(&recoil_z_spring, 520.0f, 36.0f, dt);
    UpdateSpringDamper(&recoil_roll_spring, 540.0f, 38.0f, dt);
    UpdateSpringDamper(&recoil_yaw_spring, 540.0f, 38.0f, dt);
    UpdateSpringDamper(&cam_recoil_pitch_spring, 640.0f, 44.0f, dt);
    UpdateSpringDamper(&reload_cam_roll_spring, 190.0f, 22.0f, dt);
    UpdateSpringDamper(&reload_cam_pitch_spring, 210.0f, 24.0f, dt);
    UpdateSpringDamper(&heel_shock_spring, 210.0f, 20.0f, dt);

    support_shear_z.target = 0.0f;
    support_shear_yaw.target = 0.0f;
    UpdateSpringDamper(&support_shear_z, 620.0f, 42.0f, dt);
    UpdateSpringDamper(&support_shear_yaw, 620.0f, 42.0f, dt);

    if (grip_shock_timer > 0.0f) grip_shock_timer = fmaxf(0.0f, grip_shock_timer - dt);
    grip_reflex_spring.target = 0.0f;
    UpdateSpringDamper(&grip_reflex_spring, 320.0f, 28.0f, dt);

    float snap_speed = sqrtf(mdx * mdx + mdy * mdy);
    float flex_scale = is_aiming ? 0.0006f : 0.0014f;
    inertia_elbow_flex.target = Clamp(snap_speed * flex_scale, 0.0f, 0.032f);
    float flex_stiffness = Lerp(180.0f, 420.0f, ads_lerp);
    float flex_damping   = Lerp(20.0f, 36.0f, ads_lerp);
    UpdateSpringDamper(&inertia_elbow_flex, flex_stiffness, flex_damping, dt);

    if (cur_wp == 1) {
      if (k_shoot) {
        if (!trigger_sear_broken && trigger_has_reset) {
          if (trigger_travel < 0.38f) {
            trigger_travel += 20.0f * dt;
          } else if (trigger_travel < 0.75f) {
            trigger_travel += 12.0f * dt;
          } else {
            trigger_travel = 1.0f;
          }
        } else {
          trigger_travel = 1.0f;
        }
      } else {
        trigger_travel = fmaxf(0.0f, trigger_travel - 14.0f * dt);
        if (trigger_travel <= 0.42f) {
          trigger_sear_broken = false;
          trigger_has_reset = true;
        }
      }
    } else {
      trigger_travel = k_shoot ? 1.0f : 0.0f;
    }

    current_cam.yaw += mdx;
    current_cam.pitch += mdy;

    if (current_cam.pitch > 89.0f)
      current_cam.pitch = 89.0f;
    if (current_cam.pitch < -89.0f)
      current_cam.pitch = -89.0f;

    float phys_yawRad = current_cam.yaw * DEG2RAD;
    float phys_pitchRad = current_cam.pitch * DEG2RAD;

    Vector3 forward;
    forward.x = cosf(phys_pitchRad) * cosf(phys_yawRad);
    forward.y = sinf(phys_pitchRad);
    forward.z = cosf(phys_pitchRad) * sinf(phys_yawRad);

    Vector3 p_pos = {camera.position.x, camera.position.y, camera.position.z};

    for (int i = 0; i < num_enemies; i++) {
      if (enemies[i].state >= 3)
        continue;

      enemies[i].timer -= dt;
      enemies[i].reload_timer -= dt;
      enemies[i].dodge_timer -= dt;

      Vector3 e_pos = {enemies[i].x, enemies[i].y + 1.0f, enemies[i].z};
      float dx = p_pos.x - e_pos.x;
      float dz = p_pos.z - e_pos.z;
      float dist = sqrtf(dx * dx + dz * dz);

      int has_los = HasLineOfSight(e_pos, p_pos);
      int should_move = 1;

      if (enemies[i].type == 1 || enemies[i].type == 9) { // yuritler
        if (dist <= 20.0f && has_los) {
          if (enemies[i].timer <= 0.0f) {
            float base_angle = atan2f(p_pos.z - e_pos.z, p_pos.x - e_pos.x);
            for (int f = 0; f < 4; f++) {
              float angle = base_angle + (f - 1.5f) * 0.12f;
              Vector3 dir = {cosf(angle), (p_pos.y - e_pos.y) / (dist > 0.1f ? dist : 1.0f), sinf(angle)};
              SpawnProjectile(e_pos, dir, 13.0f, 5.0f, 6, 0);
            }
            enemies[i].timer = 1.0f;
          }
          if (dist < 7.0f) should_move = 0;
        }
      } else if (enemies[i].type == 2) { // elite enemy
        if (enemies[i].reload_timer > 0.0f) {
        } else if (dist <= 16.0f && has_los) {
          if (enemies[i].timer <= 0.0f) {
            Vector3 dir = Vector3Normalize(Vector3Subtract(p_pos, e_pos));
            SpawnProjectile(e_pos, dir, 16.0f, 4.0f, 6, 0);
            enemies[i].timer = 0.1f;
            enemies[i].burst_count++;
            if (enemies[i].burst_count >= 10) {
              enemies[i].burst_count = 0;
              enemies[i].reload_timer = 5.0f;
            }
          }
          if (dist < 6.0f) should_move = 0;
        }
      } else if (enemies[i].type == 3) { // sniper
        if (dist <= 28.0f && has_los) {
          if (enemies[i].timer <= 0.0f) {
            Vector3 dir = Vector3Normalize(Vector3Subtract(p_pos, e_pos));
            SpawnProjectile(e_pos, dir, 25.0f, 20.0f, 14, 0);
            enemies[i].timer = 1.8f;
          }
          if (dist < 10.0f) should_move = 0;
        }
      } else { // standard enemy
        if (dist <= 15.0f && has_los) {
          if (enemies[i].timer <= 0.0f) {
            Vector3 dir = Vector3Normalize(Vector3Subtract(p_pos, e_pos));
            SpawnProjectile(e_pos, dir, 14.0f, 10.0f, 6, 0);
            enemies[i].timer = 1.5f;
          }
          if (dist < 5.0f) should_move = 0;
        }
      }

      if (should_move && dist > 0.1f) {
        float dir_x = dx / dist;
        float dir_z = dz / dist;
        float ms = enemies[i].move_speed;
        float next_x = enemies[i].x + dir_x * ms * dt;
        float next_z = enemies[i].z + dir_z * ms * dt;

        int ex_round = (int)roundf(enemies[i].x / 2.0f);
        int ez_round = (int)roundf(enemies[i].z / 2.0f);
        float e_max_z = -1000.0f;
        for (int l = 0; l < map_layers; l++) {
          if (GetBlock(ex_round, l, ez_round) > 0) {
            float top_z = (l * 2.0f) + 2.0f;
            if (top_z > e_max_z && top_z <= enemies[i].y + 1.5f) {
              e_max_z = top_z;
            }
          }
        }
        if (e_max_z == -1000.0f)
          e_max_z = 1.0f;
        enemies[i].y = e_max_z;

        int el = (int)floorf(enemies[i].y / 2.0f);

        int ex_block = GetBlock((int)roundf(next_x / 2.0f), el, (int)roundf(enemies[i].z / 2.0f));
        if (ex_block <= 0)
          enemies[i].x = next_x;

        int ez_block = GetBlock((int)roundf(enemies[i].x / 2.0f), el, (int)roundf(next_z / 2.0f));
        if (ez_block <= 0)
          enemies[i].z = next_z;
      }
    }

    active_enemies = 0;
    for (int i = 0; i < num_enemies; i++) {
      if (enemies[i].state < 3)
        active_enemies++;
    }

    if (is_arena_mode == 1) {
      total_arena_time += dt;
      current_cam.time_of_day = fmodf(12.0f + total_arena_time * 0.04f, 24.0f);

      weather_timer -= dt * 0.04f;
      if (weather_timer <= 0.0f) {
        if (weather_active) {
          weather_active = 0;
          weather_timer = 5.0f;
        } else {
          if (rand() % 100 < 10) {
            weather_active = 1;
            weather_timer = 6.0f;
          } else {
            weather_timer = 5.0f;
          }
        }
      }
      if (weather_active) {
        current_input.rain_intensity = Lerp(current_input.rain_intensity, 1.0f, 0.5f * dt);
      } else {
        current_input.rain_intensity = Lerp(current_input.rain_intensity, 0.0f, 0.5f * dt);
      }

      if (num_spawn_points > 0) {
        if (active_enemies == 0) {
          if (inter_round_timer > 0.0f) {
            inter_round_timer -= dt;
            if (inter_round_timer <= 0.0f) {
              StartNextArenaRound();
            }
          } else {
            inter_round_timer = 10.0f;
            SendEvent(31, 10);
          }
        }
      }
    }

    int px = (int)roundf(current_cam.x / 2.0f);
    int pz = (int)roundf(current_cam.z / 2.0f);

    float max_z = -1000.0f;
    if (is_arena_mode >= 2) {
      max_z = GetGroundHeight(current_cam.x, current_cam.z, current_cam.y, 0.50f);
    } else {
      for (int l = 0; l < map_layers; l++) {
        if (GetBlock(px, l, pz) > 0) {
          float top_z = (l * 2.0f) + 2.0f;
          if (top_z > max_z && top_z <= current_cam.y + 1.5f) {
            max_z = top_z;
          }
        }
      }
      if (max_z == -1000.0f) {
        max_z = 1.0f;
      }
    }

    bool vertical_snap_reset = false;
    if (current_cam.is_grounded == 0) {
      float grav = (is_arena_mode >= 2) ? 22.0f : 35.0f;
      current_cam.vel_y -= grav * dt;
      current_cam.y += current_cam.vel_y * dt;

      if (current_cam.y <= max_z) {
        float land_vel = fabsf(current_cam.vel_y);
        current_cam.y = max_z;
        current_cam.vel_y = 0.0f;
        current_cam.is_grounded = 1;
        if (land_vel > 1.2f) {
          heel_shock_spring.vel -= Clamp(land_vel * 0.065f, 0.10f, 0.55f);
        }
      }
    } else {
      float drop_thresh = (is_arena_mode >= 2) ? 0.50f : 0.15f;
      if (current_cam.y > max_z + drop_thresh) {
        current_cam.is_grounded = 0;
      } else {
        current_cam.y = max_z;
        if (k_space) {
          current_cam.vel_y = (is_arena_mode >= 2) ? 7.5f : 15.0f;
          current_cam.is_grounded = 0;
        }
      }
    }

    if (is_arena_mode >= 2 && current_cam.y < -30.0f) {
      current_cam.x = (is_arena_mode == 3) ? 290.0f : 0.0f;
      current_cam.y = (is_arena_mode == 3) ? 25.0f : 0.0f;
      current_cam.z = (is_arena_mode == 3) ? 316.0f : 24.0f;
      current_cam.vel_y = 0.0f;
      current_cam.is_grounded = 1;
      vertical_snap_reset = true;
    }

    if (is_arena_mode >= 2) {
      if (current_input.up) {
        current_cam.y += 8.0f * dt;
        current_cam.vel_y = 0.0f;
        current_cam.is_grounded = 1;
        vertical_snap_reset = true;
      }
      if (current_input.down) {
        current_cam.y = fmaxf(-10.0f, current_cam.y - 8.0f * dt);
        current_cam.vel_y = 0.0f;
        current_cam.is_grounded = (current_cam.y <= max_z + 0.1f);
        vertical_snap_reset = true;
      }
    }

    float base_speed = (is_arena_mode >= 2 ? (is_arena_mode == 3 ? 5.0f : 3.8f) : 3.5f);
    if (k_shift && fabsf(lean_spring.pos) < 0.25f)
      base_speed *= (is_arena_mode == 3 ? 1.8f : 1.65f);
    if (fabsf(lean_spring.pos) > 0.05f)
      base_speed *= Lerp(1.0f, 0.75f, fabsf(lean_spring.pos));

    float base_eye = (is_arena_mode >= 2) ? 1.435f : 1.0f;
    float crouch_offset = 0.38f;
    bool wants_crouch = (k_ctrl && current_cam.is_grounded);
    crouch_lerp = Lerp(crouch_lerp, wants_crouch ? 1.0f : 0.0f, fminf(1.0f, 14.0f * dt));

    float crouch_drop = crouch_lerp * crouch_offset;
    if (wants_crouch) {
      base_speed *= 0.5f;
    }

    float fx = cosf(phys_yawRad);
    float fz = sinf(phys_yawRad);
    float rx = cosf(phys_yawRad + PI / 2.0f);
    float rz = sinf(phys_yawRad + PI / 2.0f);

    float wish_x = 0.0f;
    float wish_z = 0.0f;
    if (k_w) { wish_x += fx; wish_z += fz; }
    if (k_s) { wish_x -= fx; wish_z -= fz; }
    if (k_a) { wish_x -= rx; wish_z -= rz; }
    if (k_d) { wish_x += rx; wish_z += rz; }

    float wish_len = sqrtf(wish_x * wish_x + wish_z * wish_z);
    if (wish_len > 1.0f) {
      wish_x /= wish_len;
      wish_z /= wish_len;
      wish_len = 1.0f;
    }

    static float player_vx = 0.0f;
    static float player_vz = 0.0f;
    static bool was_sprint_active = false;
    static TerrainProfile terrain = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, { 0.0f, 1.0f, 0.0f } };
    static float pelvis_drop_terrain = 0.0f;

    TerrainProfile target_tp = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, { 0.0f, 1.0f, 0.0f } };
    if (world_grid.is_initialized && current_cam.is_grounded) {
      float cur_vlen = sqrtf(player_vx * player_vx + player_vz * player_vz);
      bool is_traveling = (wish_len > 0.01f || cur_vlen > 0.20f);
      float p_dir_x, p_dir_z;
      if (is_traveling) {
        p_dir_x = (wish_len > 0.01f) ? wish_x : (player_vx / (cur_vlen > 1e-4f ? cur_vlen : 1.0f));
        p_dir_z = (wish_len > 0.01f) ? wish_z : (player_vz / (cur_vlen > 1e-4f ? cur_vlen : 1.0f));
      } else {
        float pel_rad = (90.0f - pelvis_yaw) * DEG2RAD;
        p_dir_x = sinf(pel_rad);
        p_dir_z = cosf(pel_rad);
      }
      target_tp = SampleTerrainProfile(current_cam.x, current_cam.z, current_cam.y, p_dir_x, p_dir_z, is_traveling);
    }

    float tp_rate = fminf(1.0f, 12.0f * dt);
    terrain.grade        = Lerp(terrain.grade,        target_tp.grade,        tp_rate);
    terrain.slope_angle  = Lerp(terrain.slope_angle,  target_tp.slope_angle,  tp_rate);
    terrain.step_height  = Lerp(terrain.step_height,  target_tp.step_height,  fminf(1.0f, 10.0f * dt));
    terrain.stair_factor = Lerp(terrain.stair_factor, target_tp.stair_factor, tp_rate);
    terrain.slope_factor = Lerp(terrain.slope_factor, target_tp.slope_factor, tp_rate);
    terrain.ground_normal = Vector3Normalize(Vector3Lerp(terrain.ground_normal, target_tp.ground_normal, tp_rate));
    float stair_grade = terrain.grade;

    float terrain_speed_mult = 1.0f;
    float eff_step_h = terrain.step_height * terrain.stair_factor;
    if (terrain.slope_angle > 0.03f || terrain.grade > 0.05f) {
      float sin_s = sinf(fmaxf(0.0f, terrain.slope_angle));
      float slope_pen = Clamp(sin_s * 0.52f, 0.0f, 0.38f);
      float step_pen  = Clamp(fmaxf(0.0f, eff_step_h - 0.045f) * 0.85f, 0.0f, 0.34f);
      terrain_speed_mult = Clamp(1.0f - fmaxf(slope_pen, step_pen) - 0.35f * fminf(slope_pen, step_pen), 0.52f, 1.0f);
    } else if (terrain.slope_angle < -0.03f || terrain.grade < -0.05f) {
      float down_rad = fmaxf(0.0f, -terrain.slope_angle);
      float hill_down_mult = (down_rad <= 0.35f)
          ? Lerp(1.0f, 1.07f, sinf((down_rad / 0.35f) * PI * 0.5f))
          : Lerp(1.07f, 0.84f, Clamp((down_rad - 0.35f) / 0.45f, 0.0f, 1.0f));
      float stair_down_mult = 1.0f - Clamp(fmaxf(0.0f, eff_step_h - 0.045f) * 0.78f, 0.0f, 0.28f);
      terrain_speed_mult = Clamp(Lerp(hill_down_mult, stair_down_mult, terrain.stair_factor), 0.70f, 1.08f);
    }

    if (wish_len > 0.01f) {
      float target_vx = wish_x * base_speed * terrain_speed_mult;
      float target_vz = wish_z * base_speed * terrain_speed_mult;
      float accel_rate = 26.0f;
      player_vx = Lerp(player_vx, target_vx, fminf(1.0f, accel_rate * dt));
      player_vz = Lerp(player_vz, target_vz, fminf(1.0f, accel_rate * dt));
      if (k_shift) was_sprint_active = true;
      else if (!k_shift && was_sprint_active) was_sprint_active = false;
    } else {
      float decel_rate = was_sprint_active ? 11.0f : 24.0f;
      player_vx = Lerp(player_vx, 0.0f, fminf(1.0f, decel_rate * dt));
      player_vz = Lerp(player_vz, 0.0f, fminf(1.0f, decel_rate * dt));

      float cur_speed_sq = player_vx * player_vx + player_vz * player_vz;
      if (cur_speed_sq < 0.015f) {
        player_vx = 0.0f;
        player_vz = 0.0f;
        was_sprint_active = false;
      }
    }

    float dx = player_vx * dt;
    float dz = player_vz * dt;
    float prev_ground_y = current_cam.y;

    if (is_arena_mode >= 2) {
      if (dx != 0.0f || dz != 0.0f) {
        float targetX = current_cam.x + dx;
        float targetZ = current_cam.z + dz;

        float step_ground = GetGroundHeight(targetX, targetZ, current_cam.y, 0.50f);
        float effective_y = current_cam.y;
        if (current_cam.is_grounded && step_ground > current_cam.y && step_ground <= current_cam.y + 0.50f) {
          effective_y = step_ground;
        }

        ResolveWalls(&targetX, &targetZ, effective_y, 0.35f, 1.8f, 0.44f);

        current_cam.x = targetX;
        current_cam.z = targetZ;

        if (world_grid.is_initialized) {
          current_cam.x = fmaxf(world_grid.minX + 1.0f, fminf(world_grid.maxX - 1.0f, current_cam.x));
          current_cam.z = fmaxf(world_grid.minZ + 1.0f, fminf(world_grid.maxZ - 1.0f, current_cam.z));
        } else {
          current_cam.x = fmaxf(-42.0f, fminf(42.0f, current_cam.x));
          current_cam.z = fmaxf(-32.0f, fminf(32.0f, current_cam.z));
        }

        if (current_cam.is_grounded) {
          float new_ground = GetGroundHeight(current_cam.x, current_cam.z, current_cam.y, 0.50f);
          if (new_ground >= current_cam.y - 0.50f && new_ground <= current_cam.y + 0.50f) {
            current_cam.y = new_ground;
          } else if (new_ground < current_cam.y - 0.50f) {
            current_cam.is_grounded = 0;
            current_cam.vel_y = 0.0f;
          }
        }
      }
    } else {
      float hitbox = 0.2f;

      // x collision
      if (dx != 0.0f) {
        float targetX = current_cam.x + dx;
        int checkX = (int)roundf((targetX + (dx > 0 ? hitbox : -hitbox)) / 2.0f);
        int pZ = (int)roundf(current_cam.z / 2.0f);
        int pZ1 = (int)roundf((current_cam.z - hitbox) / 2.0f);
        int pZ2 = (int)roundf((current_cam.z + hitbox) / 2.0f);
        int layer = (int)floorf(current_cam.y / 2.0f);

        if (GetBlock(checkX, layer, pZ) == 0 &&
            GetBlock(checkX, layer, pZ1) == 0 &&
            GetBlock(checkX, layer, pZ2) == 0) {
          current_cam.x = targetX;
        }
      }

      // z collision
      if (dz != 0.0f) {
        float targetZ = current_cam.z + dz;
        int checkZ = (int)roundf((targetZ + (dz > 0 ? hitbox : -hitbox)) / 2.0f);
        int pX = (int)roundf(current_cam.x / 2.0f);
        int pX1 = (int)roundf((current_cam.x - hitbox) / 2.0f);
        int pX2 = (int)roundf((current_cam.x + hitbox) / 2.0f);
        int layer = (int)floorf(current_cam.y / 2.0f);

        if (GetBlock(pX, layer, checkZ) == 0 &&
            GetBlock(pX1, layer, checkZ) == 0 &&
            GetBlock(pX2, layer, checkZ) == 0) {
          current_cam.z = targetZ;
        }
      }
    }

    static float smoothed_cam_y = -9999.0f;
    static float cam_y_vel = 0.0f;
    if (smoothed_cam_y < -500.0f || vertical_snap_reset) {
      smoothed_cam_y = current_cam.y;
      cam_y_vel = 0.0f;
    } else {
      float cur_hspeed = sqrtf(player_vx * player_vx + player_vz * player_vz);
      float omega = 24.0f;
      if (!current_cam.is_grounded) {
        omega = 42.0f;
      } else {
        float sh_t = Clamp((terrain.step_height - 0.08f) / 0.28f, 0.0f, 1.0f);
        float spd_t = Clamp(cur_hspeed / 6.0f, 0.0f, 1.0f);
        float omega_stair = Lerp(17.5f, 12.0f, sh_t) + spd_t * 5.0f;
        float omega_smooth = (terrain.slope_factor > 0.20f) ? 26.0f : 24.0f;
        omega = Lerp(omega_smooth, omega_stair, terrain.stair_factor);
      }
      float y_err = smoothed_cam_y - current_cam.y;
      float e = expf(-omega * dt);
      float c2 = cam_y_vel + omega * y_err;
      float new_err = (y_err + c2 * dt) * e;
      cam_y_vel = (cam_y_vel - omega * c2 * dt) * e;
      smoothed_cam_y = current_cam.y + Clamp(new_err, -0.45f, 0.45f);
    }

    float target_height = smoothed_cam_y + base_eye - crouch_drop - pelvis_drop_terrain * 0.40f;
    camera.position = (Vector3){current_cam.x, target_height, current_cam.z};

    float move_dy = current_cam.y - prev_ground_y;

    float move_dx = current_cam.x - prev_player_x;
    float move_dz = current_cam.z - prev_player_z;
    prev_player_x = current_cam.x;
    prev_player_z = current_cam.z;
    float move_dist = sqrtf(move_dx * move_dx + move_dz * move_dz);
    bool is_moving = (move_dist > 0.0001f);

    if (!pelvis_yaw_inited) {
      pelvis_yaw = current_cam.yaw;
      pelvis_yaw_inited = true;
    }

    float strafe_hip_target = 0.0f;
    float strafe_intensity = 0.0f;
    if (k_w && !k_s) {
      if (k_a && !k_d) { strafe_hip_target = -20.0f; strafe_intensity = -0.5f; }
      else if (k_d && !k_a) { strafe_hip_target = +20.0f; strafe_intensity = +0.5f; }
    } else if (k_s && !k_w) {
      if (k_a && !k_d) { strafe_hip_target = +20.0f; strafe_intensity = -0.5f; }
      else if (k_d && !k_a) { strafe_hip_target = -20.0f; strafe_intensity = +0.5f; }
    } else if (k_a && !k_d) {
      strafe_hip_target = -32.0f;
      strafe_intensity = -1.0f;
    } else if (k_d && !k_a) {
      strafe_hip_target = +32.0f;
      strafe_intensity = +1.0f;
    }

    float yaw_diff = current_cam.yaw - pelvis_yaw;
    while (yaw_diff > 180.0f) yaw_diff -= 360.0f;
    while (yaw_diff < -180.0f) yaw_diff += 360.0f;

    static bool has_started_locomotion = false;
    static float prev_gait_sin = 0.0f;
    static float swing_settle = 1.0f;

    if (is_moving && current_cam.is_grounded) {
      has_started_locomotion = true;
      swing_settle = 1.0f;
      float move_dot = (move_dx * fx + move_dz * fz) / (move_dist > 1e-5f ? move_dist : 1.0f);
      float step_dir = (move_dot >= 0.0f) ? 1.0f : -1.0f;

      float cycle_dist = 3.0f;
      if (k_shift || was_sprint_active) cycle_dist = (is_arena_mode == 3 ? 4.2f : 3.6f);
      else if (k_ctrl) cycle_dist = 2.0f;

      float step_cadence_scale = Lerp(1.0f, 0.72f, terrain.stair_factor * Clamp(terrain.step_height / 0.26f, 0.0f, 1.0f));
      float slope_cadence_scale = Lerp(1.0f, 0.85f, Clamp(fabsf(terrain.slope_angle) / 0.65f, 0.0f, 1.0f));
      cycle_dist *= fminf(step_cadence_scale, slope_cadence_scale);

      float eff_dy = (fabsf(move_dy) < 0.50f) ? (move_dy * 0.65f) : 0.0f;
      float move_stride_dist = sqrtf(move_dist * move_dist + eff_dy * eff_dy);
      gait_cycle += (move_stride_dist / cycle_dist) * (2.0f * PI) * step_dir;
      gait_weight = Lerp(gait_weight, 1.0f, 10.0f * dt);

      float target_pelvis = current_cam.yaw + strafe_hip_target;
      float p_diff = target_pelvis - pelvis_yaw;
      while (p_diff > 180.0f) p_diff -= 360.0f;
      while (p_diff < -180.0f) p_diff += 360.0f;
      pelvis_yaw += p_diff * fminf(1.0f, 10.0f * dt);

      yaw_diff = current_cam.yaw - pelvis_yaw;
      while (yaw_diff > 180.0f) yaw_diff -= 360.0f;
      while (yaw_diff < -180.0f) yaw_diff += 360.0f;

      float cur_gait_sin = sinf(gait_cycle);
      if ((prev_gait_sin * cur_gait_sin <= 0.0f) && fabsf(cur_gait_sin - prev_gait_sin) < 1.2f) {
        float shock_mag = (k_shift || was_sprint_active) ? 0.12f : (k_ctrl ? 0.04f : 0.075f);
        if (stair_grade < -0.10f) {
          shock_mag += (-stair_grade) * 0.14f;
        }
        heel_shock_spring.vel -= shock_mag;
      }
      prev_gait_sin = cur_gait_sin;
    } else if (!current_cam.is_grounded) {
      gait_weight = Lerp(gait_weight, 0.25f, 6.0f * dt);
      swing_settle = 0.5f;
    } else {
      const float deadzone = 26.0f;
      const float max_yaw_diff = 36.0f;
      if (fabsf(yaw_diff) > max_yaw_diff) {
        pelvis_yaw = current_cam.yaw - (yaw_diff > 0.0f ? max_yaw_diff : -max_yaw_diff);
        yaw_diff = current_cam.yaw - pelvis_yaw;
        while (yaw_diff > 180.0f) yaw_diff -= 360.0f;
        while (yaw_diff < -180.0f) yaw_diff += 360.0f;
      }
      if (fabsf(yaw_diff) > deadzone) {
        float excess = fabsf(yaw_diff) - deadzone;
        float catch_speed = 36.0f + excess * 5.0f;
        float step_turn = (yaw_diff > 0.0f ? 1.0f : -1.0f) * fminf(excess, catch_speed * dt);
        pelvis_yaw += step_turn;

        gait_cycle += fabsf(step_turn) * (2.0f * PI / 60.0f);
        gait_weight = Lerp(gait_weight, 0.50f, 12.0f * dt);
        swing_settle = 1.0f;

        yaw_diff = current_cam.yaw - pelvis_yaw;
        while (yaw_diff > 180.0f) yaw_diff -= 360.0f;
        while (yaw_diff < -180.0f) yaw_diff += 360.0f;
      } else {
        swing_settle = Lerp(swing_settle, 0.0f, 14.0f * dt);
        gait_weight = Lerp(gait_weight, has_started_locomotion ? 0.70f : 0.0f, 6.0f * dt);
      }
    }

    float body_yaw_rad = (90.0f - pelvis_yaw) * DEG2RAD;
    float pitch_up_t = fmaxf(0.0f, current_cam.pitch / 89.0f);
    float pitch_dn_t = fmaxf(0.0f, -current_cam.pitch / 89.0f);
    float crouch_hip_offset = crouch_lerp * 0.048f;
    float dynamic_back_off = 0.095f + 0.035f * pitch_up_t + crouch_hip_offset;
    float body_y = (is_arena_mode >= 2) ? (smoothed_cam_y - crouch_drop - pelvis_drop_terrain) : (target_height - 1.435f);
    float stair_heave = (stair_grade > 0.10f) ? (stair_grade * (0.010f + 0.020f * Clamp(terrain.step_height / 0.25f, 0.0f, 1.0f)) * cosf(gait_cycle * 2.0f) * gait_weight) : 0.0f;
    float pelvis_bob = -fabsf(sinf(gait_cycle)) * 0.016f * gait_weight + stair_heave;
    body_y += pelvis_bob;

    float stair_lat_shift = cosf(gait_cycle) * 0.022f * fabsf(stair_grade) * gait_weight;
    Vector3 body_pos = {
        current_cam.x - fx * dynamic_back_off + rx * stair_lat_shift,
        body_y,
        current_cam.z - fz * dynamic_back_off + rz * stair_lat_shift
    };

    static float prev_vx = 0.0f;
    static float prev_vz = 0.0f;
    static SpringDamper1D torso_lean_pitch = {0};
    static SpringDamper1D torso_lean_roll  = {0};

    float ax = (player_vx - prev_vx) / fmaxf(dt, 0.001f);
    float az = (player_vz - prev_vz) / fmaxf(dt, 0.001f);
    prev_vx = player_vx;
    prev_vz = player_vz;

    float a_fwd = ax * fx + az * fz;
    float a_right = ax * rx + az * rz;

    float fwd_run_speed = (a_fwd > 0.1f || k_w) ? ((k_shift || was_sprint_active) ? 6.2f : 3.8f) : 0.0f;
    float centripetal_bank = -Clamp((fwd_run_speed / 6.2f) * (mdx * 0.55f), -6.5f, 6.5f);

    float crouch_torso_pitch = crouch_lerp * 3.8f;

    float stair_torso_pitch = (stair_grade > 0.0f) ? (stair_grade * 4.5f) : (stair_grade * 2.0f);
    torso_lean_pitch.target = Clamp(a_fwd * 0.18f + stair_torso_pitch + crouch_torso_pitch, -6.0f, 8.0f);
    torso_lean_roll.target  = Clamp(-a_right * 0.22f + centripetal_bank, -7.5f, 7.5f);

    UpdateSpringDamper(&torso_lean_pitch, 180.0f, 22.0f, dt);
    UpdateSpringDamper(&torso_lean_roll,  180.0f, 22.0f, dt);

    static float breath_time = 0.0f;
    static float exertion = 0.0f;
    if (k_shift && (k_w || k_s || k_a || k_d)) {
      exertion = Clamp(exertion + dt * 0.35f, 0.0f, 1.0f);
    } else {
      exertion = Clamp(exertion - dt * 0.20f, 0.0f, 1.0f);
    }

    if (k_stress_test && !prev_k_stress_test) {
      stress_level = Clamp(stress_level + 0.35f, 0.0f, 1.0f);
      stress_decay_delay = 2.4f;
      heart_rate_bpm = fminf(175.0f, heart_rate_bpm + 20.0f);
    }
    prev_k_stress_test = (k_stress_test != 0);

    float exertion_floor = exertion * 0.28f;
    if (stress_level < exertion_floor) {
      stress_level = Lerp(stress_level, exertion_floor, fminf(1.0f, 2.5f * dt));
    } else if (stress_decay_delay > 0.0f) {
      stress_decay_delay = fmaxf(0.0f, stress_decay_delay - dt);
    } else if (!(k_shift && (k_w || k_s || k_a || k_d))) {
      float decay_rate = (k_w || k_s || k_a || k_d) ? 0.035f : 0.075f;
      stress_level = fmaxf(exertion_floor, stress_level - decay_rate * dt);
    }

    float target_hr = 72.0f;
    if (k_shift && (k_w || k_s || k_a || k_d)) {
      target_hr = 138.0f;
    } else if (k_w || k_s || k_a || k_d) {
      target_hr = 95.0f;
    }
    target_hr = fminf(175.0f, target_hr + stress_level * 58.0f);
    float hr_rate = (target_hr > heart_rate_bpm) ? 16.0f : 5.0f;
    heart_rate_bpm = Lerp(heart_rate_bpm, target_hr, fminf(1.0f, hr_rate * dt * 0.12f));

    float cardio_freq = heart_rate_bpm / 60.0f;
    cardio_phase = fmodf(cardio_phase + cardio_freq * dt, 1.0f);

    float sys_diff = cardio_phase - 0.10f;
    float systolic = expf(-(sys_diff * sys_diff) / (0.045f * 0.045f));
    float dic_diff = cardio_phase - 0.32f;
    float dicrotic = expf(-(dic_diff * dic_diff) / (0.055f * 0.055f)) * 0.32f;
    float pulse_wave = systolic + dicrotic;

    float pulse_norm = Clamp((heart_rate_bpm - 72.0f) / 72.0f, 0.0f, 1.5f);
    float pulse_scale = (0.024f + 0.024f * pulse_norm + 0.022f * stress_level);
    float pulse_pitch = pulse_wave * pulse_scale;
    float pulse_roll  = -pulse_wave * pulse_scale * 0.65f;
    float pulse_y     = pulse_wave * 0.00018f * (1.0f + pulse_norm + 0.6f * stress_level);

    bool is_steady_aiming = (is_aiming && ads_lerp > 0.82f && !(k_w || k_s || k_a || k_d) && wall_lift_spring.pos < 0.15f);
    if (is_steady_aiming) {
      ads_steady_timer += dt;
    } else {
      ads_steady_timer = fmaxf(0.0f, ads_steady_timer - 3.5f * dt);
    }

    float target_pause = 1.0f;
    if (ads_steady_timer > 0.7f) {
      float p_t = Clamp((ads_steady_timer - 0.7f) / 0.8f, 0.0f, 1.0f);
      p_t = p_t * p_t * (3.0f - 2.0f * p_t);
      target_pause = Lerp(1.0f, Lerp(0.12f, 0.42f, stress_level), p_t);
    }
    breath_pause_factor = Lerp(breath_pause_factor, target_pause, fminf(1.0f, 6.0f * dt));

    float hypoxia_start = Lerp(6.5f, 2.6f, stress_level);
    if (ads_steady_timer > hypoxia_start) {
      float hyp_t = Clamp((ads_steady_timer - hypoxia_start) / 3.2f, 0.0f, 1.0f);
      tremor_time += dt * 56.0f;
      float tremor_mag = hyp_t * (0.028f + 0.020f * exertion + 0.016f * stress_level);
      hypoxia_tremor_pitch = sinf(tremor_time) * tremor_mag;
      hypoxia_tremor_yaw   = cosf(tremor_time * 0.83f) * tremor_mag * 0.65f;
    } else {
      hypoxia_tremor_pitch = 0.0f;
      hypoxia_tremor_yaw   = 0.0f;
    }

    Vector3 global_stress_trem = EvalAdrenalineTremor(stress_sim_time, stress_level, 11.3f);
    float global_trem_pos_x = global_stress_trem.x * Lerp(0.0014f, 0.0008f, ads_lerp);
    float global_trem_pos_y = global_stress_trem.y * Lerp(0.0014f, 0.0008f, ads_lerp);
    float global_trem_pitch = global_stress_trem.y * Lerp(0.45f,   0.26f,   ads_lerp);
    float global_trem_yaw   = global_stress_trem.x * Lerp(0.40f,   0.22f,   ads_lerp);
    float global_trem_roll  = global_stress_trem.z * Lerp(0.55f,   0.28f,   ads_lerp);

    breath_time += dt * (1.4f + 2.0f * exertion + 1.3f * stress_level);
    float breath_amp = (1.0f + 1.8f * exertion + 1.15f * stress_level) * breath_pause_factor;
    float ribcage_breath = sinf(breath_time) * 0.0020f * breath_amp;
    float walk_hip_twist = sinf(gait_cycle) * (3.5f * DEG2RAD) * gait_weight;

    Vector3 flat_fwd = { fx, 0.0f, fz };
    Vector3 flat_right = { rx, 0.0f, rz };

    float max_reach = (cur_wp == 1 && is_aiming) ? 0.25f : 0.20f;
    Vector3 probe_chest = { current_cam.x, target_height + pelvis_bob - 0.13f, current_cam.z };
    Vector3 probe_head  = { current_cam.x, target_height + pelvis_bob, current_cam.z };
    Vector3 probe_left  = Vector3Negate(flat_right);
    Vector3 probe_right = flat_right;

    float d_left  = fminf(GetForwardWallDistance(probe_chest, probe_left, 0.55f, current_cam.y),
                          GetForwardWallDistance(probe_head,  probe_left, 0.55f, current_cam.y));
    float d_right = fminf(GetForwardWallDistance(probe_chest, probe_right, 0.55f, current_cam.y),
                          GetForwardWallDistance(probe_head,  probe_right, 0.55f, current_cam.y));

    float max_left  = Clamp((d_left  - 0.12f) / max_reach, 0.0f, 1.0f);
    float max_right = Clamp((d_right - 0.12f) / max_reach, 0.0f, 1.0f);

    float raw_lean_target = 0.0f;
    if (k_lean_left)  raw_lean_target -= max_left;
    if (k_lean_right) raw_lean_target += max_right;

    if (fabsf(raw_lean_target) > 0.01f) {
      lean_hold_timer += dt;
    } else {
      lean_hold_timer = fmaxf(0.0f, lean_hold_timer - 3.0f * dt);
    }

    float core_fatigue = 0.0f;
    if (lean_hold_timer > 3.5f) {
      float f_t = Clamp((lean_hold_timer - 3.5f) / 2.5f, 0.0f, 1.0f);
      core_fatigue = sinf((float)GetTime() * 9.0f) * 0.035f * f_t;
    }

    lean_spring.target = raw_lean_target + core_fatigue;
    UpdateSpringDamper(&lean_spring, 220.0f, 25.0f, dt);

    if (lean_spring.pos < -max_left) {
      lean_spring.pos = -max_left;
      if (lean_spring.vel < 0.0f) lean_spring.vel = 0.0f;
    } else if (lean_spring.pos > max_right) {
      lean_spring.pos = max_right;
      if (lean_spring.vel > 0.0f) lean_spring.vel = 0.0f;
    }

    float lean_x = lean_spring.pos * max_reach;
    float lean_y_drop = -0.035f * (lean_spring.pos * lean_spring.pos);
    Vector3 lean_offset = Vector3Add(Vector3Scale(flat_right, lean_x), (Vector3){ 0.0f, lean_y_drop, 0.0f });

    body_pos = Vector3Add(body_pos, Vector3Scale(flat_right, lean_x * 0.20f));
    body_pos.y += lean_y_drop * 0.30f;

    SayoriSpineState spine_state = { 0 };
    if (has_sayori_model && (is_arena_mode >= 2 || cur_wp == 1) && s_upper_body >= 0 && s_upper_body2 >= 0) {
      ComputeSayoriSpinePose(&spine_state, &sayoriModel, s_upper_body, s_upper_body2, s_neck, s_head,
                             &s_chain_r, &s_chain_l, current_cam.pitch, yaw_diff, walk_hip_twist,
                             torso_lean_pitch.pos, torso_lean_roll.pos, ribcage_breath, body_yaw_rad, body_pos, lean_spring.pos);
      camera.position.x = current_cam.x + lean_offset.x;
      camera.position.y = target_height + pelvis_bob + lean_offset.y;
      camera.position.z = current_cam.z + lean_offset.z;
    } else {
      camera.position.x = current_cam.x + lean_offset.x;
      camera.position.y = target_height + lean_offset.y;
      camera.position.z = current_cam.z + lean_offset.z;
    }

    float vis_pitch_rad = (current_cam.pitch + cam_recoil_pitch_spring.pos) * DEG2RAD;
    Vector3 vis_cam_fwd = {
        cosf(vis_pitch_rad) * cosf(phys_yawRad),
        sinf(vis_pitch_rad),
        cosf(vis_pitch_rad) * sinf(phys_yawRad)
    };
    camera.target = Vector3Add(camera.position, vis_cam_fwd);

    float wall_target = 0.0f;
    if (cur_wp == 1 && has_sayori_model) {
      Vector3 chest_origin = { camera.position.x, camera.position.y - 0.13f, camera.position.z };
      Vector3 eye_origin   = { camera.position.x, camera.position.y - 0.02f, camera.position.z };
      Vector3 left_origin  = Vector3Add(chest_origin, Vector3Scale(flat_right, -0.07f));
      Vector3 right_origin = Vector3Add(chest_origin, Vector3Scale(flat_right, +0.07f));

      float d_c = GetForwardWallDistance(chest_origin, flat_fwd, 0.85f, current_cam.y);
      float d_e = GetForwardWallDistance(eye_origin,   flat_fwd, 0.85f, current_cam.y);
      float d_l = GetForwardWallDistance(left_origin,  flat_fwd, 0.85f, current_cam.y);
      float d_r = GetForwardWallDistance(right_origin, flat_fwd, 0.85f, current_cam.y);
      float wall_dist = fminf(fminf(d_c, d_e), fminf(d_l, d_r));

      float u_wall = Clamp((0.72f - wall_dist) / (0.72f - 0.36f), 0.0f, 1.0f);
      wall_target = u_wall * u_wall * (3.0f - 2.0f * u_wall);

      float pitch_up_clear = Clamp((current_cam.pitch - 10.0f) / 45.0f, 0.0f, 1.0f);
      wall_target *= (1.0f - 0.70f * pitch_up_clear);
    }
    wall_lift_spring.target = wall_target;
    UpdateSpringDamper(&wall_lift_spring, 190.0f, 24.0f, dt);
    float wall_lift_t = Clamp(wall_lift_spring.pos, 0.0f, 1.08f);

    float ads_eff = ads_lerp * (1.0f - Clamp(wall_lift_t, 0.0f, 1.0f));
    float ads_rot_eff = Clamp(ads_rot_spring.pos, -0.15f, 1.15f) * (1.0f - Clamp(wall_lift_t, 0.0f, 1.0f));

    bool wants_sprint_lower = (cur_wp == 1 && (k_shift || was_sprint_active) && (k_w || k_s || k_a || k_d) && !is_aiming && wall_lift_t < 0.25f);
    float sul_rate = (is_aiming || k_shoot) ? 26.0f : (wants_sprint_lower ? 8.5f : 14.0f);
    sprint_sul_t = Lerp(sprint_sul_t, wants_sprint_lower ? 1.0f : 0.0f, fminf(1.0f, sul_rate * dt));

    static bool inspect_active = false;
    static float inspect_time = 0.0f;
    static float inspect_blend = 0.0f;
    static bool inspect_snap_fired = false;
    static int prev_k_inspect = 0;

    if (cur_wp != 1) {
      m1911_reload_mode = M1911_ACT_NONE;
      m1911_reload_time = 0.0f;
      mag_check_hold_p  = 0.0f;
      mag_check_ui_fade = 0.0f;
      mag_check_was_pulled = false;
      r_hold_timer = 0.0f;
      r_consumed_as_hold = false;
    } else {
      bool is_reloading_now = (m1911_reload_mode == M1911_ACT_RELOAD_TAC || m1911_reload_mode == M1911_ACT_RELOAD_EMPTY);
      bool mag_check_blocked = (k_shoot || wants_sprint_lower || wall_lift_t > 0.45f);

      if (k_reload) {
        if (!r_was_down) {
          r_hold_timer = 0.0f;
          r_consumed_as_hold = false;
        }
        if (!is_reloading_now) {
          r_hold_timer += dt;
          if (r_hold_timer >= 0.22f && !mag_check_blocked) {
            r_consumed_as_hold = true;
            if (m1911_reload_mode == M1911_ACT_NONE) {
              m1911_reload_mode = M1911_ACT_MAG_CHECK;
              mag_check_was_pulled = false;
            }
          }
        }
      } else if (r_was_down) {
        if (!r_consumed_as_hold && m1911_reload_mode == M1911_ACT_NONE && !wants_sprint_lower) {
          if (m1911_chambered == 0) {
            m1911_reload_mode = M1911_ACT_RELOAD_EMPTY;
            m1911_reload_time = 0.0f;
            ev_mag_dropped = false;
            ev_mag_seated = false;
            ev_slide_released = false;
            ev_fumble_bump = false;
            ev_slide_slip = false;
            GenerateM1911ReloadProfile(true, stress_level, &m1911_reload_prof);
          } else if (m1911_mag_ammo < 7) {
            m1911_reload_mode = M1911_ACT_RELOAD_TAC;
            m1911_reload_time = 0.0f;
            ev_mag_dropped = false;
            ev_mag_seated = false;
            ev_slide_released = false;
            ev_fumble_bump = false;
            ev_slide_slip = false;
            GenerateM1911ReloadProfile(false, stress_level, &m1911_reload_prof);
          }
        }
        r_hold_timer = 0.0f;
        r_consumed_as_hold = false;
      }

      if (m1911_reload_mode == M1911_ACT_MAG_CHECK) {
        bool want_hold = (k_reload && !mag_check_blocked);
        float hold_rate = Lerp(4.2f, 3.2f, stress_level);
        float rate = want_hold ? hold_rate : (mag_check_blocked ? 7.5f : 5.0f);
        mag_check_hold_p = Clamp(mag_check_hold_p + (want_hold ? rate : -rate) * dt, 0.0f, 1.0f);
        if (mag_check_hold_p > 0.55f) mag_check_was_pulled = true;
        if (want_hold && mag_check_hold_p > 0.62f) {
          mag_check_ui_fade = Clamp(mag_check_ui_fade + 7.5f * dt, 0.0f, 1.0f);
        } else {
          mag_check_ui_fade = Clamp(mag_check_ui_fade - 18.0f * dt, 0.0f, 1.0f);
        }
        if (!want_hold && mag_check_was_pulled && mag_check_hold_p < 0.14f) {
          recoil_pitch_spring.vel += 16.0f;
          recoil_z_spring.vel     -= 0.06f;
          reload_cam_pitch_spring.vel += 3.5f;
          mag_check_was_pulled = false;
        }
        if (!want_hold && mag_check_hold_p <= 0.001f) {
          m1911_reload_mode = M1911_ACT_NONE;
          mag_check_ui_fade = 0.0f;
        }
      } else if (m1911_reload_mode == M1911_ACT_RELOAD_TAC) {
        m1911_reload_time += dt;
        if (m1911_reload_prof.has_mag_fumble && m1911_reload_time >= m1911_reload_prof.fumble_hit_t && !ev_fumble_bump) {
          recoil_pitch_spring.vel += 18.0f;
          recoil_roll_spring.vel  += m1911_reload_prof.fumble_sign * 24.0f;
          recoil_z_spring.vel     -= 0.045f;
          reload_cam_roll_spring.vel  += m1911_reload_prof.fumble_sign * 6.5f;
          reload_cam_pitch_spring.vel -= 3.0f;
          ev_fumble_bump = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.in_knots[4] && !ev_mag_seated) {
          m1911_mag_ammo = 7;
          recoil_pitch_spring.vel += 28.0f * m1911_reload_prof.tap_scale;
          recoil_z_spring.vel     -= 0.09f * m1911_reload_prof.tap_scale;
          lag_roll.vel            += 10.0f * m1911_reload_prof.tap_scale;
          reload_cam_pitch_spring.vel += 4.5f * m1911_reload_prof.tap_scale;
          reload_cam_roll_spring.vel  += 4.5f * m1911_reload_prof.tap_scale;
          ev_mag_seated = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.total_dur) {
          m1911_reload_mode = M1911_ACT_NONE;
          m1911_reload_time = 0.0f;
        }
      } else if (m1911_reload_mode == M1911_ACT_RELOAD_EMPTY) {
        m1911_reload_time += dt;
        if (m1911_reload_time >= m1911_reload_prof.in_knots[1] && !ev_mag_dropped) {
          pending_mag_drop_spawn = true;
          recoil_pitch_spring.vel -= 10.0f * m1911_reload_prof.flick_scale;
          reload_cam_roll_spring.vel -= 3.5f * m1911_reload_prof.flick_scale;
          ev_mag_dropped = true;
        }
        if (m1911_reload_prof.has_mag_fumble && m1911_reload_time >= m1911_reload_prof.fumble_hit_t && !ev_fumble_bump) {
          recoil_pitch_spring.vel += 20.0f;
          recoil_roll_spring.vel  += m1911_reload_prof.fumble_sign * 26.0f;
          recoil_z_spring.vel     -= 0.05f;
          reload_cam_roll_spring.vel  += m1911_reload_prof.fumble_sign * 7.0f;
          reload_cam_pitch_spring.vel -= 3.5f;
          ev_fumble_bump = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.in_knots[3] && !ev_mag_seated) {
          m1911_mag_ammo = 7;
          recoil_pitch_spring.vel += 32.0f * m1911_reload_prof.tap_scale;
          recoil_z_spring.vel     -= 0.10f * m1911_reload_prof.tap_scale;
          lag_roll.vel            += 12.0f * m1911_reload_prof.tap_scale;
          reload_cam_pitch_spring.vel += 5.0f * m1911_reload_prof.tap_scale;
          reload_cam_roll_spring.vel  += 5.0f * m1911_reload_prof.tap_scale;
          ev_mag_seated = true;
        }
        if (m1911_reload_prof.has_slide_hesitate && m1911_reload_time >= m1911_reload_prof.slide_slip_t && !ev_slide_slip) {
          recoil_pitch_spring.vel -= 10.0f;
          recoil_roll_spring.vel  += 16.0f;
          reload_cam_roll_spring.vel += 4.5f;
          ev_slide_slip = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.in_knots[4] && !ev_slide_released) {
          m1911_chambered = 1;
          if (m1911_mag_ammo > 0) m1911_mag_ammo--;
          recoil_z_spring.vel     -= 0.18f;
          recoil_pitch_spring.vel -= 22.0f;
          lag_roll.vel            += 14.0f;
          reload_cam_pitch_spring.vel -= 6.5f;
          reload_cam_roll_spring.vel  += 6.0f;
          ev_slide_released = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.total_dur) {
          m1911_reload_mode = M1911_ACT_NONE;
          m1911_reload_time = 0.0f;
        }
      }
    }
    r_was_down = (k_reload != 0);

    M1911ReloadState m1911_reload = { 0 };
    m1911_reload.mag_scale = 1.0f;
    if (cur_wp == 1) {
      if (m1911_reload_mode == M1911_ACT_MAG_CHECK) {
        EvaluateM1911MagCheck(mag_check_hold_p, (k_reload != 0), mag_check_ui_fade, breath_time, stress_level, stress_sim_time, &m1911_reload);
      } else if (m1911_reload_mode == M1911_ACT_RELOAD_TAC) {
        EvaluateM1911TacReload(m1911_reload_time, &m1911_reload_prof, stress_level, stress_sim_time, &m1911_reload);
      } else if (m1911_reload_mode == M1911_ACT_RELOAD_EMPTY) {
        EvaluateM1911EmptyReload(m1911_reload_time, &m1911_reload_prof, stress_level, stress_sim_time, &m1911_reload);
      }
    }

    float reload_suppress = m1911_reload.active_blend;
    if (reload_suppress > 0.001f) {
      ads_eff     *= (1.0f - reload_suppress);
      ads_rot_eff *= (1.0f - reload_suppress);
      sprint_sul_t *= (1.0f - reload_suppress);
    }

    bool inspect_canceled = (cur_wp != 1 || is_aiming || k_shoot || wants_sprint_lower || wall_lift_t > 0.35f || m1911_reload_mode != M1911_ACT_NONE);
    if (inspect_canceled) {
      inspect_active = false;
    } else if (k_inspect && !prev_k_inspect && !inspect_active && cur_wp == 1) {
      inspect_active = true;
      inspect_time = 0.0f;
      inspect_snap_fired = false;
    }
    prev_k_inspect = k_inspect;

    if (inspect_active) {
      inspect_time += dt;
      if (inspect_time >= 1.95f && !inspect_snap_fired) {
        recoil_z_spring.vel -= 0.16f;
        recoil_pitch_spring.vel -= 18.0f;
        lag_roll.vel += 12.0f;
        inspect_snap_fired = true;
      }
      if (inspect_time >= 3.15f) {
        inspect_active = false;
        inspect_time = 3.15f;
      }
    }
    float inspect_blend_rate = inspect_canceled ? 18.0f : (inspect_active ? 10.0f : 8.0f);
    inspect_blend = Lerp(inspect_blend, inspect_active ? 1.0f : 0.0f, fminf(1.0f, inspect_blend_rate * dt));

    M1911InspectState m1911_inspect = { 0 };
    if (cur_wp == 1 && inspect_blend > 0.001f) {
      EvaluateM1911Inspect(inspect_time, inspect_blend, &m1911_inspect);
    }

    float cam_roll_deg = (cur_wp == 1 ? (0.9f * ads_eff) : 0.0f) + lag_roll.pos * 0.08f + torso_lean_roll.pos * 0.12f + lean_spring.pos * 9.2f + Clamp(reload_cam_roll_spring.pos, -1.2f, 1.2f);
    float cam_roll_rad = cam_roll_deg * DEG2RAD;
    float reload_cam_pitch_rad = Clamp(reload_cam_pitch_spring.pos, -1.0f, 1.0f) * DEG2RAD;
    Vector3 cam_fwd_n = Vector3Normalize(Vector3Add(vis_cam_fwd, (Vector3){ 0.0f, sinf(reload_cam_pitch_rad), 0.0f }));
    camera.target = Vector3Add(camera.position, cam_fwd_n);
    Vector3 cam_right_n, cam_up_n;
    BuildRollBasis(cam_fwd_n, flat_right, cam_roll_rad, &cam_right_n, &cam_up_n);
    camera.up = cam_up_n;
    camera.fovy = Lerp(60.0f, (cur_wp == 1 ? 42.0f : 40.0f), ads_eff);

    float breath_x = sinf(breath_time) * 0.00065f * breath_amp * (1.0f - ads_eff * 0.65f);
    float breath_y = sinf(breath_time * 2.0f) * 0.00045f * breath_amp * (1.0f - ads_eff * 0.65f);

    static float bob_time = 0.0f;
    float current_speed = (k_w || k_s || k_a || k_d) ? 1.0f : 0.0f;
    if (k_shift) current_speed *= 1.6f;
    else if (k_ctrl) current_speed *= 0.5f;

    static float bob_amp = 0.0f;
    bob_amp = Lerp(bob_amp, current_speed, 10.0f * dt);
    if (bob_amp > 0.01f) {
      bob_time += dt * 11.0f;
    } else {
      bob_time = Lerp(bob_time, 0.0f, 8.0f * dt);
    }

    float bob_x = sinf(bob_time * 0.5f) * 0.0040f * bob_amp * (1.0f - ads_eff * 0.72f);
    float bob_y = cosf(bob_time) * 0.0030f * bob_amp * (1.0f - ads_eff * 0.72f) + heel_shock_spring.pos * (1.0f - ads_eff * 0.55f);

    WeaponTransform def = default_weapon_transforms[cur_wp];
    float base_hip_x = def.hip_pos.x + current_input.wp_hip_x;
    float base_hip_y = def.hip_pos.y + current_input.wp_hip_y;
    float base_hip_z = def.hip_pos.z + current_input.wp_hip_z;
    float base_ads_x = def.ads_pos.x + current_input.wp_ads_x;
    float base_ads_y = def.ads_pos.y + current_input.wp_ads_y;
    float base_ads_z = def.ads_pos.z + current_input.wp_ads_z;
    float base_pitch = def.pitch + current_input.wp_pitch;
    float base_yaw   = def.yaw + current_input.wp_yaw;
    float base_roll  = def.roll + current_input.wp_roll;
    float wp_scale   = def.scale + current_input.wp_scale;
    if (wp_scale < 0.001f) wp_scale = def.scale;

    Matrix gunWorldMat = MatrixIdentity();
    Matrix gunAnchor   = MatrixIdentity();
    if (cur_wp == 1 && has_sayori_model) {
      const float ADS_GUN_CANT_DEG = 3.0f;
      float stair_pitch_bias = stair_grade * 6.5f * (1.0f - ads_eff * 0.45f);
      float gun_track_pitch = current_cam.pitch + stair_pitch_bias;
      float min_gun_pitch = Lerp(-64.0f, -84.0f, ads_eff);
      float max_gun_pitch = Lerp(+80.0f, +86.0f, ads_eff);
      float look_down_excess = 0.0f;
      if (gun_track_pitch < min_gun_pitch) {
        look_down_excess = (min_gun_pitch - gun_track_pitch) / 32.0f;
        gun_track_pitch = min_gun_pitch;
      } else if (gun_track_pitch > max_gun_pitch) {
        gun_track_pitch = max_gun_pitch;
      }
      float g_pitch_rad = gun_track_pitch * DEG2RAD;
      Vector3 g_fwd_base = { cosf(g_pitch_rad) * fx, sinf(g_pitch_rad), cosf(g_pitch_rad) * fz };
      Vector3 g_right_base, g_up_base;
      BuildRollBasis(g_fwd_base, flat_right, cam_roll_rad, &g_right_base, &g_up_base);

      float ld = Clamp((-current_cam.pitch - 10.0f) / 55.0f, 0.0f, 1.0f);
      ld = ld * ld * (3.0f - 2.0f * ld);
      float sternum_arc = sinf(Clamp(-current_cam.pitch / 62.0f, 0.0f, 1.0f) * PI * 0.5f) * 0.065f;

      float dy_neck = -0.055f * pitch_up_t;
      float dz_neck = -0.060f * pitch_up_t;

      Vector3 anchor_origin = camera.position;
      float lean_gun_reduction = (1.0f - ads_eff) * 0.32f * lean_x;
      anchor_origin = Vector3Subtract(anchor_origin, Vector3Scale(flat_right, lean_gun_reduction));
      anchor_origin.y += dy_neck - (1.0f - ads_eff) * (look_down_excess * 0.08f);
      anchor_origin = Vector3Add(anchor_origin, Vector3Scale(flat_fwd, (1.0f - ads_eff) * (ld * 0.045f + sternum_arc) + dz_neck));
      gunAnchor = MatrixFromBasisOrigin(g_right_base, g_up_base, Vector3Negate(g_fwd_base), anchor_origin);

      float pitch_up_t = Clamp((current_cam.pitch - 15.0f) / 65.0f, 0.0f, 1.0f);
      pitch_up_t = pitch_up_t * pitch_up_t * (3.0f - 2.0f * pitch_up_t);
      float reach_up_ready = pitch_up_t * 0.025f;
      float reach_up_ads   = pitch_up_t * 0.035f;

      float pitch_dn_t = Clamp((-current_cam.pitch - 10.0f) / 60.0f, 0.0f, 1.0f);
      pitch_dn_t = pitch_dn_t * pitch_dn_t * (3.0f - 2.0f * pitch_dn_t);
      float reach_dn_ready = pitch_dn_t * 0.045f;
      float reach_dn_ads   = pitch_dn_t * 0.048f;
      float tuck_dn_ready  = pitch_dn_t * 0.032f;

      float center_t = fmaxf(ld, pitch_up_t * 0.85f);
      float ready_x_scale = 1.0f - 0.75f * center_t;
      float ready_y_lift  = pitch_up_t * 0.015f;

      Vector3 pos_ready = {
          base_hip_x * ready_x_scale + bob_x + breath_x + lag_trans_x.pos,
          base_hip_y + ready_y_lift + bob_y + breath_y + lag_trans_y.pos + pulse_y * 0.35f,
          base_hip_z - reach_up_ready + tuck_dn_ready
      };
      float ads_cant_shift = 0.061f * sinf(ADS_GUN_CANT_DEG * DEG2RAD) * ads_rot_eff;
      Vector3 pos_ads = {
          base_ads_x + ads_cant_shift + (bob_x + breath_x) * 0.18f + lag_trans_x.pos * 0.20f,
          base_ads_y + (bob_y + breath_y) * 0.18f + lag_trans_y.pos * 0.20f + pulse_y,
          base_ads_z - reach_up_ads - reach_dn_ads
      };
      Vector3 pos_wall = {
          +0.062f + bob_x * 0.4f,
          -0.075f + bob_y * 0.4f,
          -0.195f
      };
      Vector3 pos_sprint_lower = {
          base_hip_x + 0.018f + bob_x * 0.45f,
          -0.245f + bob_y * 0.60f - sinf(gait_cycle) * 0.012f + cosf(gait_cycle * 2.0f) * 0.008f,
          base_hip_z + 0.035f + sinf(gait_cycle) * 0.020f
      };

      Vector3 pos_aim_blend = Vector3Lerp(pos_ready, pos_ads, ads_eff);
      Vector3 pos_sprint_blend = Vector3Lerp(pos_aim_blend, pos_sprint_lower, sprint_sul_t);
      Vector3 gun_rel_pos = Vector3Lerp(pos_sprint_blend, pos_wall, Clamp(wall_lift_t, 0.0f, 1.0f));
      gun_rel_pos = Vector3Add(gun_rel_pos, m1911_inspect.gun_pos_add);
      gun_rel_pos = Vector3Add(gun_rel_pos, m1911_reload.gun_pos_add);
      gun_rel_pos.x += global_trem_pos_x;
      gun_rel_pos.y += global_trem_pos_y;
      gun_rel_pos.z += recoil_z_spring.pos + slide_blowback * 0.012f + inertia_elbow_flex.pos;

      float sul_pitch_add = -16.0f * sprint_sul_t + m1911_inspect.gun_pitch_add + m1911_reload.gun_pitch_add;
      float sul_yaw_add   = +3.5f  * sprint_sul_t + m1911_inspect.gun_yaw_add   + m1911_reload.gun_yaw_add;
      float sul_roll_add  = -2.0f  * sprint_sul_t + m1911_inspect.gun_roll_add  + m1911_reload.gun_roll_add;

      float wall_pitch_add = Clamp(68.0f - current_cam.pitch, 0.0f, 68.0f);
      float stance_pitch = Lerp(Lerp(-1.0f, 0.0f, ads_rot_eff), wall_pitch_add, wall_lift_t) + sul_pitch_add;
      float stance_yaw   = Lerp(Lerp(+2.0f, 0.0f, ads_rot_eff), +12.0f, wall_lift_t) + sul_yaw_add;
      float stance_roll  = Lerp(Lerp(+11.0f, ADS_GUN_CANT_DEG, ads_rot_eff), +22.0f, wall_lift_t) + sul_roll_add;

      float tot_pitch = stance_pitch + base_pitch + recoil_pitch_spring.pos + lag_pitch.pos + heel_shock_spring.pos * 18.0f + pulse_pitch + hypoxia_tremor_pitch + global_trem_pitch;
      float tot_yaw   = stance_yaw   + base_yaw   + lag_yaw.pos + recoil_yaw_spring.pos + hypoxia_tremor_yaw + global_trem_yaw;
      float tot_roll  = stance_roll  + base_roll  + lag_roll.pos + recoil_roll_spring.pos + pulse_roll + lean_spring.pos * 6.5f + global_trem_roll;

      Matrix m_loc_rot = MatrixMultiply(
          MatrixMultiply(MatrixRotateZ(tot_roll * DEG2RAD), MatrixRotateX(tot_pitch * DEG2RAD)),
          MatrixRotateY(tot_yaw * DEG2RAD)
      );
      Matrix m_loc = MatrixMultiply(m_loc_rot, MatrixTranslate(gun_rel_pos.x, gun_rel_pos.y, gun_rel_pos.z));
      gunWorldMat = MatrixMultiply(m_loc, gunAnchor);

      {
        float one_hand_t = fmaxf(sprint_sul_t, fmaxf(m1911_inspect.active_blend, m1911_reload.active_blend));
        TetherGunToShoulders(&gunWorldMat, spine_state.sh_world_r, spine_state.sh_world_l, &sayoriModel, &s_chain_l, &s_chain_r, ads_eff, one_hand_t);
      }

      if (pending_mag_drop_spawn) {
        SpawnDroppedM1911Mag(gunWorldMat, (Vector3){ player_vx, current_cam.vel_y, player_vz });
        pending_mag_drop_spawn = false;
      }
    }

    bool can_shoot_wp = false;
    bool m1911_dry_fired = false;
    if (cur_wp == 1) {
      bool busy_reloading = (m1911_reload_mode == M1911_ACT_RELOAD_TAC ||
                             m1911_reload_mode == M1911_ACT_RELOAD_EMPTY ||
                             (m1911_reload_mode == M1911_ACT_MAG_CHECK && mag_check_hold_p > 0.15f));
      if (k_shoot && shoot_cooldown <= 0.0f && trigger_has_reset && !busy_reloading) {
        if (m1911_chambered > 0) {
          can_shoot_wp = true;
        } else {
          m1911_dry_fired = true;
        }
      }
    } else {
      if (k_shoot && shoot_cooldown <= 0.0f) {
        can_shoot_wp = true;
      }
    }

    if (m1911_dry_fired) {
      shoot_cooldown = 0.22f;
      dry_fire_hammer_t = 1.0f;
      trigger_pull = 1.0f;
      trigger_travel = 1.0f;
      trigger_sear_broken = true;
      trigger_has_reset = false;
      recoil_pitch_spring.vel += 14.0f;
      recoil_z_spring.vel     += 0.04f;
      stress_level = Clamp(stress_level + 0.14f, 0.0f, 1.0f);
      stress_decay_delay = fmaxf(stress_decay_delay, 2.0f);
      heart_rate_bpm = fminf(175.0f, heart_rate_bpm + 8.0f);
      SendEvent(21, 1);
    }

    if (can_shoot_wp) {
      WeaponDef w = weapons[cur_wp];
      shoot_cooldown = w.cooldown;

      float base_dmg = w.damage;
      if (cur_wp == 1) {
        base_dmg *= (1.0f + current_input.pistol_lvl * 0.01f);
      } else if (cur_wp == 2) {
        base_dmg *= (1.0f + current_input.shotgun_lvl * 0.01f);
      } else if (cur_wp == 3) {
        base_dmg *= (1.0f + current_input.minigun_lvl * 0.10f);
      }

      float spread_mult = is_aiming ? 0.5f : 1.0f;
      Vector3 ray_origin = camera.position;
      Vector3 base_ray_dir = forward;
      if (cur_wp == 1 && has_sayori_model) {
        ray_origin = Vector3Transform((Vector3){ 0.0f, 0.0455f, -0.1721f }, gunWorldMat);
        base_ray_dir = Vector3Normalize(TransformDirByMatrix((Vector3){ 0.0f, 0.0f, -1.0f }, gunWorldMat));
      }

      for (int p = 0; p < w.pellets; p++) {
        int hit_idx = -1;
        float closest_dist = 25.0f;

        float spread_x = ((float)GetRandomValue(-100, 100) / 100.0f) * w.spread * spread_mult;
        float spread_y = ((float)GetRandomValue(-100, 100) / 100.0f) * w.spread * spread_mult;

        Vector3 ray_dir = base_ray_dir;
        ray_dir.x += spread_x;
        ray_dir.y += spread_y;
        ray_dir.z += spread_x;
        ray_dir = Vector3Normalize(ray_dir);

        for (int i = 0; i < num_enemies; i++) {
          if (enemies[i].state >= 3)
            continue;

          float ex = enemies[i].x;
          float ey = enemies[i].y;
          float ez = enemies[i].z;

          float vx = ex - ray_origin.x;
          float vy = ey - ray_origin.y;
          float vz = ez - ray_origin.z;

          float t_closest = vx * ray_dir.x + vy * ray_dir.y + vz * ray_dir.z;

          if (t_closest > 0.0f && t_closest < closest_dist) {
            float proj_x = ray_origin.x + ray_dir.x * t_closest;
            float proj_z = ray_origin.z + ray_dir.z * t_closest;

            float dist_sq =
                (ex - proj_x) * (ex - proj_x) + (ez - proj_z) * (ez - proj_z);
            if (dist_sq < (0.35f * 0.35f)) {
              float hit_y = ray_origin.y + ray_dir.y * t_closest;
              if (hit_y >= (ey - 0.15f) && hit_y <= (ey + 1.65f)) {
                closest_dist = t_closest;
                hit_idx = i;
              }
            }
          }
        }

        if (hit_idx == -1) {
          for (float st = 0.5f; st < closest_dist; st += 0.25f) {
            Vector3 test_p = Vector3Add(ray_origin, Vector3Scale(ray_dir, st));
            int bx = (int)roundf(test_p.x / 2.0f);
            int bz = (int)roundf(test_p.z / 2.0f);
            int by = (int)floorf(test_p.y / 2.0f);
            if (GetBlock(bx, by, bz) != 0) {
              SpawnBulletSparks(test_p, Vector3Scale(ray_dir, -1.0f), (Color){ 255, 205, 75, 255 });
              break;
            }
          }
        }
        if (hit_idx != -1) {
          if (enemies[hit_idx].type == 3 && enemies[hit_idx].dodge_timer <= 0.0f) {
            float dodge_dx = -forward.z * 1.5f;
            float dodge_dz = forward.x * 1.5f;
            int check_x = (int)roundf((enemies[hit_idx].x + dodge_dx) / 2.0f);
            int check_z = (int)roundf((enemies[hit_idx].z + dodge_dz) / 2.0f);
            int el = (int)floorf(enemies[hit_idx].y / 2.0f);
            if (GetBlock(check_x, el, check_z) == 0) {
              enemies[hit_idx].x += dodge_dx;
              enemies[hit_idx].z += dodge_dz;
            }
            enemies[hit_idx].dodge_timer = 4.0f;
          } else {
            enemies[hit_idx].hp -= base_dmg;
            SendEvent(10, (int)base_dmg);
            Vector3 hit_p = Vector3Add(ray_origin, Vector3Scale(ray_dir, closest_dist));
            SpawnBulletSparks(hit_p, Vector3Scale(ray_dir, -1.0f), (Color){ 255, 60, 60, 255 });
            if (enemies[hit_idx].hp <= 0.0f) {
              enemies[hit_idx].state = 3;
              SendEvent(11, enemies[hit_idx].type);

              if (num_static_sprites < MAX_SPRITES) {
                int drop = -1;
                int r = rand() % 100;
                if (enemies[hit_idx].type == 1 || enemies[hit_idx].type == 9) {
                  drop = 12;
                } else if (r < 35) {
                  drop = 11;
                } else if (r < 45) {
                  drop = 7;
                } else if (r < 55) {
                  drop = 13;
                } else if (r < 65) {
                  drop = 15;
                }

                if (drop != -1) {
                  static_sprites[num_static_sprites].x = enemies[hit_idx].x;
                  static_sprites[num_static_sprites].y = enemies[hit_idx].y;
                  static_sprites[num_static_sprites].z = enemies[hit_idx].z;
                  static_sprites[num_static_sprites].type = drop;
                  static_sprites[num_static_sprites].state = 0;
                  num_static_sprites++;
                }
              }
            }
          }
        }
      }

      if (cur_wp > 0) {
        muzzle_flash_timer = 0.08f;
      }

      SendEvent(20, cur_wp); // shoot weapon event
      if (cur_wp == 1) {
        if (m1911_mag_ammo > 0) {
          m1911_mag_ammo--;
          m1911_chambered = 1;
          stress_level = Clamp(stress_level + 0.035f, 0.0f, 1.0f);
        } else {
          m1911_chambered = 0;
          slide_lock_lerp = 1.0f;
          stress_level = Clamp(stress_level + 0.080f, 0.0f, 1.0f);
        }
        stress_decay_delay = fmaxf(stress_decay_delay, 1.6f);
        if (has_sayori_model) {
          SpawnM1911FiringFX(gunWorldMat, (Vector3){ player_vx, current_cam.vel_y, player_vz });
        }
        slide_blowback = 1.0f;
        trigger_pull = 1.0f;
        trigger_travel = 1.0f;
        trigger_sear_broken = true;
        trigger_has_reset = false;

        recoil_pitch_spring.vel += is_aiming ? 135.0f : 175.0f;
        recoil_z_spring.vel     += is_aiming ? 0.42f : 0.58f;
        recoil_roll_spring.vel  += is_aiming ? -38.0f : -56.0f;
        recoil_yaw_spring.vel   += is_aiming ? -12.0f : -20.0f;
        cam_recoil_pitch_spring.vel += is_aiming ? 16.0f : 26.0f;

        support_shear_z.vel   += is_aiming ? 0.055f : 0.090f;
        support_shear_yaw.vel += is_aiming ? 22.0f : 36.0f;

        grip_shock_timer = 0.035f;
        grip_reflex_spring.vel += is_aiming ? 180.0f : 240.0f;

        heart_rate_bpm = fminf(165.0f, heart_rate_bpm + 3.5f);
        ads_steady_timer = 0.0f;
      } else {
        recoil_offset_z = w.recoil_z;
        recoil_pitch = w.recoil_pitch;
      }
    }

    SetShaderValue(lighting_shader, tod_loc, &current_cam.time_of_day,
                   SHADER_UNIFORM_FLOAT);
    SetShaderValue(lighting_shader, lq_loc, &current_cam.lighting_quality,
                   SHADER_UNIFORM_INT);
    SetShaderValue(lighting_shader, sh_loc, &current_cam.shadows_enabled,
                   SHADER_UNIFORM_INT);

    float t_cel = fmodf(current_cam.time_of_day, 24.0f);
    float sunAngle_cel = ((t_cel - 6.0f) / 24.0f) * 6.28318530718f;
    float sunElev_cel = sinf(sunAngle_cel);
    Vector3 world_light_dir = {cosf(sunAngle_cel), sunElev_cel > 0.15f ? sunElev_cel : 0.15f, 0.25f * cosf(sunAngle_cel)};

    Matrix lightVP = MatrixIdentity();
    int use_dir_shadows = (current_cam.shadows_enabled != 0 && shadow_map.id > 0 && shadow_map.depth.id > 0) ? 1 : 0;
    if (use_dir_shadows) {
      Vector3 l_dir = Vector3Normalize((Vector3){ world_light_dir.x, fmaxf(world_light_dir.y, 0.24f), world_light_dir.z });
      Vector3 world_up = (fabsf(l_dir.y) > 0.98f) ? (Vector3){ 0.0f, 0.0f, 1.0f } : (Vector3){ 0.0f, 1.0f, 0.0f };
      Vector3 l_right = Vector3Normalize(Vector3CrossProduct(world_up, l_dir));
      Vector3 l_up    = Vector3CrossProduct(l_dir, l_right);

      float shadow_half_ext = (is_arena_mode == 3) ? 34.0f : 26.0f;
      Vector3 raw_center = Vector3Add(camera.position, Vector3Scale(flat_fwd, shadow_half_ext * 0.28f));

      float texel_world = (2.0f * shadow_half_ext) / (float)SHADOW_MAP_RES;
      float lx = floorf(Vector3DotProduct(raw_center, l_right) / texel_world) * texel_world;
      float ly = floorf(Vector3DotProduct(raw_center, l_up)    / texel_world) * texel_world;
      float lz = Vector3DotProduct(raw_center, l_dir);
      Vector3 snapped_center = Vector3Add(
          Vector3Add(Vector3Scale(l_right, lx), Vector3Scale(l_up, ly)),
          Vector3Scale(l_dir, lz)
      );
      Vector3 lightPos = Vector3Add(snapped_center, Vector3Scale(l_dir, 70.0f));
      Matrix lightView = MatrixLookAt(lightPos, snapped_center, l_up);

      rlDrawRenderBatchActive();
      rlEnableFramebuffer(shadow_map.id);
      rlViewport(0, 0, SHADOW_MAP_RES, SHADOW_MAP_RES);
      rlEnableDepthTest();
      rlEnableDepthMask();
      glad_glClear(0x00000100);
      glad_glEnable(0x8037);
      glad_glPolygonOffset(2.5f, 6.0f);

      rlMatrixMode(RL_PROJECTION);
      rlLoadIdentity();
      rlOrtho(-shadow_half_ext, shadow_half_ext, -shadow_half_ext, shadow_half_ext, 1.0, 165.0);
      rlMatrixMode(RL_MODELVIEW);
      rlLoadIdentity();
      rlMultMatrixf(MatrixToFloat(lightView));
      lightVP = MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection());

      Frustum lightFrustum = ExtractFrustum(lightVP);

      if (is_arena_mode >= 2 && has_world3d_model) {
        for (int m = 0; m < world3DModel.meshCount; m++) {
          if (world3d_mesh_boxes != NULL && !FrustumContainsBox(lightFrustum, world3d_mesh_boxes[m])) {
            continue;
          }
          DrawMesh(world3DModel.meshes[m], shadow_mat, world3DModel.transform);
        }
      } else if (dynamic_map != NULL) {
        int c_min_x = (int)floorf((snapped_center.x - shadow_half_ext) / 2.0f) - 1;
        int c_max_x = (int)ceilf((snapped_center.x  + shadow_half_ext) / 2.0f) + 1;
        int c_min_z = (int)floorf((snapped_center.z - shadow_half_ext) / 2.0f) - 1;
        int c_max_z = (int)ceilf((snapped_center.z  + shadow_half_ext) / 2.0f) + 1;
        if (c_min_x < 0) c_min_x = 0;
        if (c_max_x >= map_width) c_max_x = map_width - 1;
        if (c_min_z < 0) c_min_z = 0;
        if (c_max_z >= map_height) c_max_z = map_height - 1;
        for (int l = 0; l < map_layers; l++) {
          for (int z = c_min_z; z <= c_max_z; z++) {
            for (int x = c_min_x; x <= c_max_x; x++) {
              if (dynamic_map[(l * map_height * map_width) + (z * map_width) + x] > 0) {
                Matrix mCube = MatrixTranslate(x * 2.0f, l * 2.0f + 1.0f, z * 2.0f);
                DrawMesh(cubeModel.meshes[0], shadow_mat, mCube);
              }
            }
          }
        }
      }

      for (int i = 0; i < num_enemies; i++) {
        if (enemies[i].state >= 0) {
          float ex = enemies[i].x - snapped_center.x;
          float ez = enemies[i].z - snapped_center.z;
          if (ex * ex + ez * ez <= shadow_half_ext * shadow_half_ext) {
            float edx = camera.position.x - enemies[i].x;
            float edz = camera.position.z - enemies[i].z;
            float e_rad = atan2f(edx, edz);
            Matrix mEnemy = MatrixMultiply(
                MatrixMultiply(MatrixScale(0.5f, 0.5f, 0.5f), MatrixRotateY(e_rad)),
                MatrixTranslate(enemies[i].x, enemies[i].y, enemies[i].z)
            );
            for (int m = 0; m < guyModel.meshCount; m++) {
              DrawMesh(guyModel.meshes[m], shadow_mat, mEnemy);
            }
          }
        }
      }

      rlDrawRenderBatchActive();
      glad_glDisable(0x8037);
      rlDisableFramebuffer();
    }

    BeginTextureMode(target);
    ClearBackground(BLANK);
    rlSetClipPlanes(0.02, 4000.0);
    BeginMode3D(camera);

    Vector3 world_light_col;
    Vector3 world_amb_col;
    Vector3 world_gnd_amb;
    Vector3 world_fog_col;
    Vector3 world_fog_sun;
    float world_fog_den;
    float map_fog_scale = (is_arena_mode == 3) ? 0.55f : 1.0f;

    if (sunElev_cel > 0.22f) {
      world_light_col = (Vector3){1.12f, 1.06f, 0.96f};
      world_amb_col   = (Vector3){0.52f, 0.60f, 0.74f};
      world_gnd_amb   = (Vector3){0.35f, 0.33f, 0.31f};
      world_fog_col   = (Vector3){0.64f, 0.79f, 0.95f};
      world_fog_sun   = (Vector3){1.00f, 0.95f, 0.84f};
      world_fog_den   = 0.0065f * map_fog_scale;
    } else if (sunElev_cel > -0.15f) {
      float sunset_t = (sunElev_cel + 0.15f) / 0.37f;
      world_light_col = Vector3Lerp((Vector3){0.35f, 0.42f, 0.62f}, (Vector3){1.24f, 0.76f, 0.44f}, sunset_t);
      world_amb_col   = Vector3Lerp((Vector3){0.18f, 0.21f, 0.33f}, (Vector3){0.52f, 0.42f, 0.54f}, sunset_t);
      world_gnd_amb   = Vector3Lerp((Vector3){0.08f, 0.09f, 0.14f}, (Vector3){0.34f, 0.22f, 0.17f}, sunset_t);
      world_fog_col   = Vector3Lerp((Vector3){0.05f, 0.07f, 0.15f}, (Vector3){0.92f, 0.48f, 0.26f}, sunset_t);
      world_fog_sun   = Vector3Lerp((Vector3){0.20f, 0.26f, 0.40f}, (Vector3){1.12f, 0.64f, 0.30f}, sunset_t);
      world_fog_den   = Lerp(0.0110f, 0.0085f, sunset_t) * map_fog_scale;
    } else {
      world_light_col = (Vector3){0.26f, 0.32f, 0.50f};
      world_amb_col   = (Vector3){0.13f, 0.17f, 0.28f};
      world_gnd_amb   = (Vector3){0.07f, 0.08f, 0.12f};
      world_fog_col   = (Vector3){0.04f, 0.06f, 0.13f};
      world_fog_sun   = (Vector3){0.18f, 0.24f, 0.38f};
      world_fog_den   = 0.0105f * map_fog_scale;
    }

    Vector3 world_view_pos = {camera.position.x, camera.position.y, camera.position.z};
    float world_rim_pow = 0.0f;
    float world_metal_gloss = 0.0f;
    Vector3 world_rim_col;
    if (sunElev_cel > 0.22f) {
      world_rim_col = (Vector3){0.75f, 0.85f, 1.0f};
    } else if (sunElev_cel > -0.15f) {
      float sunset_t = (sunElev_cel + 0.15f) / 0.37f;
      world_rim_col = Vector3Lerp((Vector3){0.18f, 0.24f, 0.40f}, (Vector3){0.98f, 0.62f, 0.40f}, sunset_t);
    } else {
      world_rim_col = (Vector3){0.16f, 0.22f, 0.38f};
    }

    int fl_active_int = (current_input.flashlight_active & 1) ? 1 : 0;
    Vector3 fl_pos = Vector3Subtract(camera.position, Vector3Scale(vis_cam_fwd, 0.20f));
    fl_pos = Vector3Add(fl_pos, Vector3Scale(flat_right, 0.12f));
    fl_pos.y -= 0.06f;
    Vector3 fl_dir = vis_cam_fwd;
    Vector3 fl_col = (Vector3){ 1.30f, 1.26f, 1.18f };

    float muz_int = (muzzle_flash_timer > 0.0f) ? (muzzle_flash_timer / 0.08f) : 0.0f;
    Vector3 muz_pos = (cur_wp == 1 && has_sayori_model)
        ? Vector3Transform((Vector3){ 0.0f, 0.0455f, -0.1721f }, gunWorldMat)
        : Vector3Add(camera.position, Vector3Scale(vis_cam_fwd, 0.55f));
    Vector3 muz_col = (Vector3){ 2.6f, 1.95f, 0.90f };

    SetShaderValue(cel_shader, cel_light_dir_loc, &world_light_dir, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_light_col_loc, &world_light_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_amb_col_loc, &world_amb_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_gnd_amb_loc, &world_gnd_amb, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_view_pos_loc, &world_view_pos, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_rim_pow_loc, &world_rim_pow, SHADER_UNIFORM_FLOAT);
    SetShaderValue(cel_shader, cel_rim_col_loc, &world_rim_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_metal_gloss_loc, &world_metal_gloss, SHADER_UNIFORM_FLOAT);
    SetShaderValue(cel_shader, cel_fl_active_loc, &fl_active_int, SHADER_UNIFORM_INT);
    SetShaderValue(cel_shader, cel_fl_pos_loc, &fl_pos, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_fl_dir_loc, &fl_dir, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_fl_col_loc, &fl_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_muz_int_loc, &muz_int, SHADER_UNIFORM_FLOAT);
    SetShaderValue(cel_shader, cel_muz_pos_loc, &muz_pos, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_muz_col_loc, &muz_col, SHADER_UNIFORM_VEC3);
    int shadow_slot = 10;
    float shadow_texel = 1.0f / (float)SHADOW_MAP_RES;
    if (use_dir_shadows) {
      rlActiveTextureSlot(shadow_slot);
      rlEnableTexture(shadow_map.depth.id);
      rlActiveTextureSlot(0);
    }

    SetShaderValue(cel_shader, cel_fog_col_loc, &world_fog_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_fog_sun_loc, &world_fog_sun, SHADER_UNIFORM_VEC3);
    SetShaderValue(cel_shader, cel_fog_den_loc, &world_fog_den, SHADER_UNIFORM_FLOAT);
    SetShaderValue(cel_shader, cel_sh_map_loc, &shadow_slot, SHADER_UNIFORM_INT);
    SetShaderValueMatrix(cel_shader, cel_light_vp_loc, lightVP);
    SetShaderValue(cel_shader, cel_sh_en_loc, &use_dir_shadows, SHADER_UNIFORM_INT);
    SetShaderValue(cel_shader, cel_sh_soft_loc, &current_input.soft_shadows, SHADER_UNIFORM_INT);
    SetShaderValue(cel_shader, cel_sh_texel_loc, &shadow_texel, SHADER_UNIFORM_FLOAT);

    SetShaderValue(dyn_light_shader, dyn_view_pos_loc, &world_view_pos, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_sun_dir_loc, &world_light_dir, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_sun_col_loc, &world_light_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_amb_col_loc, &world_amb_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_gnd_amb_loc, &world_gnd_amb, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_fl_active_loc, &fl_active_int, SHADER_UNIFORM_INT);
    SetShaderValue(dyn_light_shader, dyn_fl_pos_loc, &fl_pos, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_fl_dir_loc, &fl_dir, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_fl_col_loc, &fl_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_muz_int_loc, &muz_int, SHADER_UNIFORM_FLOAT);
    SetShaderValue(dyn_light_shader, dyn_muz_pos_loc, &muz_pos, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_muz_col_loc, &muz_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_fog_col_loc, &world_fog_col, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_fog_sun_loc, &world_fog_sun, SHADER_UNIFORM_VEC3);
    SetShaderValue(dyn_light_shader, dyn_fog_den_loc, &world_fog_den, SHADER_UNIFORM_FLOAT);
    SetShaderValue(dyn_light_shader, dyn_rain_loc, &current_input.rain_intensity, SHADER_UNIFORM_FLOAT);
    SetShaderValue(dyn_light_shader, dyn_sh_map_loc, &shadow_slot, SHADER_UNIFORM_INT);
    SetShaderValueMatrix(dyn_light_shader, dyn_light_vp_loc, lightVP);
    SetShaderValue(dyn_light_shader, dyn_sh_en_loc, &use_dir_shadows, SHADER_UNIFORM_INT);
    SetShaderValue(dyn_light_shader, dyn_sh_soft_loc, &current_input.soft_shadows, SHADER_UNIFORM_INT);
    SetShaderValue(dyn_light_shader, dyn_sh_texel_loc, &shadow_texel, SHADER_UNIFORM_FLOAT);

    int flat_norm_world = 1;
    SetShaderValue(dyn_light_shader, dyn_flat_norm_loc, &flat_norm_world, SHADER_UNIFORM_INT);

    if (is_arena_mode >= 2 && has_world3d_model) {
      Matrix matView = rlGetMatrixModelview();
      Matrix matProj = rlGetMatrixProjection();
      Matrix matVP = MatrixMultiply(matView, matProj);
      Frustum frustum = ExtractFrustum(matVP);

      for (int m = 0; m < world3DModel.meshCount; m++) {
        if (world3d_mesh_boxes != NULL && !FrustumContainsBox(frustum, world3d_mesh_boxes[m])) {
          continue;
        }
        DrawMesh(world3DModel.meshes[m], world3DModel.materials[world3DModel.meshMaterial[m]], world3DModel.transform);
      }
    } else if (dynamic_map != NULL) {
      for (int l = 0; l < map_layers; l++) {
        for (int z = 0; z < map_height; z++) {
          for (int x = 0; x < map_width; x++) {
            int tile =
                dynamic_map[(l * map_height * map_width) + (z * map_width) + x];
            if (tile > 0) {
              int tex_idx = tile - 1;
              if (tex_idx < 0)
                tex_idx = 0;
              if (tex_idx > 8)
                tex_idx = 8;

              cubeModel.materials[0].maps[MATERIAL_MAP_DIFFUSE].texture =
                  wall_textures[tex_idx];
              DrawModel(cubeModel,
                        (Vector3){x * 2.0f, l * 2.0f + 1.0f, z * 2.0f}, 1.0f,
                        WHITE);
            }
          }
        }
      }

      floorModel.materials[0].maps[MATERIAL_MAP_DIFFUSE].texture = floor_tex;
      for (int z = 0; z < map_height; z++) {
        for (int x = 0; x < map_width; x++) {
          DrawModel(floorModel, (Vector3){x * 2.0f, -0.5f, z * 2.0f}, 1.0f,
                    WHITE);
        }
      }
    }

    // sprites
    for (int i = 0; i < num_static_sprites; i++) {
      if (static_sprites[i].state >= 0) {
        int type = static_sprites[i].type;
        if (type >= 0 && type < 16) {
          Vector3 pos = {static_sprites[i].x, static_sprites[i].y + 1.0f,
                         static_sprites[i].z};
          DrawBillboard(camera, sprite_tex[type], pos, 2.0f, WHITE);
        }

        if (type == 0 || type == 6 || type == 7 || type == 8 || type == 11 ||
            type == 12 || type >= 13) {
          float dist_sq = (current_cam.x - static_sprites[i].x) *
                              (current_cam.x - static_sprites[i].x) +
                          (current_cam.z - static_sprites[i].z) *
                              (current_cam.z - static_sprites[i].z);
          if (dist_sq < 0.36f) { // 0.6f * 0.6f
            static_sprites[i].state = -1;
            SendEvent(1, static_sprites[i].type); // pickup
          }
        }
      }
    }

    // projectile update and 3D billboard
    for (int p = 0; p < MAX_PROJECTILES; p++) {
      if (projectiles[p].active) {
        projectiles[p].pos = Vector3Add(projectiles[p].pos,
                                        Vector3Scale(projectiles[p].dir, projectiles[p].speed * dt));
        
        int bx = (int)roundf(projectiles[p].pos.x / 2.0f);
        int bz = (int)roundf(projectiles[p].pos.z / 2.0f);
        int layer = (int)floorf(projectiles[p].pos.y / 2.0f);
        if (GetBlock(bx, layer, bz) > 0) {
          projectiles[p].active = 0;
          continue;
        }

        if (!projectiles[p].from_player) {
          float p_dist_sq = (projectiles[p].pos.x - camera.position.x) * (projectiles[p].pos.x - camera.position.x) +
                            (projectiles[p].pos.y - camera.position.y) * (projectiles[p].pos.y - camera.position.y) +
                            (projectiles[p].pos.z - camera.position.z) * (projectiles[p].pos.z - camera.position.z);
          if (p_dist_sq < 0.4f) {
            projectiles[p].active = 0;
            Vector3 incoming = Vector3Scale(projectiles[p].dir, -1.0f);
            float world_angle_deg = atan2f(incoming.z, incoming.x) * RAD2DEG;
            int angle_encoded = (int)roundf(world_angle_deg);
            stress_level = Clamp(stress_level + 0.38f, 0.0f, 1.0f);
            stress_decay_delay = fmaxf(stress_decay_delay, 2.5f);
            heart_rate_bpm = fminf(175.0f, heart_rate_bpm + 26.0f);
            SendEvent(12, angle_encoded);
            continue;
          } else if (p_dist_sq < 6.25f && !projectiles[p].near_miss_triggered) {
            projectiles[p].near_miss_triggered = 1;
            stress_level = Clamp(stress_level + 0.16f, 0.0f, 1.0f);
            stress_decay_delay = fmaxf(stress_decay_delay, 2.2f);
            heart_rate_bpm = fminf(175.0f, heart_rate_bpm + 10.0f);
            cam_recoil_pitch_spring.vel += 10.0f;
            lag_roll.vel += ((GetRandomValue(0, 1) == 0) ? -14.0f : +14.0f);
          }
        }

        int t_idx = projectiles[p].tex_idx;
        if (t_idx >= 0 && t_idx < 16) {
          DrawBillboard(camera, sprite_tex[t_idx], projectiles[p].pos, 0.5f, WHITE);
        }
      }
    }

    int flat_norm_char = 0;
    SetShaderValue(dyn_light_shader, dyn_flat_norm_loc, &flat_norm_char, SHADER_UNIFORM_INT);

    float char_rim_pow = 0.12f;
    SetShaderValue(cel_shader, cel_rim_pow_loc, &char_rim_pow, SHADER_UNIFORM_FLOAT);
    for (int i = 0; i < num_enemies; i++) {
      if (enemies[i].state >= 0) {
        if (enemies[i].state < 3) {
          enemies[i].move_timer += GetFrameTime();
          if (enemies[i].move_timer > 1.0f / 30.0f) {
            enemies[i].anim_frame++;
            enemies[i].move_timer = 0.0f;
          }
          if (guyAnimsCount > 0) {
            int max_frames = guyAnims[0].keyframeCount;
            if (enemies[i].anim_frame >= max_frames)
              enemies[i].anim_frame = 0;
            UpdateModelAnimation(guyModel, guyAnims[0], enemies[i].anim_frame);
          }
        }

        float edx = camera.position.x - enemies[i].x;
        float edz = camera.position.z - enemies[i].z;
        float angle = atan2f(edx, edz) * RAD2DEG;

        Vector3 pos = {enemies[i].x, enemies[i].y, enemies[i].z};
        
        Color tint = WHITE;
        float model_scale = 0.5f;

        // TODO: remove debug colores
        if (enemies[i].type == 1 || enemies[i].type == 9) { // yuritler
          tint = (Color){255, 200, 50, 255};
          model_scale = 0.65f;
        } else if (enemies[i].type == 2) {
          tint = (Color){200, 40, 40, 255};
        } else if (enemies[i].type == 3) {
          tint = (Color){50, 160, 240, 255};
        }

        if (enemies[i].state >= 3) {
          tint = GRAY;
        }

        DrawModelEx(guyModel, pos, (Vector3){0, 1, 0}, angle,
                    (Vector3){model_scale, model_scale, model_scale}, tint);
      }
    }

    bool    mag_ui_valid  = false;
    Vector2 mag_ui_screen = { 0.0f, 0.0f };

    if (has_sayori_model && (is_arena_mode >= 2 || cur_wp == 1)) {
      Matrix bodyMat = MatrixMultiply(
          MatrixRotateY(body_yaw_rad),
          MatrixTranslate(body_pos.x, body_pos.y, body_pos.z)
      );
      Matrix invBodyMat = MatrixInvertRigid(bodyMat);

      if (sayori_anim.keyframePoses && sayori_anim.keyframePoses[0]) {
        for (int b = 0; b < (int)sayori_anim.boneCount; b++) {
          sayori_anim.keyframePoses[0][b] = sayoriModel.skeleton.bindPose[b];
          if (b < 256 && (spine_state.accum_rot[b].w != 1.0f || spine_state.accum_rot[b].x != 0.0f ||
                          spine_state.accum_rot[b].y != 0.0f || spine_state.accum_rot[b].z != 0.0f ||
                          b == s_upper_body || b == s_upper_body2)) {
            sayori_anim.keyframePoses[0][b].translation = spine_state.posed_pos[b];
            sayori_anim.keyframePoses[0][b].rotation = QuaternionMultiply(spine_state.accum_rot[b], sayoriModel.skeleton.bindPose[b].rotation);
          }
        }

        float hip_twist_y = sinf(gait_cycle) * (3.5f * DEG2RAD) * gait_weight;
        float stair_pelvic_roll = cosf(gait_cycle) * (3.8f * DEG2RAD) * fabsf(stair_grade) * gait_weight;
        float pelvic_tilt_z = cosf(gait_cycle) * (2.0f * DEG2RAD) * gait_weight + stair_pelvic_roll;
        if (s_lower_body >= 0) {
          Quaternion q_pelvis = QuaternionMultiply(
            QuaternionFromAxisAngle((Vector3){0, 1, 0}, hip_twist_y),
            QuaternionFromAxisAngle((Vector3){0, 0, 1}, pelvic_tilt_z)
          );
          sayori_anim.keyframePoses[0][s_lower_body].rotation = QuaternionMultiply(
            sayoriModel.skeleton.bindPose[s_lower_body].rotation, q_pelvis
          );
        }

        float L1 = 0.4106f;
        float L2 = 0.3904f;
        float hip_y = 0.8955f;
        float ankle_y = 0.0980f;

        float actual_speed = sqrtf(player_vx * player_vx + player_vz * player_vz);
        float sprint_t = 0.0f;
        if (actual_speed > 3.8f) {
          sprint_t = fminf(1.0f, (actual_speed - 3.8f) / 2.47f);
        }

        float base_reach = Lerp(0.30f, 0.40f, sprint_t);
        float base_push = Lerp(0.24f, 0.32f, sprint_t);
        float base_lift = Lerp(0.08f, 0.13f, sprint_t);
        if (wants_crouch) {
          base_reach = 0.20f;
          base_push = 0.16f;
          base_lift = 0.045f;
        }

        float stair_stride_scale = Lerp(1.0f, 0.78f, terrain.stair_factor * Clamp(terrain.step_height / 0.28f, 0.0f, 1.0f));
        float slope_stride_scale = Lerp(1.0f, 0.86f, Clamp(fabsf(terrain.slope_angle) / 0.65f, 0.0f, 1.0f));
        float terrain_stride_scale = fminf(stair_stride_scale, slope_stride_scale);
        base_reach *= terrain_stride_scale;
        base_push  *= terrain_stride_scale;

        float stride_reach = base_reach * gait_weight;
        float stride_push = base_push * gait_weight;
        float lift_max = base_lift * gait_weight * swing_settle;

        float base_strafe_reach = 0.14f * strafe_intensity;
        float base_strafe_push  = 0.10f * strafe_intensity;
        float strafe_reach = base_strafe_reach * gait_weight;
        float strafe_push  = base_strafe_push  * gait_weight;

        static float sm_ground_l = 0.0f;
        static float sm_ground_r = 0.0f;
        static Vector3 sm_foot_n[2] = { { 0.0f, 1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
        float leg_ground_world_y[2] = { smoothed_cam_y - crouch_drop, smoothed_cam_y - crouch_drop };

        static int stair_lead_foot = 0; // 0: left, 1: right
        if (is_moving) {
          float g_sin = sinf(gait_cycle);
          if (g_sin > 0.25f) stair_lead_foot = 0;
          else if (g_sin < -0.25f) stair_lead_foot = 1;
        }

        Vector3 pos_hip_l = {0}, pos_knee_l = {0};
        Vector3 pos_hip_r = {0}, pos_knee_r = {0};

        for (int leg = 0; leg < 2; leg++) {
          int hip_b = (leg == 0) ? s_hip_l : s_hip_r;
          int knee_b = (leg == 0) ? s_knee_l : s_knee_r;
          int ankle_b = (leg == 0) ? s_ankle_l : s_ankle_r;
          int toe_b = (leg == 0) ? s_toe_l : s_toe_r;
          if (hip_b < 0 || knee_b < 0 || ankle_b < 0) continue;

          float phi = (leg == 0) ? gait_cycle : (gait_cycle + PI);
          float phi_wrap = fmodf(phi, 2.0f * PI);
          if (phi_wrap < 0.0f) phi_wrap += 2.0f * PI;
          const float phi_toe_off = 1.15f * PI;
          bool in_stance = (phi_wrap < phi_toe_off);

          float dz_raw, dx_raw, lift_raw, ankle_tilt_deg;
          GetBiomechanicalFootTrajectory(phi, stride_reach, stride_push, lift_max,
                                         strafe_reach, strafe_push,
                                         &dz_raw, &dx_raw, &lift_raw, &ankle_tilt_deg);

          if (terrain.stair_factor > 0.15f) {
            if (stair_grade > 0.10f) {
              if (in_stance) {
                float u = phi_wrap / phi_toe_off;
                if (u > 0.65f) {
                  float peel_t = (u - 0.65f) / 0.35f;
                  ankle_tilt_deg -= stair_grade * terrain.stair_factor * 14.0f * (peel_t * peel_t);
                }
              }
            } else if (stair_grade < -0.10f) {
              if (in_stance) {
                float u = phi_wrap / phi_toe_off;
                if (u < 0.28f) {
                  float roll_t = u / 0.28f;
                  ankle_tilt_deg = Lerp(-15.0f * (-stair_grade) * terrain.stair_factor, 0.0f, roll_t * (2.0f - roll_t));
                }
              } else {
                ankle_tilt_deg = -15.0f * (-stair_grade) * terrain.stair_factor;
              }
            }
          }

          if (!is_moving && (fabsf(stair_grade) > 0.10f || terrain.slope_factor > 0.20f)) {
            float stagger_mag = 0.16f * Clamp(fmaxf(fabsf(stair_grade), terrain.slope_factor * 0.7f), 0.0f, 1.0f) * (1.0f - gait_weight * 0.5f);
            bool is_lead = (leg == stair_lead_foot);
            float leg_stagger = is_lead ? +stagger_mag : -stagger_mag;
            if (stair_grade < 0.0f) leg_stagger = -leg_stagger;
            dz_raw += leg_stagger;
          }

          float lat_x = (leg == 0) ? (0.0789f + dx_raw) : (-0.0789f + dx_raw);
          Vector3 foot_local_heel = { lat_x, 0.0f, dz_raw };
          Vector3 foot_local_toe  = { lat_x, 0.0f, dz_raw + 0.115f };
          Vector3 foot_world_heel = Vector3Transform(foot_local_heel, bodyMat);
          Vector3 foot_world_toe  = Vector3Transform(foot_local_toe,  bodyMat);

          float ground_y = body_y + crouch_drop + pelvis_drop_terrain - pelvis_bob;
          Vector3 foot_normal = { 0.0f, 1.0f, 0.0f };
          float obstacle_dy = 0.0f;

          if (is_arena_mode >= 2) {
            GroundSample gs_heel = GetGroundSample(foot_world_heel.x, foot_world_heel.z, current_cam.y, 0.62f);
            GroundSample gs_toe  = GetGroundSample(foot_world_toe.x,  foot_world_toe.z,  current_cam.y, 0.62f);

            if (gs_heel.valid && gs_toe.valid) {
              float th_diff = gs_toe.y - gs_heel.y;
              if (fabsf(th_diff) > 0.045f && fabsf(th_diff) < 0.50f && gs_heel.normal.y > 0.94f && gs_toe.normal.y > 0.94f) {
                if (th_diff > 0.0f) {
                  ground_y = (!in_stance || stair_grade > 0.05f) ? gs_toe.y : gs_heel.y;
                  foot_normal = (ground_y == gs_toe.y) ? gs_toe.normal : gs_heel.normal;
                } else {
                  ground_y = in_stance ? gs_heel.y : Lerp(gs_heel.y, gs_toe.y, 0.5f);
                  foot_normal = gs_heel.normal;
                }
              } else {
                ground_y = 0.55f * gs_heel.y + 0.45f * gs_toe.y;
                foot_normal = Vector3Normalize(Vector3Add(gs_heel.normal, gs_toe.normal));
              }
            } else if (gs_heel.valid) {
              ground_y = gs_heel.y;
              foot_normal = gs_heel.normal;
            } else if (gs_toe.valid) {
              ground_y = gs_toe.y;
              foot_normal = gs_toe.normal;
            }

            if (!in_stance && gait_weight > 0.05f) {
              float obs_dz = dz_raw + ((terrain.grade >= -0.05f) ? 0.14f : -0.06f);
              Vector3 obs_world = Vector3Transform((Vector3){ lat_x, 0.0f, obs_dz }, bodyMat);
              GroundSample gs_obs = GetGroundSample(obs_world.x, obs_world.z, current_cam.y, 0.65f);
              if (gs_obs.valid) {
                obstacle_dy = Clamp(gs_obs.y - ground_y, 0.0f, 0.45f);
              }
            }
          }

          leg_ground_world_y[leg] = ground_y;

          if (!in_stance) {
            float s = (phi_wrap - phi_toe_off) / (2.0f * PI - phi_toe_off);
            float lift_curve = (s < 0.5f) ? powf(sinf(s * PI), 0.85f) : powf(sinf(s * PI), 1.25f);
            float stair_lift_add = fmaxf(terrain.step_height * terrain.stair_factor * 0.72f, obstacle_dy * 0.88f);
            float hill_lift_add  = (terrain.slope_angle > 0.08f) ? (Clamp(terrain.slope_angle, 0.0f, 0.70f) * 0.085f) : 0.0f;
            float dyn_lift_max = Clamp(base_lift + stair_lift_add + hill_lift_add, 0.045f, 0.30f) * gait_weight * swing_settle;
            lift_raw = dyn_lift_max * lift_curve;
          }

          float ground_scale = (is_moving || crouch_lerp > 0.02f || fabsf(stair_grade) > 0.08f || terrain.slope_factor > 0.10f) ? 1.0f : 0.85f;
          float raw_delta = Clamp(ground_y - body_pos.y, -0.48f, 0.52f) * ground_scale;

          float *sm_ground = (leg == 0) ? &sm_ground_l : &sm_ground_r;
          float g_track_rate = (raw_delta > *sm_ground) ? 30.0f : (in_stance ? 24.0f : 18.0f);
          *sm_ground = Lerp(*sm_ground, raw_delta, fminf(1.0f, g_track_rate * dt));

          sm_foot_n[leg] = Vector3Normalize(Vector3Lerp(sm_foot_n[leg], foot_normal, fminf(1.0f, 16.0f * dt)));

          float target_y = ankle_y + (*sm_ground) + lift_raw;
          float dy = target_y - hip_y;
          float dz = dz_raw;

          float h_pitch, k_pitch, a_pitch;
          SolveAnatomicalLegIK(dy, dz, L1, L2, &h_pitch, &k_pitch, &a_pitch);

          Vector3 n_loc = TransformDirByMatrix(sm_foot_n[leg], invBodyMat);
          float slope_pitch = Clamp(atan2f(n_loc.z, fmaxf(n_loc.y, 0.25f)), -34.0f * DEG2RAD, 34.0f * DEG2RAD);
          float slope_roll  = Clamp(atan2f(-n_loc.x, fmaxf(n_loc.y, 0.25f)), -20.0f * DEG2RAD, 20.0f * DEG2RAD);
          float stance_w = Clamp(1.0f - (lift_raw / 0.045f), 0.0f, 1.0f);

          a_pitch += (ankle_tilt_deg * DEG2RAD) * gait_weight + slope_pitch * stance_w;
          float a_roll = slope_roll * stance_w;

          Vector3 H_bind = sayoriModel.skeleton.bindPose[hip_b].translation;
          Vector3 K_bind = sayoriModel.skeleton.bindPose[knee_b].translation;
          Vector3 A_bind = sayoriModel.skeleton.bindPose[ankle_b].translation;

          Quaternion H_bind_rot = sayoriModel.skeleton.bindPose[hip_b].rotation;
          Quaternion K_bind_rot = sayoriModel.skeleton.bindPose[knee_b].rotation;
          Quaternion A_bind_rot = sayoriModel.skeleton.bindPose[ankle_b].rotation;

          Vector3 offset_knee = Vector3Subtract(K_bind, H_bind);
          Vector3 offset_ankle = Vector3Subtract(A_bind, K_bind);

          Quaternion q_hip = QuaternionMultiply(H_bind_rot,
              QuaternionMultiply(QuaternionFromAxisAngle((Vector3){0, 0, 1}, -dx_raw * 1.5f),
                                 QuaternionFromAxisAngle((Vector3){1, 0, 0}, h_pitch)));
          Quaternion q_knee = QuaternionMultiply(q_hip, QuaternionFromAxisAngle((Vector3){1, 0, 0}, k_pitch));
          Quaternion q_ankle = QuaternionMultiply(q_knee,
              QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0}, a_pitch),
                                 QuaternionFromAxisAngle((Vector3){0, 0, 1}, a_roll)));

          Vector3 pos_hip = H_bind;
          Vector3 pos_knee = Vector3Add(pos_hip, Vector3RotateByQuaternion(offset_knee, q_hip));
          Vector3 pos_ankle = Vector3Add(pos_knee, Vector3RotateByQuaternion(offset_ankle, q_knee));

          if (leg == 0) { pos_hip_l = pos_hip; pos_knee_l = pos_knee; }
          else { pos_hip_r = pos_hip; pos_knee_r = pos_knee; }

          sayori_anim.keyframePoses[0][hip_b].translation = pos_hip;
          sayori_anim.keyframePoses[0][hip_b].rotation = q_hip;

          sayori_anim.keyframePoses[0][knee_b].translation = pos_knee;
          sayori_anim.keyframePoses[0][knee_b].rotation = q_knee;

          sayori_anim.keyframePoses[0][ankle_b].translation = pos_ankle;
          sayori_anim.keyframePoses[0][ankle_b].rotation = q_ankle;

          if (toe_b >= 0) {
            Vector3 T_bind = sayoriModel.skeleton.bindPose[toe_b].translation;
            Quaternion T_bind_rot = sayoriModel.skeleton.bindPose[toe_b].rotation;
            Vector3 offset_toe = Vector3Subtract(T_bind, A_bind);

            Quaternion q_toe_bend = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -ankle_tilt_deg * DEG2RAD * gait_weight);
            Quaternion q_toe = QuaternionMultiply(q_ankle, QuaternionMultiply(T_bind_rot, q_toe_bend));
            Vector3 pos_toe = Vector3Add(pos_ankle, Vector3RotateByQuaternion(offset_toe, q_ankle));

            sayori_anim.keyframePoses[0][toe_b].translation = pos_toe;
            sayori_anim.keyframePoses[0][toe_b].rotation = q_toe;
          }
        }

        {
          float target_pdrop = 0.0f;
          if (is_arena_mode >= 2 && current_cam.is_grounded) {
            float pelvis_ref_y = smoothed_cam_y - crouch_drop;
            float rel_l = leg_ground_world_y[0] - pelvis_ref_y;
            float rel_r = leg_ground_world_y[1] - pelvis_ref_y;
            float min_rel = fminf(rel_l, rel_r);
            float span = fabsf(rel_l - rel_r);
            target_pdrop = Clamp(fmaxf(0.0f, -min_rel - 0.025f) * 0.55f + fmaxf(0.0f, span - 0.06f) * 0.22f, 0.0f, 0.16f);
          }
          pelvis_drop_terrain = Lerp(pelvis_drop_terrain, target_pdrop, fminf(1.0f, 14.0f * dt));
        }

        if (s_knee_l >= 0 && s_knee_r >= 0 && skirt_cloth_inited) {
          float sim_dt = fminf(dt, 0.033f);
          Vector3 gravity = (Vector3){ 0.0f, -9.81f, 0.0f };

          Quaternion q_pelvis = QuaternionIdentity();
          if (s_lower_body >= 0) {
            q_pelvis = QuaternionMultiply(
              QuaternionFromAxisAngle((Vector3){0, 1, 0}, hip_twist_y),
              QuaternionFromAxisAngle((Vector3){0, 0, 1}, pelvic_tilt_z)
            );
          }
          Vector3 waist_center = (Vector3){ 0.0f, 0.96f, 0.0f };
          for (int c = 0; c < 11; c++) {
            int b0 = s_skirt_bones[c][0];
            if (b0 >= 0) {
              Vector3 bp0 = sayoriModel.skeleton.bindPose[b0].translation;
              Vector3 offset = Vector3Subtract(bp0, waist_center);
              Vector3 rotated_offset = Vector3RotateByQuaternion(offset, q_pelvis);
              skirt_particles_pos[c][0] = Vector3Add(waist_center, rotated_offset);
              skirt_particles_prev[c][0] = skirt_particles_pos[c][0];
            }
          }

          const float damping = 0.88f;
          for (int c = 0; c < 11; c++) {
            for (int l = 1; l < 10; l++) {
              Vector3 p = skirt_particles_pos[c][l];
              Vector3 p_prev = skirt_particles_prev[c][l];
              Vector3 vel = Vector3Scale(Vector3Subtract(p, p_prev), damping);

              Vector3 next_p = Vector3Add(p, vel);
              next_p = Vector3Add(next_p, Vector3Scale(gravity, sim_dt * sim_dt));

              int b = s_skirt_bones[c][l];
              if (b >= 0) {
                Vector3 bp = sayoriModel.skeleton.bindPose[b].translation;
                Vector3 rest_target = Vector3Add(waist_center, Vector3RotateByQuaternion(Vector3Subtract(bp, waist_center), q_pelvis));
                next_p = Vector3Lerp(next_p, rest_target, 0.05f);
              }

              skirt_particles_prev[c][l] = p;
              skirt_particles_pos[c][l] = next_p;
            }
          }

          bool is_crouching = (crouch_lerp > 0.35f);
          for (int iter = 0; iter < 6; iter++) {
            for (int c = 0; c < 11; c++) {
              for (int l = 1; l < 10; l++) {
                float link_u = (float)l / 9.0f;
                float r = is_crouching ? Lerp(0.108f, 0.102f, link_u) : Lerp(0.096f, 0.088f, link_u);
                ResolveThighClothCollision(&skirt_particles_pos[c][l], pos_hip_l, pos_knee_l, r, c, true);
                ResolveThighClothCollision(&skirt_particles_pos[c][l], pos_hip_r, pos_knee_r, r, c, false);
              }
            }

            for (int c = 0; c < 11; c++) {
              for (int l = 1; l < 10; l++) {
                Vector3 p_parent = skirt_particles_pos[c][l - 1];
                Vector3 *p_child = &skirt_particles_pos[c][l];
                Vector3 delta = Vector3Subtract(*p_child, p_parent);
                float dist = Vector3Length(delta);
                float target_len = skirt_vert_len[c][l];
                if (dist > 1e-4f && target_len > 1e-4f) {
                  float diff = (dist - target_len) / dist;
                  *p_child = Vector3Subtract(*p_child, Vector3Scale(delta, diff));
                }
              }
            }

            for (int l = 1; l < 10; l++) {
              for (int c = 0; c < 11; c++) {
                int c_next = (c + 1) % 11;
                Vector3 *p1 = &skirt_particles_pos[c][l];
                Vector3 *p2 = &skirt_particles_pos[c_next][l];
                Vector3 delta = Vector3Subtract(*p2, *p1);
                float dist = Vector3Length(delta);
                float rest_len = skirt_horiz_len[c][l];
                if (rest_len > 1e-4f) {
                  if (dist < rest_len * 0.95f) {
                    float diff = (dist - rest_len * 0.95f) / (dist > 1e-4f ? dist : 1.0f);
                    Vector3 push = Vector3Scale(delta, diff * 0.5f);
                    *p1 = Vector3Add(*p1, push);
                    *p2 = Vector3Subtract(*p2, push);
                  }
                  if (dist > rest_len * 1.30f) {
                    float diff = (dist - rest_len * 1.30f) / (dist > 1e-4f ? dist : 1.0f);
                    Vector3 pull = Vector3Scale(delta, diff * 0.5f);
                    *p1 = Vector3Add(*p1, pull);
                    *p2 = Vector3Subtract(*p2, pull);
                  }
                }
              }
            }
          }

          for (int c = 0; c < 11; c++) {
            for (int l = 0; l < 10; l++) {
              int b = s_skirt_bones[c][l];
              if (b < 0) continue;

              sayori_anim.keyframePoses[0][b].translation = skirt_particles_pos[c][l];

              if (l < 9) {
                int next_b = s_skirt_bones[c][l + 1];
                if (next_b >= 0) {
                  Vector3 v_bind = Vector3Subtract(sayoriModel.skeleton.bindPose[next_b].translation, sayoriModel.skeleton.bindPose[b].translation);
                  Vector3 v_cur = Vector3Subtract(skirt_particles_pos[c][l + 1], skirt_particles_pos[c][l]);
                  Quaternion q_align = QuaternionFromVector3ToVector3(Vector3Normalize(v_bind), Vector3Normalize(v_cur));
                  sayori_anim.keyframePoses[0][b].rotation = QuaternionMultiply(q_align, sayoriModel.skeleton.bindPose[b].rotation);
                }
              } else {
                int prev_b = s_skirt_bones[c][l - 1];
                if (prev_b >= 0) sayori_anim.keyframePoses[0][b].rotation = sayori_anim.keyframePoses[0][prev_b].rotation;
              }
            }
          }
        }

        if (cur_wp == 1) {
          bool is_crouching = (crouch_lerp > 0.35f);
          Vector3 arm_base_r = (s_chain_r.arm >= 0 && s_chain_r.arm < 256) ? spine_state.posed_pos[s_chain_r.arm] : sayoriModel.skeleton.bindPose[s_chain_r.arm].translation;
          Vector3 sh_base_r  = (s_chain_r.sh >= 0 && s_chain_r.sh < 256)   ? spine_state.posed_pos[s_chain_r.sh]  : sayoriModel.skeleton.bindPose[s_chain_r.sh].translation;
          Vector3 arm_base_l = (s_chain_l.arm >= 0 && s_chain_l.arm < 256) ? spine_state.posed_pos[s_chain_l.arm] : sayoriModel.skeleton.bindPose[s_chain_l.arm].translation;
          Vector3 sh_base_l  = (s_chain_l.sh >= 0 && s_chain_l.sh < 256)   ? spine_state.posed_pos[s_chain_l.sh]  : sayoriModel.skeleton.bindPose[s_chain_l.sh].translation;
          Quaternion q_spine = (s_upper_body2 >= 0 && s_upper_body2 < 256) ? spine_state.accum_rot[s_upper_body2] : QuaternionIdentity();

          Vector3 chest_center = (s_upper_body2 >= 0 && s_upper_body2 < 256)
              ? spine_state.posed_pos[s_upper_body2]
              : sayoriModel.skeleton.bindPose[s_upper_body2].translation;
          chest_center.y += 0.02f;
          chest_center.z -= 0.025f;

          float jog_blend = sprint_sul_t;
          float cur_slide_state = fmaxf(slide_blowback, slide_lock_lerp);
          float cur_slide_back  = 0.038f * cur_slide_state + 0.0175f * m1911_inspect.press_pull_t + 0.012f * m1911_reload.slide_override;
          Matrix cur_gunToModel = MatrixMultiply(gunWorldMat, invBodyMat);
          SolveSayoriWorldArmIK(&sayori_anim, sayoriModel, invBodyMat, gunWorldMat, gunAnchor, &s_chain_r, true,  wall_lift_t, is_crouching, current_cam.pitch,
                                arm_base_r, sh_base_r, q_spine, chest_center, 0.0f, 0.0f, 0.0f, 0.0f, &m1911_inspect, &m1911_reload, cur_slide_back, dt);
          SolveSayoriWorldArmIK(&sayori_anim, sayoriModel, invBodyMat, gunWorldMat, gunAnchor, &s_chain_l, false, wall_lift_t, is_crouching, current_cam.pitch,
                                arm_base_l, sh_base_l, q_spine, chest_center, support_shear_z.pos, support_shear_yaw.pos, jog_blend, gait_cycle, &m1911_inspect, &m1911_reload, cur_slide_back, dt);

          SayoriGripDynamics grip_dynamics = { 0 };
          float ads_grip_t = ads_eff * (1.0f - Clamp(wall_lift_t, 0.0f, 1.0f));
          float symp_t = trigger_travel * (1.0f - ads_grip_t * 0.35f);
          float shock_norm = Clamp(grip_shock_timer / 0.035f, 0.0f, 1.0f);
          float clamp_norm = Clamp(grip_reflex_spring.pos * 0.045f, 0.0f, 9.0f);

          float grip_suppression = 1.0f - fmaxf(sprint_sul_t, fmaxf(m1911_inspect.active_blend, m1911_reload.active_blend));
          if (grip_suppression > 0.001f) {
            float jitter_mag = (ads_steady_timer > 0.4f) ? (Clamp((ads_steady_timer - 0.4f) / 1.5f, 0.0f, 1.0f) * (0.45f + 0.35f * pulse_norm)) : 0.0f;
            float micro_jitter = sinf((float)GetTime() * 18.0f) * jitter_mag + global_stress_trem.y * 0.45f;

            grip_dynamics.r_flex_add = (3.0f * ads_grip_t + 2.8f * symp_t - 4.0f * shock_norm + clamp_norm + micro_jitter) * grip_suppression;
            grip_dynamics.r_adduct_add = (1.2f * ads_grip_t + 0.8f * symp_t + 0.5f * clamp_norm) * grip_suppression;
            grip_dynamics.r_thumb_clamp = (2.5f * ads_grip_t - 3.0f * shock_norm + 0.8f * clamp_norm) * grip_suppression;
            grip_dynamics.trigger_kick = (-8.0f * shock_norm + 1.5f * clamp_norm) * grip_suppression;

            grip_dynamics.l_wrap_add = (5.5f * ads_grip_t - 5.5f * shock_norm + 1.25f * clamp_norm + micro_jitter * 1.2f) * grip_suppression;
            grip_dynamics.l_thumb_press = (4.0f * ads_grip_t - 2.5f * shock_norm + clamp_norm) * grip_suppression;
          }

          ApplySayoriHandGrip(&sayori_anim, sayoriModel, s_chain_r.wrist, s_chain_l.wrist,
                              &s_fingers_r, &s_fingers_l, cur_wp, trigger_travel, wall_lift_t, (k_shift || was_sprint_active || sprint_sul_t > 0.35f), jog_blend, &m1911_inspect,
                              &m1911_reload, &grip_dynamics, cur_gunToModel, cur_slide_back);
        } else {
          if (s_arm_l >= 0) sayori_anim.keyframePoses[0][s_arm_l].rotation = QuaternionMultiply(sayori_anim.keyframePoses[0][s_arm_l].rotation, QuaternionFromAxisAngle((Vector3){0, 0, 1}, -70.0f * DEG2RAD));
          if (s_arm_r >= 0) sayori_anim.keyframePoses[0][s_arm_r].rotation = QuaternionMultiply(sayori_anim.keyframePoses[0][s_arm_r].rotation, QuaternionFromAxisAngle((Vector3){0, 0, 1}, 70.0f * DEG2RAD));
        }

        UpdateModelAnimation(sayoriModel, sayori_anim, 0);
      }

      float body_rim_pow = 0.08f;
      float body_metal_gloss = 0.0f;
      SetShaderValue(cel_shader, cel_rim_pow_loc, &body_rim_pow, SHADER_UNIFORM_FLOAT);
      SetShaderValue(cel_shader, cel_metal_gloss_loc, &body_metal_gloss, SHADER_UNIFORM_FLOAT);
      for (int m = 0; m < sayoriModel.meshCount; m++) {
        bool is_head = (m <= 14 || (m >= 17 && m <= 20) || m >= 31);
        if (is_head) continue;
        DrawMesh(sayoriModel.meshes[m], sayoriModel.materials[sayoriModel.meshMaterial[m]], bodyMat);
      }

      UpdateAndDrawM1911WorldFX(dt, camera, dyn_light_shader, dyn_flat_norm_loc,
                                casing_mesh, &casing_mat, mag_mesh, mag_base_mesh, &mag_mat,
                                smoke_puff_tex, world_amb_col, world_light_col, muz_int);

      if (cur_wp == 1) {
        if (has_m1911_anim) {
          for (int b = 0; b < (int)m1911_anim.boneCount; b++) {
            m1911_anim.keyframePoses[0][b] = weaponModels[1].skeleton.bindPose[b];
          }
          float slide_state = fmaxf(slide_blowback, slide_lock_lerp);
          float eff_slide_back = 0.038f * slide_state + 0.0175f * m1911_inspect.press_pull_t + 0.012f * m1911_reload.slide_override;
          if (m1911_b_slide < m1911_anim.boneCount) {
            m1911_anim.keyframePoses[0][m1911_b_slide].translation.z += eff_slide_back;
          }
          if (m1911_b_slide_stop < m1911_anim.boneCount) {
            m1911_anim.keyframePoses[0][m1911_b_slide_stop].rotation =
                QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-15.0f * slide_lock_lerp) * DEG2RAD);
          }
          if (m1911_b_hammer < m1911_anim.boneCount) {
            float hammer_deg = (48.0f + 7.0f * slide_state + 4.5f * m1911_inspect.press_pull_t) * (1.0f - 0.85f * dry_fire_hammer_t);
            m1911_anim.keyframePoses[0][m1911_b_hammer].rotation =
                QuaternionFromAxisAngle((Vector3){1, 0, 0}, hammer_deg * DEG2RAD);
          }
          if (m1911_b_trigger < m1911_anim.boneCount) {
            m1911_anim.keyframePoses[0][m1911_b_trigger].translation.z += 0.0035f * trigger_travel;
          }
          if (m1911_b_magazine < m1911_anim.boneCount) {
            m1911_anim.keyframePoses[0][m1911_b_magazine].translation = Vector3Add(
                m1911_anim.keyframePoses[0][m1911_b_magazine].translation,
                m1911_reload.mag_pos_add
            );
            if (fabsf(m1911_reload.mag_rot_deg.x) > 0.01f ||
                fabsf(m1911_reload.mag_rot_deg.y) > 0.01f ||
                fabsf(m1911_reload.mag_rot_deg.z) > 0.01f) {
              Quaternion q_mag_extra = QuaternionFromEuler(
                  m1911_reload.mag_rot_deg.x * DEG2RAD,
                  m1911_reload.mag_rot_deg.y * DEG2RAD,
                  m1911_reload.mag_rot_deg.z * DEG2RAD
              );
              m1911_anim.keyframePoses[0][m1911_b_magazine].rotation = QuaternionMultiply(
                  q_mag_extra,
                  m1911_anim.keyframePoses[0][m1911_b_magazine].rotation
              );
            }
            float ms = m1911_reload.mag_scale;
            m1911_anim.keyframePoses[0][m1911_b_magazine].scale = (Vector3){ ms, ms, ms };
          }
          if (m1911_b_grip_safety < m1911_anim.boneCount) {
            m1911_anim.keyframePoses[0][m1911_b_grip_safety].rotation =
                QuaternionFromAxisAngle((Vector3){1, 0, 0}, 5.0f * DEG2RAD);
          }
          if (m1911_b_barrel < m1911_anim.boneCount) {
            float brl_pull = slide_state + 0.55f * m1911_inspect.press_pull_t;
            m1911_anim.keyframePoses[0][m1911_b_barrel].translation.z += 0.0030f * brl_pull;
            m1911_anim.keyframePoses[0][m1911_b_barrel].rotation =
                QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-1.3f * brl_pull) * DEG2RAD);
          }
          if (m1911_b_thumb_safety < m1911_anim.boneCount) {
            m1911_anim.keyframePoses[0][m1911_b_thumb_safety].rotation =
                QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-22.0f * m1911_inspect.safety_check_t) * DEG2RAD);
          }
          UpdateModelAnimation(weaponModels[1], m1911_anim, 0);
        }

        float gun_rim_pow = 0.09f;
        float gun_metal_gloss = 0.72f;
        SetShaderValue(cel_shader, cel_rim_pow_loc, &gun_rim_pow, SHADER_UNIFORM_FLOAT);
        SetShaderValue(cel_shader, cel_metal_gloss_loc, &gun_metal_gloss, SHADER_UNIFORM_FLOAT);
        Matrix gunDrawMat = (fabsf(wp_scale - 1.0f) > 1e-4f)
            ? MatrixMultiply(MatrixScale(wp_scale, wp_scale, wp_scale), gunWorldMat)
            : gunWorldMat;
        for (int m = 0; m < weaponModels[1].meshCount; m++) {
          DrawMesh(weaponModels[1].meshes[m], weaponModels[1].materials[weaponModels[1].meshMaterial[m]], gunDrawMat);
        }

        if (m1911_reload.mag_check_ui_alpha > 0.01f) {
          Vector3 mag_local_ctr = Vector3Add((Vector3){ 0.0f, -0.028f, +0.006f }, m1911_reload.mag_pos_add);
          Vector3 mag_world_ctr = Vector3Transform(mag_local_ctr, gunDrawMat);
          Vector3 to_mag = Vector3Subtract(mag_world_ctr, camera.position);
          if (Vector3DotProduct(to_mag, cam_fwd_n) > 0.02f) {
            mag_ui_screen = GetWorldToScreenEx(mag_world_ctr, camera, final_target.texture.width, final_target.texture.height);
            mag_ui_valid = true;
          }
        }
      }
    }

    EndMode3D();

    if (!(cur_wp == 1 && has_sayori_model)) {
      Camera3D weapon_cam = {0};
      weapon_cam.position = (Vector3){0.0f, 0.0f, 0.0f};
      weapon_cam.target = (Vector3){0.0f, 0.0f, -1.0f};
      weapon_cam.up = (Vector3){0.0f, 1.0f, 0.0f};
      weapon_cam.fovy = camera.fovy;
      weapon_cam.projection = CAMERA_PERSPECTIVE;

      rlSetClipPlanes(0.02, 100.0);
      BeginMode3D(weapon_cam);
      glad_glClear(0x00000100);

      Vector3 hip_pos = {
          base_hip_x + bob_x + breath_x + lag_trans_x.pos,
          base_hip_y + bob_y + breath_y + lag_trans_y.pos,
          base_hip_z + recoil_offset_z
      };
      Vector3 ads_pos = {
          base_ads_x + (bob_x + breath_x) * 0.15f + lag_trans_x.pos * 0.20f,
          base_ads_y + (bob_y + breath_y) * 0.15f + lag_trans_y.pos * 0.20f,
          base_ads_z + recoil_offset_z
      };
      Vector3 wp_pos = Vector3Lerp(hip_pos, ads_pos, ads_lerp);
      wp_pos.x += global_trem_pos_x;
      wp_pos.y += global_trem_pos_y;

      float wp_pitch = base_pitch + recoil_pitch + lag_pitch.pos + global_trem_pitch;
      float wp_yaw = base_yaw + lag_yaw.pos + global_trem_yaw;
      float wp_roll = base_roll + lag_roll.pos + global_trem_roll;

      Matrix rotX = MatrixRotateX(wp_pitch * DEG2RAD);
      Matrix rotY = MatrixRotateY(wp_yaw * DEG2RAD);
      Matrix rotZ = MatrixRotateZ(wp_roll * DEG2RAD);
      weaponModels[cur_wp].transform = MatrixMultiply(MatrixMultiply(rotX, rotY), rotZ);

      Vector3 wp_light_dir = {0.50f, 0.85f, 0.60f};
      Vector3 wp_light_col = {1.15f, 1.10f, 1.05f};
      Vector3 wp_amb_col = {0.68f, 0.74f, 0.84f};
      Vector3 wp_gnd_amb = {0.42f, 0.42f, 0.45f};
      Vector3 wp_view_pos = {0.0f, 0.0f, 0.0f};
      float wp_rim_pow = 0.10f;
      float wp_metal_gloss = (cur_wp >= 2) ? 0.60f : 0.20f;
      float wp_fog_den = 0.0f;
      float wp_rain_zero = 0.0f;
      int wp_fl_off = 0;
      Vector3 wp_muz_pos = {0.05f, -0.02f, -0.35f};
      Vector3 wp_rim_col = {0.80f, 0.90f, 1.0f};

      SetShaderValue(cel_shader, cel_light_dir_loc, &wp_light_dir, SHADER_UNIFORM_VEC3);
      SetShaderValue(cel_shader, cel_light_col_loc, &wp_light_col, SHADER_UNIFORM_VEC3);
      SetShaderValue(cel_shader, cel_amb_col_loc, &wp_amb_col, SHADER_UNIFORM_VEC3);
      SetShaderValue(cel_shader, cel_gnd_amb_loc, &wp_gnd_amb, SHADER_UNIFORM_VEC3);
      SetShaderValue(cel_shader, cel_view_pos_loc, &wp_view_pos, SHADER_UNIFORM_VEC3);
      SetShaderValue(cel_shader, cel_rim_pow_loc, &wp_rim_pow, SHADER_UNIFORM_FLOAT);
      SetShaderValue(cel_shader, cel_rim_col_loc, &wp_rim_col, SHADER_UNIFORM_VEC3);
      SetShaderValue(cel_shader, cel_metal_gloss_loc, &wp_metal_gloss, SHADER_UNIFORM_FLOAT);
      SetShaderValue(cel_shader, cel_fl_active_loc, &wp_fl_off, SHADER_UNIFORM_INT);
      SetShaderValue(cel_shader, cel_muz_pos_loc, &wp_muz_pos, SHADER_UNIFORM_VEC3);
      SetShaderValue(cel_shader, cel_fog_den_loc, &wp_fog_den, SHADER_UNIFORM_FLOAT);
      SetShaderValue(cel_shader, cel_sh_en_loc, &wp_fl_off, SHADER_UNIFORM_INT);

      SetShaderValue(dyn_light_shader, dyn_view_pos_loc, &wp_view_pos, SHADER_UNIFORM_VEC3);
      SetShaderValue(dyn_light_shader, dyn_sun_dir_loc, &wp_light_dir, SHADER_UNIFORM_VEC3);
      SetShaderValue(dyn_light_shader, dyn_sun_col_loc, &wp_light_col, SHADER_UNIFORM_VEC3);
      SetShaderValue(dyn_light_shader, dyn_amb_col_loc, &wp_amb_col, SHADER_UNIFORM_VEC3);
      SetShaderValue(dyn_light_shader, dyn_gnd_amb_loc, &wp_gnd_amb, SHADER_UNIFORM_VEC3);
      SetShaderValue(dyn_light_shader, dyn_flat_norm_loc, &flat_norm_char, SHADER_UNIFORM_INT);
      SetShaderValue(dyn_light_shader, dyn_fog_den_loc, &wp_fog_den, SHADER_UNIFORM_FLOAT);
      SetShaderValue(dyn_light_shader, dyn_rain_loc, &wp_rain_zero, SHADER_UNIFORM_FLOAT);
      SetShaderValue(dyn_light_shader, dyn_sh_en_loc, &wp_fl_off, SHADER_UNIFORM_INT);

      DrawModelEx(weaponModels[cur_wp], wp_pos, (Vector3){0,1,0}, 0.0f, (Vector3){wp_scale, wp_scale, wp_scale}, WHITE);

      EndMode3D();
    }
    rlSetClipPlanes(0.02, 4000.0);
    rlEnableDepthTest();

    EndTextureMode();

    rlDisableDepthTest();
    float aspect = (float)target.texture.width / (float)target.texture.height;

    int use_ssao = (current_cam.lighting_quality == 0 && target.depth.id > 0) ? 1 : 0;
    if (use_ssao) {
      int depth_slot = 11;
      rlActiveTextureSlot(depth_slot);
      rlEnableTexture(target.depth.id);
      rlActiveTextureSlot(0);

      Vector2 ssao_texel = { 1.0f / (float)ssao_w, 1.0f / (float)ssao_h };
      float ssao_near = 0.02f;
      float ssao_far  = 4000.0f;
      float ssao_tan_half_fov = tanf(camera.fovy * 0.5f * DEG2RAD);
      SetShaderValue(ssao_shader, ssao_depth_loc, &depth_slot, SHADER_UNIFORM_INT);
      SetShaderValue(ssao_shader, ssao_texel_loc, &ssao_texel, SHADER_UNIFORM_VEC2);
      SetShaderValue(ssao_shader, ssao_near_loc, &ssao_near, SHADER_UNIFORM_FLOAT);
      SetShaderValue(ssao_shader, ssao_far_loc, &ssao_far, SHADER_UNIFORM_FLOAT);
      SetShaderValue(ssao_shader, ssao_tanfov_loc, &ssao_tan_half_fov, SHADER_UNIFORM_FLOAT);
      SetShaderValue(ssao_shader, ssao_aspect_loc, &aspect, SHADER_UNIFORM_FLOAT);

      int ssao_mode = 0;
      SetShaderValue(ssao_shader, ssao_mode_loc, &ssao_mode, SHADER_UNIFORM_INT);
      BeginTextureMode(ssao_a);
      ClearBackground(WHITE);
      BeginShaderMode(ssao_shader);
      DrawTexturePro(target.texture,
                     (Rectangle){0, 0, (float)target.texture.width, -(float)target.texture.height},
                     (Rectangle){0, 0, (float)ssao_w, (float)ssao_h},
                     (Vector2){0, 0}, 0.0f, WHITE);
      EndShaderMode();
      EndTextureMode();

      ssao_mode = 1;
      SetShaderValue(ssao_shader, ssao_mode_loc, &ssao_mode, SHADER_UNIFORM_INT);
      BeginTextureMode(ssao_b);
      ClearBackground(WHITE);
      BeginShaderMode(ssao_shader);
      DrawTexturePro(ssao_a.texture,
                     (Rectangle){0, 0, (float)ssao_w, -(float)ssao_h},
                     (Rectangle){0, 0, (float)ssao_w, (float)ssao_h},
                     (Vector2){0, 0}, 0.0f, WHITE);
      EndShaderMode();
      EndTextureMode();
    }

    if (current_input.bloom_enabled != 0) {
      int b_mode = 0;
      Vector2 src_texel = { 1.0f / (float)target.texture.width, 1.0f / (float)target.texture.height };
      SetShaderValue(bloom_shader, bloom_mode_loc, &b_mode, SHADER_UNIFORM_INT);
      SetShaderValue(bloom_shader, bloom_texel_loc, &src_texel, SHADER_UNIFORM_VEC2);
      BeginTextureMode(bloom_a);
      ClearBackground(BLACK);
      BeginShaderMode(bloom_shader);
      DrawTexturePro(target.texture,
                     (Rectangle){0, 0, (float)target.texture.width, -(float)target.texture.height},
                     (Rectangle){0, 0, (float)bloom_w, (float)bloom_h},
                     (Vector2){0, 0}, 0.0f, WHITE);
      EndShaderMode();
      EndTextureMode();

      Vector2 b_texel = { 1.0f / (float)bloom_w, 1.0f / (float)bloom_h };
      b_mode = 1;
      SetShaderValue(bloom_shader, bloom_mode_loc, &b_mode, SHADER_UNIFORM_INT);
      SetShaderValue(bloom_shader, bloom_texel_loc, &b_texel, SHADER_UNIFORM_VEC2);
      BeginTextureMode(bloom_b);
      ClearBackground(BLACK);
      BeginShaderMode(bloom_shader);
      DrawTexturePro(bloom_a.texture,
                     (Rectangle){0, 0, (float)bloom_w, -(float)bloom_h},
                     (Rectangle){0, 0, (float)bloom_w, (float)bloom_h},
                     (Vector2){0, 0}, 0.0f, WHITE);
      EndShaderMode();
      EndTextureMode();

      b_mode = 2;
      SetShaderValue(bloom_shader, bloom_mode_loc, &b_mode, SHADER_UNIFORM_INT);
      BeginTextureMode(bloom_a);
      ClearBackground(BLACK);
      BeginShaderMode(bloom_shader);
      DrawTexturePro(bloom_b.texture,
                     (Rectangle){0, 0, (float)bloom_w, -(float)bloom_h},
                     (Rectangle){0, 0, (float)bloom_w, (float)bloom_h},
                     (Vector2){0, 0}, 0.0f, WHITE);
      EndShaderMode();
      EndTextureMode();
    }

    BeginTextureMode(final_target);
    ClearBackground(BLACK);

    int bloom_slot = 12;
    int ssao_slot  = 13;
    if (current_input.bloom_enabled != 0) {
      rlActiveTextureSlot(bloom_slot);
      rlEnableTexture(bloom_a.texture.id);
    }
    if (use_ssao) {
      rlActiveTextureSlot(ssao_slot);
      rlEnableTexture(ssao_b.texture.id);
    }
    rlActiveTextureSlot(0);
    SetShaderValue(lighting_shader, bloom_tex_loc, &bloom_slot, SHADER_UNIFORM_INT);
    SetShaderValue(lighting_shader, ssao_tex_loc, &ssao_slot, SHADER_UNIFORM_INT);
    SetShaderValue(lighting_shader, ssao_enabled_loc, &use_ssao, SHADER_UNIFORM_INT);
    
    float current_time = (float)GetTime();
    SetShaderValue(lighting_shader, time_loc, &current_time, SHADER_UNIFORM_FLOAT);
    SetShaderValue(lighting_shader, tod_loc, &current_cam.time_of_day, SHADER_UNIFORM_FLOAT);
    SetShaderValue(lighting_shader, sh_loc, &current_cam.shadows_enabled, SHADER_UNIFORM_INT);
    SetShaderValue(lighting_shader, lq_loc, &current_cam.lighting_quality, SHADER_UNIFORM_INT);
    
    SetShaderValue(lighting_shader, bloom_loc, &current_input.bloom_enabled, SHADER_UNIFORM_INT);
    SetShaderValue(lighting_shader, clouds_loc, &current_input.volumetric_clouds, SHADER_UNIFORM_INT);
    SetShaderValue(lighting_shader, weather_loc, &current_input.rain_intensity, SHADER_UNIFORM_FLOAT);
    SetShaderValue(lighting_shader, yaw_loc, &current_cam.yaw, SHADER_UNIFORM_FLOAT);
    SetShaderValue(lighting_shader, pitch_loc, &current_cam.pitch, SHADER_UNIFORM_FLOAT);
    SetShaderValue(lighting_shader, roll_loc, &cam_roll_deg, SHADER_UNIFORM_FLOAT);
    
    SetShaderValue(lighting_shader, aspect_loc, &aspect, SHADER_UNIFORM_FLOAT);
    
    Vector3 cam_pos_val = {current_cam.x, target_height, current_cam.z};
    SetShaderValue(lighting_shader, cam_pos_loc, &cam_pos_val, SHADER_UNIFORM_VEC3);
    
    SetShaderValue(lighting_shader, fov_loc, &camera.fovy, SHADER_UNIFORM_FLOAT);
    float flash_val = (muzzle_flash_timer > 0.0f) ? (muzzle_flash_timer / 0.08f) : 0.0f;
    SetShaderValue(lighting_shader, flash_loc, &flash_val, SHADER_UNIFORM_FLOAT);
    
    float fl_val = (current_input.flashlight_active & 1) ? 1.0f : 0.0f;
    SetShaderValue(lighting_shader, fl_loc, &fl_val, SHADER_UNIFORM_FLOAT);
    
    static float smoothed_vel_x = 0.0f;
    static float smoothed_vel_y = 0.0f;
    smoothed_vel_x = Lerp(smoothed_vel_x, mdx, 15.0f * dt);
    smoothed_vel_y = Lerp(smoothed_vel_y, mdy, 15.0f * dt);
    Vector2 cam_velocity = (Vector2){ smoothed_vel_x, smoothed_vel_y };

    Vector2 fl_offset = (Vector2){
        (bob_x * 2.5f + lag_yaw.pos * 0.003f) * (1.0f - ads_lerp * 0.7f),
        (-bob_y * 2.5f + lag_pitch.pos * 0.003f) * (1.0f - ads_lerp * 0.7f)
    };

    SetShaderValue(lighting_shader, fl_offset_loc, &fl_offset, SHADER_UNIFORM_VEC2);
    SetShaderValue(lighting_shader, mb_strength_loc, &current_input.motion_blur_strength, SHADER_UNIFORM_FLOAT);
    SetShaderValue(lighting_shader, cam_vel_loc, &cam_velocity, SHADER_UNIFORM_VEC2);
    
    BeginShaderMode(lighting_shader);
    DrawTextureRec(target.texture, 
                   (Rectangle){0, 0, (float)target.texture.width,
                               -(float)target.texture.height},
                   (Vector2){0, 0}, WHITE);
    EndShaderMode();

    if (mag_ui_valid && m1911_reload.mag_check_ui_alpha > 0.01f) {
      DrawMagCheckOverlay(mag_ui_screen, final_target.texture.width, final_target.texture.height,
                          m1911_mag_ammo, m1911_reload.mag_check_ui_alpha);
    }

    EndTextureMode();

    Image img = LoadImageFromTexture(final_target.texture);
    ImageFlipVertical(&img);
    ImageFormat(&img, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);

    int dataSize = img.width * img.height * 4;
    int msg_type = 0;
    bool write_ok =
        (fwrite(&msg_type, sizeof(int), 1, stdout) == 1) &&
        (fwrite(&dataSize, sizeof(int), 1, stdout) == 1) &&
        (fwrite(img.data, 1, (size_t)dataSize, stdout) == (size_t)dataSize) &&
        (fflush(stdout) == 0);
    UnloadImage(img);
    if (!write_ok) {
      g_server_should_exit = 1;
      break;
    }

    BeginDrawing();
    ClearBackground(BLACK);
    DrawTextureRec(final_target.texture,
                   (Rectangle){0, 0, (float)final_target.texture.width,
                               -(float)final_target.texture.height},
                   (Vector2){0, 0}, WHITE);
    EndDrawing();
  }

  for (int i = 0; i < 9; i++) {
    UnloadTexture(wall_textures[i]);
  }
  UnloadTexture(floor_tex);
  for (int i = 0; i < 16; i++) {
    UnloadTexture(sprite_tex[i]);
  }
  UnloadModel(cubeModel);
  UnloadModel(floorModel);
  if (has_m1911_anim && m1911_anim.keyframePoses) {
    if (m1911_anim.keyframePoses[0]) free(m1911_anim.keyframePoses[0]);
    free(m1911_anim.keyframePoses);
  }
  for (int i = 0; i < 4; i++) {
    UnloadModel(weaponModels[i]);
  }
  if (has_world3d_model) {
    if (world3d_mesh_boxes != NULL) {
      free(world3d_mesh_boxes);
      world3d_mesh_boxes = NULL;
    }
    UnloadModel(world3DModel);
    FreeWorldGrid();
  }
  if (has_sayori_model) {
    if (sayori_anim.keyframePoses) {
      if (sayori_anim.keyframePoses[0]) free(sayori_anim.keyframePoses[0]);
      free(sayori_anim.keyframePoses);
    }
    UnloadModel(sayoriModel);
  }
  UnloadShader(lighting_shader);
  UnloadShader(bloom_shader);
  UnloadShader(ssao_shader);
  UnloadShader(cel_shader);
  UnloadShader(dyn_light_shader);
  shadow_mat.shader.id = rlGetShaderIdDefault();
  shadow_mat.shader.locs = NULL;
  UnloadMaterial(shadow_mat);
  UnloadShader(shadow_depth_shader);
  if (shadow_map.id > 0) {
    rlUnloadTexture(shadow_map.depth.id);
    rlUnloadFramebuffer(shadow_map.id);
  }
  if (target.id > 0) {
    rlUnloadTexture(target.texture.id);
    rlUnloadTexture(target.depth.id);
    rlUnloadFramebuffer(target.id);
  }
  UnloadTexture(smoke_puff_tex);
  casing_mat.shader.id = rlGetShaderIdDefault();
  casing_mat.shader.locs = NULL;
  UnloadMaterial(casing_mat);
  UnloadMesh(casing_mesh);
  mag_mat.shader.id = rlGetShaderIdDefault();
  mag_mat.shader.locs = NULL;
  UnloadMaterial(mag_mat);
  UnloadMesh(mag_mesh);
  UnloadMesh(mag_base_mesh);
  UnloadRenderTexture(bloom_a);
  UnloadRenderTexture(bloom_b);
  UnloadRenderTexture(ssao_a);
  UnloadRenderTexture(ssao_b);
  UnloadRenderTexture(final_target);
  CloseWindow();
  if (dynamic_map)
    free(dynamic_map);
  _exit(0);
  return 0;
}
