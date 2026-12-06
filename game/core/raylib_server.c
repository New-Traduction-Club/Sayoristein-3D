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
#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef void (*PFNGLCLEARPROC)(unsigned int mask);
typedef void (*PFNGLDRAWBUFFERPROC)(unsigned int buf);
typedef void (*PFNGLREADBUFFERPROC)(unsigned int src);
typedef void (*PFNGLPOLYGONOFFSETPROC)(float factor, float units);
typedef void (*PFNGLENABLEPROC)(unsigned int cap);
typedef void (*PFNGLDISABLEPROC)(unsigned int cap);
typedef void (*PFNGLBINDTEXTUREPROC)(unsigned int target, unsigned int texture);
typedef void (*PFNGLTEXPARAMETERIPROC)(unsigned int target, unsigned int pname, int param);
typedef void (*PFNGLTEXPARAMETERFVPROC)(unsigned int target, unsigned int pname, const float *params);
extern PFNGLCLEARPROC glad_glClear;
extern PFNGLDRAWBUFFERPROC glad_glDrawBuffer;
extern PFNGLREADBUFFERPROC glad_glReadBuffer;
extern PFNGLPOLYGONOFFSETPROC glad_glPolygonOffset;
extern PFNGLENABLEPROC glad_glEnable;
extern PFNGLDISABLEPROC glad_glDisable;
extern PFNGLBINDTEXTUREPROC glad_glBindTexture;
extern PFNGLTEXPARAMETERIPROC glad_glTexParameteri;
extern PFNGLTEXPARAMETERFVPROC glad_glTexParameterfv;

/**
 * @brief Allocates a depth shadow-map framebuffer with border depth 1.0.
 *
 * Disables color draw/read buffers for OpenGL 3.3 Core and
 * clamps outside-frustum texels to depth 1.0.
 * @param[in] width   Shadow map width in pixels.
 * @param[in] height  Shadow map height in pixels.
 * @return RenderTexture2D carrying the depth texture attachment.
 */
static RenderTexture2D LoadShadowMapFBO(int width, int height) {
  RenderTexture2D sm = { 0 };
  sm.id = rlLoadFramebuffer();
  sm.texture.width = width;
  sm.texture.height = height;
  if (sm.id > 0) {
    rlEnableFramebuffer(sm.id);
    sm.depth.id = rlLoadTextureDepth(width, height, false);
    sm.depth.width = width;
    sm.depth.height = height;
    sm.depth.format = 19;
    sm.depth.mipmaps = 1;
    rlFramebufferAttach(sm.id, sm.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0);

    glad_glDrawBuffer(0);
    glad_glReadBuffer(0);

    const float borderCol[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    glad_glBindTexture(0x0DE1, sm.depth.id);
    glad_glTexParameteri(0x0DE1, 0x2802, 0x812D);
    glad_glTexParameteri(0x0DE1, 0x2803, 0x812D);
    glad_glTexParameterfv(0x0DE1, 0x1004, borderCol);
    glad_glBindTexture(0x0DE1, 0);

    if (!rlFramebufferComplete(sm.id)) {
      fprintf(stderr, "yo: Shadow map FBO incomplete!\n");
    }
    rlDisableFramebuffer();
  }
  return sm;
}

/**
 * @brief Allocates the main offscreen scene FBO with a sampleable 24-bit depth texture.
 *
 * Used by both the 3D scene pass and the half-resolution SSAO pass.
 * @param[in] width   Target width in pixels.
 * @param[in] height  Target height in pixels.
 * @return RenderTexture2D with RGBA8 color and clamped DEPTH24 attachments.
 */
static RenderTexture2D LoadSceneTargetWithDepth(int width, int height) {
  RenderTexture2D rt = { 0 };
  rt.id = rlLoadFramebuffer();
  if (rt.id > 0) {
    rlEnableFramebuffer(rt.id);
    rt.texture.id = rlLoadTexture(NULL, width, height, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8, 1);
    rt.texture.width = width;
    rt.texture.height = height;
    rt.texture.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;
    rt.texture.mipmaps = 1;

    rt.depth.id = rlLoadTextureDepth(width, height, false);
    rt.depth.width = width;
    rt.depth.height = height;
    rt.depth.format = 19;
    rt.depth.mipmaps = 1;

    rlFramebufferAttach(rt.id, rt.texture.id, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D, 0);
    rlFramebufferAttach(rt.id, rt.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0);

    glad_glBindTexture(0x0DE1, rt.depth.id);
    glad_glTexParameteri(0x0DE1, 0x2802, 0x812F);
    glad_glTexParameteri(0x0DE1, 0x2803, 0x812F);
    glad_glBindTexture(0x0DE1, 0);

    if (!rlFramebufferComplete(rt.id)) {
      fprintf(stderr, "yo: Scene depth target FBO incomplete!\n");
    }
    rlDisableFramebuffer();
  }
  return rt;
}

/**
 * @brief Generates a 32x32 soft radial smoke-puff billboard texture.
 * @return Bilinearly filtered RGBA8 texture for muzzle and port smoke wisps.
 */
static Texture2D CreateProceduralSmokeTexture(void) {
  const int sz = 32;
  Image img = GenImageColor(sz, sz, BLANK);
  Color *px = (Color *)img.data;
  for (int y = 0; y < sz; y++) {
    for (int x = 0; x < sz; x++) {
      float nx = ((float)x + 0.5f) / (float)sz * 2.0f - 1.0f;
      float ny = ((float)y + 0.5f) / (float)sz * 2.0f - 1.0f;
      float r2 = nx * nx + ny * ny;
      float wisp = expf(-r2 * 3.4f) * Clamp(1.0f - sqrtf(r2), 0.0f, 1.0f);
      unsigned char a = (unsigned char)Clamp(wisp * 220.0f, 0.0f, 255.0f);
      px[y * sz + x] = (Color){ 235, 232, 228, a };
    }
  }
  Texture2D tex = LoadTextureFromImage(img);
  SetTextureFilter(tex, TEXTURE_FILTER_BILINEAR);
  SetTextureWrap(tex, TEXTURE_WRAP_CLAMP);
  UnloadImage(img);
  return tex;
}

/**
 * @brief Sends a discrete game event to the host over stdout.
 *
 * Wire format: 3 x int32 (msg_type=1, event_id, event_value), flushed
 * immediately.
 * @param[in] event_id    Event code, see the "Event ids" table in the
 *                        file header.
 * @param[in] event_value Meaning depends on event_id.
 * @note Intersperses with frame data on stdout; the host dispatches on
 *       msg_type.
 */
void SendEvent(int event_id, int event_value) {
  int msg_type = 1;
  fwrite(&msg_type, sizeof(int), 1, stdout);
  fwrite(&event_id, sizeof(int), 1, stdout);
  fwrite(&event_value, sizeof(int), 1, stdout);
  fflush(stdout);
}

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <stdarg.h>

/**
 * @brief raylib trace-log sink: forwards log output to stderr.
 *
 * Installed via SetTraceLogCallback(CustomLog) so raylib diagnostics
 * never contaminate the binary protocol on stdout.
 * @param[in] logLevel  raylib log level (currently unused).
 * @param[in] text      printf-style format string.
 * @param[in] args      Variadic arguments for @p text.
 */
void CustomLog(int logLevel, const char *text, va_list args) {
  vfprintf(stderr, text, args);
  fprintf(stderr, "\n");
  fflush(stderr);
}

#define MAX_ENEMIES 128
#define MAX_SPRITES 256
#define MAX_PROJECTILES 128

/**
 * @brief One enemy entity.
 *
 * x/z/y are world space (1 tile = 2.0 units); y is the ground height
 * the enemy stands on, not its eye height. `type` selects the enemy
 * variant (per-type stats are assigned where enemies are created).
 * `state` is 1 (alive) or 3 (dead: greyed out, no longer targeted;
 * purged between arena rounds). `timer` is the attack cooldown,
 * `move_speed` units/second.
 */
typedef struct {
  float x, y, z;
  int state;
  int tex_idx;
  int type;
  float move_speed;
  float timer;
  float hp;
  float max_hp;
  float move_timer;
  int anim_frame;
  int burst_count;
  float reload_timer;
  float dodge_timer;
  float attack_range;
  float damage;
} Enemy;

/**
 * @brief One static world sprite (barrels, dropped items, ...).
 *
 * `type` indexes sprite_tex[]. `state` >= 0 means
 * visible; -1 means consumed (picked up).
 */
typedef struct {
  float x, y, z;
  int type;
  int state;
} StaticSprite;

/**
 * @brief A world-space point where arena enemies may spawn.
 */
typedef struct {
  float x, z;
} SpawnPoint;

/**
 * @brief One flying bullet (player and enemy shots).
 *
 * `tex_idx` indexes sprite_tex[];
 * `from_player` = 1 skips the player-hit test.
 */
typedef struct {
  Vector3 pos;
  Vector3 dir;
  float speed;
  float damage;
  int active;
  int tex_idx; // 6 = yellow bullet, 14 = red bullet
  int from_player; // 1 = player, 0 = enemy
  int near_miss_triggered;
} Projectile;

Enemy enemies[MAX_ENEMIES];
StaticSprite static_sprites[MAX_SPRITES];
SpawnPoint spawn_points[64];
Projectile projectiles[MAX_PROJECTILES];

int num_enemies = 0;
int num_static_sprites = 0;
int num_spawn_points = 0;

int map_width = 0;
int map_height = 0;
int map_layers = 0;
int *dynamic_map = NULL;
int is_arena_mode = 0;

/**
 * @brief Reads a voxel tile from the dynamic map (arena modes 0/1).
 *
 * @param[in] mapX  Tile column (x).
 * @param[in] mapY  Tile layer (y).
 * @param[in] mapZ  Tile row (z).
 * @return Tile value: 0 = empty, N > 0 = wall with texture index N-1.
 *         Out-of-range x/z returns 1 (the map is a sealed box);
 *         out-of-range y returns 0 (open top/bottom). Returns 0 when
 *         no map is loaded (dynamic_map == NULL, e.g. arena modes 2/3).
 */
int GetBlock(int mapX, int mapY, int mapZ) {
  if (dynamic_map == NULL)
    return 0;
  if (mapX < 0 || mapX >= map_width || mapZ < 0 || mapZ >= map_height)
    return 1;
  if (mapY < 0 || mapY >= map_layers)
    return 0;
  return dynamic_map[(mapY * map_height * map_width) + (mapZ * map_width) + mapX];
}

/**
 * @brief Line-of-sight test between two points through the voxel map.
 *
 * Ray-marches from `from` toward `to` in 0.5 unit steps and fails on
 * the first solid tile.
 * @param[in] from  Start point (usually the enemy eye height).
 * @param[in] to    End point (usually the player position).
 * @return 1 if unobstructed, 0 if blocked.
 */
int HasLineOfSight(Vector3 from, Vector3 to) {
  Vector3 delta = Vector3Subtract(to, from);
  float dist = Vector3Length(delta);
  if (dist < 0.2f) return 1;
  Vector3 dir = Vector3Scale(delta, 1.0f / dist);
  float step = 0.5f;
  float t = 0.5f;
  while (t < dist - 0.5f) {
    Vector3 p = Vector3Add(from, Vector3Scale(dir, t));
    int bx = (int)roundf(p.x / 2.0f);
    int bz = (int)roundf(p.z / 2.0f);
    int layer = (int)floorf(p.y / 2.0f);
    if (GetBlock(bx, layer, bz) > 0) return 0;
    t += step;
  }
  return 1;
}

/**
 * @brief Spawns a projectile into the fixed pool (MAX_PROJECTILES).
 *
 * @param[in] pos         Spawn position (world space).
 * @param[in] dir         Direction; normalized internally.
 * @param[in] speed       Speed in units/second.
 * @param[in] damage      Damage applied on hit (enemy projectiles only).
 * @param[in] tex_idx     Billboard texture index (sprite_tex[]).
 * @param[in] from_player 1 = player projectile (skips player-hit test),
 *                        0 = enemy projectile.
 * @note Silently dropped if the pool is full.
 */
void SpawnProjectile(Vector3 pos, Vector3 dir, float speed, float damage, int tex_idx, int from_player) {
  for (int i = 0; i < MAX_PROJECTILES; i++) {
    if (!projectiles[i].active) {
      projectiles[i].pos = pos;
      projectiles[i].dir = Vector3Normalize(dir);
      projectiles[i].speed = speed;
      projectiles[i].damage = damage;
      projectiles[i].tex_idx = tex_idx;
      projectiles[i].from_player = from_player;
      projectiles[i].near_miss_triggered = 0;
      projectiles[i].active = 1;
      return;
    }
  }
}

/**
 * @brief Loads a texture, flips it vertically, and enables mips + 8x anisotropic filtering.
 *
 * The flip matches the row order of frame data written to stdout.
 * @param[in] path  File path relative to the process working directory.
 * @return Loaded texture; id 0 on load failure. Mip generation is
 *         skipped for id <= 1 (built-in textures).
 */
Texture2D LoadFlippedTexture(const char *path) {
  Image img = LoadImage(path);
  ImageFlipVertical(&img);
  Texture2D tex = LoadTextureFromImage(img);
  UnloadImage(img);
  if (tex.id > 1) {
    GenTextureMipmaps(&tex);
    SetTextureFilter(tex, TEXTURE_FILTER_ANISOTROPIC_8X);
  }
  return tex;
}

/**
 * @brief Per-frame input + render options, sent by the host over stdin.
 *
 * The host writes raw structs, sizeof(InputPacket) bytes at a time
 * (all fields are 4 bytes, no padding); this exact field order is the
 * wire format. Key fields are 0/1. mouse_dx/mouse_dy are accumulated
 * on the server and cleared every frame; all other fields are
 * overwritten. time_of_day is ignored in arena mode 1 (server-driven
 * day/night).
 *
 * wp_* are per-weapon pose offsets used by the host to tune the weapon
 * model: hip/ads translations in world units, angles in degrees.
 * Mouse deltas are degrees of rotation.
 */
typedef struct {
  int w, s, a, d;
  int left, right, up, down;
  int space, shift, ctrl, shoot;
  float mouse_dx, mouse_dy;
  float time_of_day;
  int lighting_quality;
  int shadows_enabled;
  int active_weapon;
  int bloom_enabled;
  int volumetric_clouds;
  float rain_intensity;
  int soft_shadows;
  int is_aiming;
  int pistol_lvl;
  int shotgun_lvl;
  int minigun_lvl;
  int flashlight_active;
  float wp_hip_x, wp_hip_y, wp_hip_z;
  float wp_ads_x, wp_ads_y, wp_ads_z;
  float wp_pitch, wp_yaw, wp_roll;
  float wp_scale;
  float motion_blur_strength;
} InputPacket;

/**
 * @brief Server-side camera / player state.
 *
 * x/y/z are world space (y = feet height, not eye height); pitch/yaw
 * in degrees; time_of_day in hours (0-24); vel_y is vertical velocity
 * in units/second; is_grounded is 0/1.
 */
typedef struct {
  float x;
  float y;
  float z;
  float pitch;
  float yaw;
  float time_of_day;
  int lighting_quality;
  int shadows_enabled;
  float vel_y;
  int is_grounded;
} CameraData;

static CameraData current_cam = {2.0f,  1.0f, 2.0f, 0.0f, 0.0f,
                                 12.0f, 0,    0,    0.0f, 0};

/**
 * @brief One weapon stat table entry (weapons[], index = weapon slot).
 *
 * cooldown in seconds; damage is the base value (scales with weapon
 * levels in main); pellets per shot; spread as a fraction; recoil_z in
 * world units of kick; recoil_pitch in degrees.
 */
typedef struct {
    float cooldown;
    float damage;
    int pellets;
    float spread;
    float recoil_z;
    float recoil_pitch;
} WeaponDef;

WeaponDef weapons[4] = {
    { 0.5f,  25.0f, 1, 0.00f, 0.01f, 5.0f },   // 0: fist/sword
    { 0.38f, 50.0f, 1, 0.00f, 0.05f, 15.0f },  // 1: M1911A1
    { 1.4f,  35.0f, 5, 0.15f, 0.12f, 30.0f },  // 2: shotgun
    { 0.05f, 40.0f, 1, 0.05f, 0.02f, 5.0f }    // 3: minigun
};

/**
 * @brief Default weapon pose in camera space (hip-fire / ADS).
 *
 * Translations in world units; pitch/yaw/roll in degrees (yaw 180 =
 * model authored facing +Z); scale is a multiplier.
 */
typedef struct {
    Vector3 hip_pos;
    Vector3 ads_pos;
    float pitch, yaw, roll;
    float scale;
} WeaponTransform;

WeaponTransform default_weapon_transforms[4] = {
    { {0.055f, -0.019f, -0.1f}, {0.036f, -0.014f, -0.11f}, 0.0f, 180.0f, 0.0f, 0.301f },  // 0: fist/sword
    { {0.078f, -0.116f, -0.298f}, {0.0f, -0.0612f, -0.312f}, 0.0f, 0.0f, 0.0f, 1.0f },     // 1: M1911A1
    { {0.048f, -0.039f, -0.1f}, {0.0f, -0.0236f, -0.07f}, 0.0f, 180.0f, 0.0f, 0.775f },  // 2: shotgun
    { {0.058f, -0.085f, -0.1f}, {0.0f, -0.085f, -0.073f}, 0.0f, 180.0f, 0.0f, 0.521f }   // 3: minigun
};

/**
 * @brief 1D damped spring state (see UpdateSpringDamper).
 *
 * pos/vel in the unit of the damped quantity; target is the value the
 * spring settles toward.
 */
typedef struct {
    float pos;
    float vel;
    float target;
} SpringDamper1D;

/**
 * @brief Integrates a 1D damped spring toward s->target (semi-implicit Euler).
 *
 * @param[in,out] s         Spring state (pos, vel, target).
 * @param[in]     stiffness Spring stiffness.
 * @param[in]     damping   Spring damping.
 * @param[in]     dt        Frame time, seconds (clamped to 50 ms internally).
 */
static inline void UpdateSpringDamper(SpringDamper1D *s, float stiffness, float damping, float dt) {
    if (dt > 0.05f) dt = 0.05f;
    float force = -stiffness * (s->pos - s->target) - damping * s->vel;
    s->vel += force * dt;
    s->pos += s->vel * dt;
}

/**
 * @brief Builds a transformation matrix from three basis vectors + origin.
 *
 * The columns are x_axis, y_axis, z_axis (row-major m0..m15); the
 * third row is (0,0,0,1).
 * @param[in] x_axis  Matrix right axis.
 * @param[in] y_axis  Matrix up axis.
 * @param[in] z_axis  Matrix forward/back axis (need not be x cross y).
 * @param[in] origin  Translation.
 * @return The composed matrix.
 */
static inline Matrix MatrixFromBasisOrigin(Vector3 x_axis, Vector3 y_axis, Vector3 z_axis, Vector3 origin) {
    Matrix m = { 0 };
    m.m0 = x_axis.x; m.m4 = y_axis.x; m.m8  = z_axis.x; m.m12 = origin.x;
    m.m1 = x_axis.y; m.m5 = y_axis.y; m.m9  = z_axis.y; m.m13 = origin.y;
    m.m2 = x_axis.z; m.m6 = y_axis.z; m.m10 = z_axis.z; m.m14 = origin.z;
    m.m3 = 0.0f;     m.m7 = 0.0f;     m.m11 = 0.0f;     m.m15 = 1.0f;
    return m;
}

/**
 * @brief Inverts a rigid (rotation + translation) matrix.
 *
 * R^-1 = R^T, t' = -R^T * t. Only valid for orthonormal bases
 * (no scale/shear).
 * @param[in] m  Rigid matrix (m15 = 1).
 * @return The inverse.
 */
static inline Matrix MatrixInvertRigid(Matrix m) {
    Matrix inv = { 0 };
    inv.m0 = m.m0; inv.m4 = m.m1; inv.m8  = m.m2;
    inv.m1 = m.m4; inv.m5 = m.m5; inv.m9  = m.m6;
    inv.m2 = m.m8; inv.m6 = m.m9; inv.m10 = m.m10;
    float tx = m.m12, ty = m.m13, tz = m.m14;
    inv.m12 = -(inv.m0 * tx + inv.m4 * ty + inv.m8  * tz);
    inv.m13 = -(inv.m1 * tx + inv.m5 * ty + inv.m9  * tz);
    inv.m14 = -(inv.m2 * tx + inv.m6 * ty + inv.m10 * tz);
    inv.m15 = 1.0f;
    return inv;
}

/**
 * @brief Transforms a direction by a matrix (rotation part only).
 *
 * Translation is ignored.
 * @param[in] v  Direction vector (need not be normalized).
 * @param[in] m  Transformation matrix.
 * @return The transformed direction.
 */
static inline Vector3 TransformDirByMatrix(Vector3 v, Matrix m) {
    return (Vector3){
        m.m0 * v.x + m.m4 * v.y + m.m8  * v.z,
        m.m1 * v.x + m.m5 * v.y + m.m9  * v.z,
        m.m2 * v.x + m.m6 * v.y + m.m10 * v.z
    };
}

/**
 * @brief Quaternion rotating basis (b0,b1,b2) onto basis (t0,t1,t2).
 *
 * Both triples are expected to be orthonormal (e.g. F/T/P camera
 * bases).
 * @param[in] b0,b1,b2  Source basis vectors.
 * @param[in] t0,t1,t2  Target basis vectors.
 * @return Normalized quaternion q with q * b_i ~ t_i.
 */
static inline Quaternion QuaternionFromBasisMapping(Vector3 b0, Vector3 b1, Vector3 b2,
                                                    Vector3 t0, Vector3 t1, Vector3 t2) {
    Matrix r = { 0 };
    r.m0  = t0.x * b0.x + t1.x * b1.x + t2.x * b2.x;
    r.m4  = t0.x * b0.y + t1.x * b1.y + t2.x * b2.y;
    r.m8  = t0.x * b0.z + t1.x * b1.z + t2.x * b2.z;

    r.m1  = t0.y * b0.x + t1.y * b1.x + t2.y * b2.x;
    r.m5  = t0.y * b0.y + t1.y * b1.y + t2.y * b2.y;
    r.m9  = t0.y * b0.z + t1.y * b1.z + t2.y * b2.z;

    r.m2  = t0.z * b0.x + t1.z * b1.x + t2.z * b2.x;
    r.m6  = t0.z * b0.y + t1.z * b1.y + t2.z * b2.y;
    r.m10 = t0.z * b0.z + t1.z * b1.z + t2.z * b2.z;
    r.m15 = 1.0f;
    return QuaternionNormalize(QuaternionFromMatrix(r));
}

/**
 * @brief Bone indices for one arm chain (shoulder -> wrist).
 *
 * Any index may be -1 (bone absent in the model), in which case the
 * corresponding pose update is skipped.
 */
typedef struct {
    int sh, sh_c;
    int arm, arm_tw1, arm_tw, arm_tw3;
    int elbow, hand_tw1, hand_tw2, hand_tw, hand_tw3;
    int wrist;
} SayoriArmChainIdx;

/**
 * @brief Squared normalized distance of a point from the thorax ellipsoid.
 *
 * Used by the arm IK to keep elbows out of the chest: value >= 1.0
 * means the point is outside the (approximate) chest volume.
 * @param[in] p             Point (body space).
 * @param[in] chest_center  Thorax center (body space).
 * @param[in] q_thorax      Thorax orientation.
 * @return (x/rx)^2 + (y/ry)^2 + (z/rz)^2 in the thorax-local frame.
 */
static inline float ChestEllipsoidValue(Vector3 p, Vector3 chest_center, Quaternion q_thorax) {
    Vector3 rel = Vector3Subtract(p, chest_center);
    Vector3 local = Vector3RotateByQuaternion(rel, QuaternionInvert(q_thorax));
    const Vector3 r = { 0.155f, 0.235f, 0.145f };
    float nx = local.x / r.x;
    float ny = local.y / r.y;
    float nz = local.z / r.z;
    return nx * nx + ny * ny + nz * nz;
}

/**
 * @brief Worst-case chest clearance for a swiveled elbow bend.
 *
 * Evaluates ChestEllipsoidValue at the solved elbow and at 40% along
 * the elbow->wrist segment, for a bend direction rotated by `theta`
 * around u_sw.
 * @param[in] S               Shoulder position.
 * @param[in] u_sw            Shoulder->wrist unit axis.
 * @param[in] W               Clamped wrist target.
 * @param[in] L1              Upper arm length.
 * @param[in] cos_a, sin_a    Law-of-cosines angles of the two-bone IK.
 * @param[in] bend_dir        Preferred elbow bend direction.
 * @param[in] theta           Swivel angle around u_sw to test (radians).
 * @param[in] chest_center    Thorax center.
 * @param[in] q_thorax        Thorax orientation.
 * @return Minimum clearance value; >= 1.0 means no chest penetration.
 */
static float ChestSwivelClearance(Vector3 S, Vector3 u_sw, Vector3 W, float L1, float cos_a, float sin_a,
                                  Vector3 bend_dir, float theta, Vector3 chest_center, Quaternion q_thorax) {
    Vector3 b = (theta == 0.0f) ? bend_dir : Vector3RotateByAxisAngle(bend_dir, u_sw, theta);
    Vector3 E = Vector3Add(S, Vector3Add(Vector3Scale(u_sw, L1 * cos_a), Vector3Scale(b, L1 * sin_a)));
    Vector3 M1 = Vector3Lerp(E, W, 0.40f);
    return fminf(ChestEllipsoidValue(E, chest_center, q_thorax),
                 ChestEllipsoidValue(M1, chest_center, q_thorax));
}

/**
 * @brief Two-bone world-space arm IK: poses the shoulder chain so the hand grips the gun socket.
 *
 * Pipeline: compute the wrist target from the gun socket (converted to
 * model space), adjust the clavicle (elevation/protraction) to reach
 * it, solve the two-bone IK with a pole vector, then swivel the bend
 * direction (searching in 3 degree steps, bisection-refined) if the
 * elbow would penetrate the thorax ellipsoid. Writes keyframePoses[0]
 * for sh, sh_c, arm (+twist bones), elbow (+twist bones) and wrist.
 *
 * @param[in,out] anim           Target animation (keyframePoses[0] is modified).
 * @param[in]     sayoriModel    Sayori model (bind pose, segment lengths).
 * @param[in]     invBodyMat     Inverse body (pelvis) matrix: world -> body space.
 * @param[in]     gunWorldMat    Gun pose in world space.
 * @param[in]     gunAnchor      Camera-space gun anchor matrix (left-hand jog blend).
 * @param[in]     ch             Bone indices of this arm's chain (-1 = absent).
 * @param[in]     is_right       true = right arm (gun hand), false = left.
 * @param[in]     wall_lift_t    Wall-hug blend 0..~1 (arms tuck, pole shifts).
 * @param[in]     is_crouching   Crouching (extra tuck).
 * @param[in]     look_pitch_deg Camera pitch, degrees (drives pole/aim pose).
 * @param[in]     arm_posed_base  Posed arm-bone position (body space).
 * @param[in]     sh_posed_base   Posed shoulder position (body space).
 * @param[in]     spine_accum_rot  Accumulated spine rotation at the arm root.
 * @param[in]     chest_center    Thorax center (body space).
 * @param[in]     shear_z         Support-hand lateral shear (left arm only).
 * @param[in]     shear_yaw       Support-hand yaw shear (left arm only).
 * @param[in]     jog_blend       Jog/low-stance blend (left hand only).
 * @param[in]     jog_gait_cycle  Gait phase, radians (jog blend only).
 * @note Right and left arms use different socket offsets and pole
 *       conventions; the left hand additionally blends toward a jog
 *       anchor on the gun.
 * @pre  anim->keyframePoses[0] non-null; ch indices valid.
 */
/**
 * @brief Procedural state for the M1911 inspection animation.
 */
typedef struct {
    float active_blend;     // 0..1 overall inspection weight
    float hand_drop_t;
    float press_reach_t;
    float press_pull_t;
    float safety_check_t;
    Vector3 gun_pos_add;    // offset in gunAnchor space
    float gun_pitch_add;    // pitch delta (deg)
    float gun_yaw_add;      // yaw delta (deg)
    float gun_roll_add;     // roll delta (deg)
} M1911InspectState;

static float InspectSmoothStep(float edge0, float edge1, float x) {
    if (edge1 <= edge0) return (x >= edge1) ? 1.0f : 0.0f;
    float u = Clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

static float InspectWindow(float t, float t0, float t1, float t2, float t3) {
    if (t <= t0 || t >= t3) return 0.0f;
    if (t < t1) return InspectSmoothStep(t0, t1, t);
    if (t <= t2) return 1.0f;
    return 1.0f - InspectSmoothStep(t2, t3, t);
}

static void EvaluateM1911Inspect(float t, float blend, M1911InspectState *out) {
    memset(out, 0, sizeof(*out));
    if (blend <= 0.001f) return;

    out->active_blend   = blend;
    float w_left        = InspectWindow(t, 0.00f, 0.36f, 0.82f, 1.20f) * blend;
    float w_port        = InspectWindow(t, 0.90f, 1.34f, 2.22f, 2.75f) * blend;
    out->hand_drop_t    = InspectWindow(t, 0.00f, 0.30f, 0.80f, 1.14f) * blend;
    out->safety_check_t = InspectWindow(t, 0.32f, 0.48f, 0.66f, 0.82f) * blend;
    out->press_reach_t  = InspectWindow(t, 0.98f, 1.38f, 2.14f, 2.70f) * blend;
    out->press_pull_t   = InspectWindow(t, 1.44f, 1.80f, 1.94f, 2.02f) * blend;

    Vector3 pos_left = { -0.008f, +0.016f, -0.010f };
    Vector3 pos_port = { -0.028f, +0.014f - 0.002f * out->press_pull_t, +0.042f + 0.008f * out->press_pull_t };
    out->gun_pos_add = Vector3Add(Vector3Scale(pos_left, w_left), Vector3Scale(pos_port, w_port));

    out->gun_pitch_add = +12.0f * w_left + (+15.0f + 3.5f * out->press_pull_t) * w_port;
    out->gun_yaw_add   = +25.0f * w_left + (-18.0f - 2.5f * out->press_pull_t) * w_port;
    out->gun_roll_add  = +30.0f * w_left + (-36.0f) * w_port;
}

/**
 * @brief Active M1911 reload / magazine-check action mode.
 */
typedef enum {
    M1911_ACT_NONE = 0,
    M1911_ACT_MAG_CHECK = 1,
    M1911_ACT_RELOAD_TAC = 2,
    M1911_ACT_RELOAD_EMPTY = 3
} M1911ReloadMode;

/**
 * @brief Procedural pose outputs for M1911 reload and diegetic Mag Check.
 *
 * Drives gun offsets/rotations, bone_magazine transform/scale, slide pullback,
 * left-hand IK blend weights (mag/belt/slide), finger pinch, right-thumb
 * mag-release motion, and the screen-space N/7 overlay alpha.
 */
typedef struct {
    float active_blend;
    int   mode;
    Vector3 gun_pos_add;
    float gun_pitch_add;
    float gun_yaw_add;
    float gun_roll_add;
    Vector3 mag_pos_add;
    Vector3 mag_rot_deg;
    float mag_scale;
    float slide_override;
    float lhand_mag_blend;
    float lhand_belt_blend;
    float lhand_slide_blend;
    float lhand_pinch_t;
    float rthumb_release_t;
    float mag_check_ui_alpha;
} M1911ReloadState;

static const Vector3 M1911_MAG_DOWN_AXIS = { 0.0f, -0.9767f, +0.2147f };

/**
 * @brief Per-reload randomized timing, posture, and stress-fumble profile.
 */
typedef struct {
    bool  is_empty;
    float in_knots[6];
    float out_knots[6];
    float total_dur;
    float tilt_pitch_delta;
    float tilt_yaw_delta;
    float tilt_roll_delta;
    float gun_y_delta;
    float tap_scale;
    float flick_scale;
    float slingshot_extra;
    float hunt_sign;
    float hunt_amp;
    float stress_at_start;
    bool  has_mag_fumble;
    float fumble_sign;
    float fumble_amp_x;
    float fumble_amp_z;
    float fumble_hit_t;
    bool  has_slide_hesitate;
    float slide_slip_t;
    float tremor_seed;
} M1911ReloadProfile;

static float ReloadRand01(void) {
    return (float)GetRandomValue(0, 10000) / 10000.0f;
}

static float ReloadRandRange(float lo, float hi) {
    return lo + (hi - lo) * ReloadRand01();
}

/**
 * @brief Generates a unique organic reload profile scaled by current stress.
 *
 * @param[in]  is_empty  True for empty reload (slide locked), false for tactical reload.
 * @param[in]  stress    Current unified stress level in [0, 1].
 * @param[out] p         Populated reload profile with warped phase knots and fumble flags.
 */
static void GenerateM1911ReloadProfile(bool is_empty, float stress, M1911ReloadProfile *p) {
    static int prev_extract_bias = 0;
    static int prev_insert_bias  = 0;

    memset(p, 0, sizeof(*p));
    p->is_empty = is_empty;
    p->stress_at_start = Clamp(stress, 0.0f, 1.0f);
    p->tremor_seed = ReloadRandRange(0.0f, 62.8f);

    float spd_tilt    = ReloadRandRange(0.88f, 1.14f);
    float spd_extract = (prev_extract_bias > 0) ? ReloadRandRange(0.80f, 1.02f)
                      : (prev_extract_bias < 0) ? ReloadRandRange(0.98f, 1.22f)
                      : ReloadRandRange(0.80f, 1.22f);
    float spd_belt    = ReloadRandRange(0.84f, 1.18f);
    float spd_insert  = (prev_insert_bias > 0)  ? ReloadRandRange(0.78f, 1.02f)
                      : (prev_insert_bias < 0)  ? ReloadRandRange(0.98f, 1.22f)
                      : ReloadRandRange(0.78f, 1.22f);
    float spd_rack    = ReloadRandRange(0.84f, 1.18f);

    prev_extract_bias = (spd_extract > 1.02f) ? +1 : ((spd_extract < 0.98f) ? -1 : 0);
    prev_insert_bias  = (spd_insert  > 1.02f) ? +1 : ((spd_insert  < 0.98f) ? -1 : 0);

    float urgency = 1.0f + 0.09f * p->stress_at_start;
    spd_tilt *= urgency;
    spd_belt *= urgency;

    if (p->stress_at_start >= 0.25f) {
        float fumble_prob = Clamp((p->stress_at_start - 0.25f) / 0.60f, 0.0f, 1.0f) * 0.65f;
        if (ReloadRand01() < fumble_prob) {
            p->has_mag_fumble = true;
            p->fumble_sign  = (ReloadRand01() < 0.5f) ? -1.0f : +1.0f;
            p->fumble_amp_x = ReloadRandRange(0.011f, 0.015f) * (0.85f + 0.30f * p->stress_at_start);
            p->fumble_amp_z = ReloadRandRange(0.007f, 0.011f) * (0.85f + 0.30f * p->stress_at_start);
        }
    }
    if (is_empty && p->stress_at_start >= 0.50f) {
        float slip_prob = 0.22f + 0.20f * Clamp((p->stress_at_start - 0.50f) / 0.50f, 0.0f, 1.0f);
        if (ReloadRand01() < slip_prob) {
            p->has_slide_hesitate = true;
        }
    }

    float fumble_extra = p->has_mag_fumble ? ReloadRandRange(0.28f, 0.44f) : 0.0f;
    float slip_extra   = p->has_slide_hesitate ? ReloadRandRange(0.18f, 0.28f) : 0.0f;

    if (!is_empty) {
        float ok[6] = { 0.00f, 0.28f, 0.68f, 1.00f, 1.44f, 1.85f };
        for (int i = 0; i < 6; i++) p->out_knots[i] = ok[i];
        p->in_knots[0] = 0.00f;
        p->in_knots[1] = p->in_knots[0] + (ok[1] - ok[0]) / spd_tilt;
        p->in_knots[2] = p->in_knots[1] + (ok[2] - ok[1]) / spd_extract;
        p->in_knots[3] = p->in_knots[2] + (ok[3] - ok[2]) / spd_belt;
        p->in_knots[4] = p->in_knots[3] + (ok[4] - ok[3]) / spd_insert + fumble_extra;
        p->in_knots[5] = p->in_knots[4] + (ok[5] - ok[4]) / spd_rack;
        p->fumble_hit_t = p->in_knots[3] + (p->in_knots[4] - p->in_knots[3]) * 0.44f;
    } else {
        float ok[6] = { 0.00f, 0.22f, 0.78f, 1.26f, 1.66f, 2.15f };
        for (int i = 0; i < 6; i++) p->out_knots[i] = ok[i];
        p->in_knots[0] = 0.00f;
        p->in_knots[1] = p->in_knots[0] + (ok[1] - ok[0]) / spd_tilt;
        p->in_knots[2] = p->in_knots[1] + (ok[2] - ok[1]) / spd_belt;
        p->in_knots[3] = p->in_knots[2] + (ok[3] - ok[2]) / spd_insert + fumble_extra;
        p->in_knots[4] = p->in_knots[3] + (ok[4] - ok[3]) / spd_rack + slip_extra;
        p->in_knots[5] = p->in_knots[4] + (ok[5] - ok[4]) / spd_tilt;
        p->fumble_hit_t = p->in_knots[2] + (p->in_knots[3] - p->in_knots[2]) * 0.44f;
        p->slide_slip_t = p->in_knots[3] + (p->in_knots[4] - p->in_knots[3]) * 0.48f;
    }
    p->total_dur = p->in_knots[5];

    p->tilt_pitch_delta = ReloadRandRange(-4.0f, +4.0f);
    p->tilt_yaw_delta   = ReloadRandRange(-5.0f, +5.0f);
    p->tilt_roll_delta  = ReloadRandRange(-6.0f, +6.0f);
    p->gun_y_delta      = ReloadRandRange(-0.007f, +0.008f);
    p->tap_scale        = ReloadRandRange(0.78f, 1.28f) * (p->has_mag_fumble ? 1.18f : 1.0f);
    p->flick_scale      = ReloadRandRange(0.75f, 1.30f);
    p->slingshot_extra  = ReloadRandRange(0.00f, 0.14f);
    p->hunt_sign        = (ReloadRand01() < 0.5f) ? -1.0f : +1.0f;
    p->hunt_amp         = ReloadRandRange(0.0030f, 0.0060f);
}

/**
 * @brief Maps real elapsed reload time through piecewise-linear sub-phase knots.
 *
 * @param[in] t_real  Elapsed real seconds since reload start.
 * @param[in] in_k    Warped real-time knot array of length n.
 * @param[in] out_k   Canonical choreography knot array of length n.
 * @param[in] n       Number of knots.
 * @return Canonical choreography timestamp.
 */
static float WarpReloadPhaseTime(float t_real, const float *in_k, const float *out_k, int n) {
    if (t_real <= in_k[0]) return out_k[0];
    if (t_real >= in_k[n - 1]) return out_k[n - 1];
    for (int i = 0; i < n - 1; i++) {
        if (t_real <= in_k[i + 1]) {
            float span = in_k[i + 1] - in_k[i];
            float u = (span > 1e-5f) ? ((t_real - in_k[i]) / span) : 0.0f;
            return Lerp(out_k[i], out_k[i + 1], u);
        }
    }
    return out_k[n - 1];
}

/**
 * @brief Evaluates a subtle multifrequency adrenaline tremor vector.
 *
 * Uses three incommensurate frequencies (~5.9 Hz, ~9.5 Hz, ~14.7 Hz) scaled
 * by 0.5 * stress^1.4.
 * @param[in] t_sec   Monotonic simulation clock in seconds.
 * @param[in] stress  Unified stress level in [0, 1].
 * @param[in] seed    Phase offset differentiating independent limbs.
 * @return 3-axis normalized tremor offset vector.
 */
static Vector3 EvalAdrenalineTremor(float t_sec, float stress, float seed) {
    float s = Clamp(stress, 0.0f, 1.0f);
    if (s < 0.05f) return (Vector3){ 0.0f, 0.0f, 0.0f };
    float amp = 0.5f * powf(s, 1.4f);
    float a1 = t_sec * 59.7f + seed;
    float a2 = t_sec * 92.4f + seed * 1.7f;
    float a3 = t_sec * 37.1f + seed * 0.6f;
    return (Vector3){
        (0.55f * sinf(a1) + 0.32f * sinf(a2 + 1.1f) + 0.25f * sinf(a3)) * amp,
        (0.52f * cosf(a1 * 0.94f + 0.7f) + 0.35f * sinf(a2 * 1.06f) + 0.22f * cosf(a3)) * amp,
        (0.50f * sinf(a1 * 1.08f + 2.1f) + 0.30f * cosf(a2)) * amp
    };
}

/**
 * @brief Evaluates procedural diegetic Mag Check pose while R is held.
 */
static void EvaluateM1911MagCheck(float hold_p, bool r_held, float ui_alpha, float breath_t,
                                  float stress, float now_sec, M1911ReloadState *out) {
    memset(out, 0, sizeof(*out));
    out->mag_scale = 1.0f;
    if (hold_p <= 0.001f) return;

    float p = InspectSmoothStep(0.0f, 1.0f, hold_p);
    float tilt_w    = InspectSmoothStep(0.00f, 0.42f, hold_p);
    float pull_w    = InspectSmoothStep(0.14f, 0.62f, hold_p);
    float present_w = InspectSmoothStep(0.50f, 0.96f, hold_p);
    float settle_s  = sinf(breath_t * 2.1f) * (0.0020f + 0.0014f * stress) * present_w;
    Vector3 trem_mag = EvalAdrenalineTremor(now_sec, stress, 3.7f);

    out->active_blend = p;
    out->mode = M1911_ACT_MAG_CHECK;

    out->gun_pos_add   = (Vector3){ +0.018f * tilt_w, +0.082f * tilt_w + settle_s, +0.018f * tilt_w };
    out->gun_pitch_add = +24.0f * tilt_w;
    out->gun_yaw_add   = -28.0f * tilt_w;
    out->gun_roll_add  = -34.0f * tilt_w;

    Vector3 slide_out = Vector3Scale(M1911_MAG_DOWN_AXIS, 0.118f * pull_w);
    Vector3 present_off = {
        -0.088f * present_w + trem_mag.x * 0.0030f * present_w,
        +0.094f * present_w + settle_s * 1.2f + trem_mag.y * 0.0030f * present_w,
        -0.012f * present_w + trem_mag.z * 0.0020f * present_w
    };
    out->mag_pos_add = Vector3Add(slide_out, present_off);
    out->mag_rot_deg = (Vector3){
        +14.0f * present_w + trem_mag.y * 1.8f * present_w,
        +18.0f * present_w + trem_mag.x * 1.8f * present_w,
        +16.0f * present_w + trem_mag.z * 2.0f * present_w
    };

    out->lhand_mag_blend  = InspectSmoothStep(0.04f, 0.30f, hold_p);
    out->lhand_pinch_t    = InspectSmoothStep(0.12f, 0.44f, hold_p);
    out->rthumb_release_t = InspectWindow(hold_p, 0.04f, 0.14f, 0.24f, 0.38f);
    out->mag_check_ui_alpha = (r_held && present_w > 0.35f) ? ui_alpha : 0.0f;
}

/**
 * @brief Evaluates procedural tactical reload.
 */
static void EvaluateM1911TacReload(float t_real, const M1911ReloadProfile *prof,
                                   float stress, float now_sec, M1911ReloadState *out) {
    memset(out, 0, sizeof(*out));
    out->mag_scale = 1.0f;
    if (!prof || t_real <= 0.0f || t_real >= prof->total_dur) return;

    float t = WarpReloadPhaseTime(t_real, prof->in_knots, prof->out_knots, 6);
    float eff_stress = fmaxf(stress, prof->stress_at_start * 0.85f);
    Vector3 trem = EvalAdrenalineTremor(now_sec, eff_stress, prof->tremor_seed);

    float w_all  = InspectWindow(t, 0.00f, 0.20f, 1.56f, 1.85f);
    float w_tilt = InspectWindow(t, 0.00f, 0.28f, 1.48f, 1.82f);
    out->active_blend = w_all;
    out->mode = M1911_ACT_RELOAD_TAC;

    float tap_bump = InspectWindow(t, 1.38f, 1.44f, 1.47f, 1.58f) * prof->tap_scale;

    out->gun_pos_add = (Vector3){
        +0.010f * w_tilt,
        (+0.072f + prof->gun_y_delta) * w_tilt + 0.014f * tap_bump,
        +0.022f * w_tilt
    };
    out->gun_pitch_add = (+26.0f + prof->tilt_pitch_delta) * w_tilt + 6.0f * tap_bump;
    out->gun_yaw_add   = (-28.0f + prof->tilt_yaw_delta)   * w_tilt;
    out->gun_roll_add  = (-38.0f + prof->tilt_roll_delta)  * w_tilt + 5.0f * tap_bump;

    float extract_dist = 0.0f;
    Vector3 extra_mag_off = { 0.0f, 0.0f, 0.0f };
    Vector3 extra_mag_rot = { 0.0f, 0.0f, 0.0f };

    if (t < 0.28f) {
        extract_dist = 0.0f;
    } else if (t < 0.68f) {
        extract_dist = 0.165f * InspectSmoothStep(0.28f, 0.68f, t);
    } else if (t < 1.00f) {
        extract_dist = 0.185f;
        out->mag_scale = 0.0f;
    } else if (t < 1.44f) {
        float u = Clamp((t - 1.00f) / (1.44f - 1.00f), 0.0f, 1.0f);
        if (prof->has_mag_fumble) {
            if (u < 0.44f) {
                float a = InspectSmoothStep(0.00f, 0.44f, u);
                extract_dist = Lerp(0.165f, 0.044f, a);
                float off_w = sinf(a * PI * 0.5f);
                extra_mag_off.x = prof->fumble_sign * prof->fumble_amp_x * off_w;
                extra_mag_off.z = prof->fumble_amp_z * off_w;
                extra_mag_rot.z = prof->fumble_sign * 9.5f * off_w;
                extra_mag_rot.x = 6.0f * off_w;
            } else if (u < 0.68f) {
                float b = InspectSmoothStep(0.44f, 0.68f, u);
                float back_arc = sinf(b * PI);
                extract_dist = 0.044f + 0.026f * back_arc;
                float corr = 1.0f - b;
                extra_mag_off.x = prof->fumble_sign * prof->fumble_amp_x * corr;
                extra_mag_off.z = prof->fumble_amp_z * corr;
                extra_mag_rot.z = prof->fumble_sign * 9.5f * corr;
                extra_mag_rot.x = 6.0f * corr;
            } else {
                float c = InspectSmoothStep(0.68f, 1.00f, u);
                extract_dist = Lerp(0.044f, 0.0f, c);
            }
            float rim_jolt = InspectWindow(u, 0.40f, 0.44f, 0.46f, 0.56f);
            out->gun_pitch_add += 4.5f * rim_jolt;
            out->gun_roll_add  += prof->fumble_sign * 5.5f * rim_jolt;
        } else {
            extract_dist = 0.165f * (1.0f - InspectSmoothStep(0.0f, 1.0f, u));
            float hunt_w = sinf(u * PI);
            hunt_w *= hunt_w;
            extra_mag_off.x = prof->hunt_sign * prof->hunt_amp * hunt_w;
            extra_mag_rot.z = prof->hunt_sign * 3.5f * hunt_w;
        }
        float free_w = Clamp(extract_dist / 0.06f, 0.0f, 1.0f);
        extra_mag_off.x += trem.x * 0.0032f * free_w;
        extra_mag_off.y += trem.y * 0.0026f * free_w;
        extra_mag_off.z += trem.z * 0.0024f * free_w;
    } else {
        extract_dist = 0.0f;
    }
    out->mag_pos_add = Vector3Add(Vector3Scale(M1911_MAG_DOWN_AXIS, extract_dist), extra_mag_off);
    out->mag_rot_deg = extra_mag_rot;

    float grab_out = InspectWindow(t, 0.06f, 0.26f, 0.64f, 0.72f);
    float seat_in  = InspectWindow(t, 0.90f, 1.00f, 1.44f, 1.66f);
    out->lhand_mag_blend  = Clamp(grab_out + seat_in, 0.0f, 1.0f);
    out->lhand_belt_blend = InspectWindow(t, 0.60f, 0.72f, 0.88f, 1.00f);
    out->lhand_pinch_t    = InspectWindow(t, 0.18f, 0.30f, 1.42f, 1.56f);
    out->rthumb_release_t = InspectWindow(t, 0.10f, 0.22f, 0.32f, 0.44f);
}

/**
 * @brief Evaluates procedural empty reload from slide-lock (drops 3D mag, seats fresh, releases slide).
 */
static void EvaluateM1911EmptyReload(float t_real, const M1911ReloadProfile *prof,
                                     float stress, float now_sec, M1911ReloadState *out) {
    memset(out, 0, sizeof(*out));
    out->mag_scale = 1.0f;
    if (!prof || t_real <= 0.0f || t_real >= prof->total_dur) return;

    float t = WarpReloadPhaseTime(t_real, prof->in_knots, prof->out_knots, 6);
    float eff_stress = fmaxf(stress, prof->stress_at_start * 0.85f);
    Vector3 trem = EvalAdrenalineTremor(now_sec, eff_stress, prof->tremor_seed);

    float w_all  = InspectWindow(t, 0.00f, 0.18f, 1.88f, 2.15f);
    float w_tilt = InspectWindow(t, 0.00f, 0.24f, 1.32f, 1.62f);
    float w_rack = InspectWindow(t, 1.34f, 1.54f, 1.76f, 2.04f);
    float tap_bump = InspectWindow(t, 1.22f, 1.27f, 1.30f, 1.40f) * prof->tap_scale;
    float flick    = InspectWindow(t, 0.14f, 0.23f, 0.26f, 0.38f) * prof->flick_scale;

    out->active_blend = w_all;
    out->mode = M1911_ACT_RELOAD_EMPTY;

    out->gun_pos_add = (Vector3){
        +0.012f * w_tilt - 0.008f * w_rack,
        (+0.076f + prof->gun_y_delta) * w_tilt + 0.016f * tap_bump + 0.036f * w_rack,
        +0.022f * w_tilt + 0.022f * w_rack
    };
    out->gun_pitch_add = (+28.0f + prof->tilt_pitch_delta) * w_tilt + 7.0f * flick + 6.0f * tap_bump + 14.0f * w_rack;
    out->gun_yaw_add   = (-30.0f + prof->tilt_yaw_delta)   * w_tilt - 16.0f * w_rack;
    out->gun_roll_add  = (-42.0f + prof->tilt_roll_delta)  * w_tilt - 10.0f * flick - 26.0f * w_rack;

    Vector3 extra_mag_off = { 0.0f, 0.0f, 0.0f };
    Vector3 extra_mag_rot = { 0.0f, 0.0f, 0.0f };
    if (t >= 0.22f && t < 0.78f) {
        out->mag_scale = 0.0f;
        out->mag_pos_add = Vector3Scale(M1911_MAG_DOWN_AXIS, 0.170f);
    } else if (t >= 0.78f && t < 1.26f) {
        float u = Clamp((t - 0.78f) / (1.26f - 0.78f), 0.0f, 1.0f);
        float dist = 0.0f;
        if (prof->has_mag_fumble) {
            if (u < 0.44f) {
                float a = InspectSmoothStep(0.00f, 0.44f, u);
                dist = Lerp(0.170f, 0.046f, a);
                float off_w = sinf(a * PI * 0.5f);
                extra_mag_off.x = prof->fumble_sign * prof->fumble_amp_x * off_w;
                extra_mag_off.z = prof->fumble_amp_z * off_w;
                extra_mag_rot.z = prof->fumble_sign * 10.0f * off_w;
                extra_mag_rot.x = 6.5f * off_w;
            } else if (u < 0.68f) {
                float b = InspectSmoothStep(0.44f, 0.68f, u);
                float back_arc = sinf(b * PI);
                dist = 0.046f + 0.028f * back_arc;
                float corr = 1.0f - b;
                extra_mag_off.x = prof->fumble_sign * prof->fumble_amp_x * corr;
                extra_mag_off.z = prof->fumble_amp_z * corr;
                extra_mag_rot.z = prof->fumble_sign * 10.0f * corr;
                extra_mag_rot.x = 6.5f * corr;
            } else {
                float c = InspectSmoothStep(0.68f, 1.00f, u);
                dist = Lerp(0.046f, 0.0f, c);
            }
            float rim_jolt = InspectWindow(u, 0.40f, 0.44f, 0.46f, 0.56f);
            out->gun_pitch_add += 5.0f * rim_jolt;
            out->gun_roll_add  += prof->fumble_sign * 6.0f * rim_jolt;
        } else {
            dist = 0.170f * (1.0f - InspectSmoothStep(0.0f, 1.0f, u));
            float hunt_w = sinf(u * PI);
            hunt_w *= hunt_w;
            extra_mag_off.x = prof->hunt_sign * prof->hunt_amp * hunt_w;
            extra_mag_rot.z = prof->hunt_sign * 3.8f * hunt_w;
        }
        float free_w = Clamp(dist / 0.06f, 0.0f, 1.0f);
        extra_mag_off.x += trem.x * 0.0034f * free_w;
        extra_mag_off.y += trem.y * 0.0028f * free_w;
        extra_mag_off.z += trem.z * 0.0024f * free_w;
        out->mag_pos_add = Vector3Add(Vector3Scale(M1911_MAG_DOWN_AXIS, dist), extra_mag_off);
        out->mag_rot_deg = extra_mag_rot;
    } else {
        out->mag_pos_add = (Vector3){ 0.0f, 0.0f, 0.0f };
    }

    float slide_pull = (0.14f + prof->slingshot_extra) * InspectWindow(t, 1.50f, 1.61f, 1.65f, 1.70f);
    if (prof->has_slide_hesitate) {
        float slip_w = InspectWindow(t, 1.38f, 1.45f, 1.49f, 1.56f);
        slide_pull += 0.06f * slip_w;
        out->gun_roll_add  += 4.5f * slip_w;
        out->gun_pitch_add -= 3.0f * slip_w;
    }
    out->slide_override = slide_pull;

    out->lhand_belt_blend  = InspectWindow(t, 0.08f, 0.30f, 0.62f, 0.78f);
    out->lhand_mag_blend   = InspectWindow(t, 0.68f, 0.78f, 1.26f, 1.40f);
    out->lhand_slide_blend = InspectWindow(t, 1.32f, 1.52f, 1.72f, 1.96f);
    out->lhand_pinch_t     = InspectWindow(t, 0.56f, 0.76f, 1.26f, 1.38f);
    out->rthumb_release_t  = InspectWindow(t, 0.06f, 0.18f, 0.26f, 0.38f);
}

static void SolveSayoriWorldArmIK(ModelAnimation *anim, Model sayoriModel,
                                  Matrix invBodyMat, Matrix gunWorldMat, Matrix gunAnchor,
                                  const SayoriArmChainIdx *ch, bool is_right,
                                  float wall_lift_t, bool is_crouching, float look_pitch_deg,
                                  Vector3 arm_posed_base, Vector3 sh_posed_base,
                                  Quaternion spine_accum_rot, Vector3 chest_center,
                                  float shear_z, float shear_yaw,
                                  float jog_blend, float jog_gait_cycle,
                                  const M1911InspectState *inspect,
                                  const M1911ReloadState *reload) {
    if (!anim || !anim->keyframePoses || !anim->keyframePoses[0]) return;
    if (ch->sh < 0 || ch->arm < 0 || ch->elbow < 0 || ch->wrist < 0) return;

    float look_dn_t = Clamp((-look_pitch_deg - 12.0f) / 58.0f, 0.0f, 1.0f);
    look_dn_t = look_dn_t * look_dn_t * (3.0f - 2.0f * look_dn_t);
    float look_up_t = Clamp((look_pitch_deg - 18.0f) / 62.0f, 0.0f, 1.0f);
    look_up_t = look_up_t * look_up_t * (3.0f - 2.0f * look_up_t);

    Matrix gunToModel = MatrixMultiply(gunWorldMat, invBodyMat);

    Vector3 sh_bind       = sh_posed_base;
    Vector3 arm_bind_rest = sayoriModel.skeleton.bindPose[ch->arm].translation;
    Vector3 elbow_bind    = sayoriModel.skeleton.bindPose[ch->elbow].translation;
    Vector3 wrist_bind    = sayoriModel.skeleton.bindPose[ch->wrist].translation;
    Vector3 sh_bind_rest  = sayoriModel.skeleton.bindPose[ch->sh].translation;

    float L1 = Vector3Distance(arm_bind_rest, elbow_bind);
    float L2 = Vector3Distance(elbow_bind, wrist_bind);

    Vector3 F_bind = Vector3Normalize(Vector3Subtract(wrist_bind, elbow_bind));
    Vector3 T_raw_bind = { 0.0f, 0.0f, 1.0f };
    Vector3 T_bind = Vector3Normalize(Vector3Subtract(T_raw_bind, Vector3Scale(F_bind, Vector3DotProduct(T_raw_bind, F_bind))));

    Quaternion q_wrist_delta;
    Vector3 palm_offset_bind;
    Vector3 P_bind_ref;
    Vector3 wrist_target;
    Vector3 S;
    Vector3 pole;

    if (is_right) {
        Vector3 P_bind = Vector3CrossProduct(T_bind, F_bind);
        P_bind_ref = P_bind;
        palm_offset_bind = Vector3Add(
            Vector3Add(Vector3Scale(F_bind, 0.056f), Vector3Scale(T_bind, 0.008f)),
            Vector3Scale(P_bind, 0.014f)
        );

        Vector3 F_gun = Vector3Normalize((Vector3){ -0.22f, -0.17f, -0.96f });
        Vector3 P_raw = Vector3Normalize((Vector3){ -0.96f, +0.06f, +0.22f });
        Vector3 P_gun = Vector3Normalize(Vector3Subtract(P_raw, Vector3Scale(F_gun, Vector3DotProduct(P_raw, F_gun))));
        Vector3 T_gun = Vector3CrossProduct(F_gun, P_gun);

        Vector3 T_mod = Vector3Normalize(TransformDirByMatrix(T_gun, gunToModel));
        Vector3 F_mod = Vector3Normalize(TransformDirByMatrix(F_gun, gunToModel));
        Vector3 P_mod = Vector3CrossProduct(T_mod, F_mod);

        q_wrist_delta = QuaternionFromBasisMapping(T_bind, F_bind, P_bind, T_mod, F_mod, P_mod);

        Vector3 socket_gun = { +0.015f, -0.022f, +0.008f };
        Vector3 socket_mod = Vector3Transform(socket_gun, gunToModel);
        wrist_target = Vector3Subtract(socket_mod, Vector3RotateByQuaternion(palm_offset_bind, q_wrist_delta));

        Vector3 reach_vec = Vector3Subtract(wrist_target, arm_posed_base);
        Vector3 reach_chest = Vector3RotateByQuaternion(reach_vec, QuaternionInvert(spine_accum_rot));
        float elev_ang = Clamp((reach_chest.y - 0.02f) * 1.15f, -0.18f, 0.36f);
        float prot_ang = Clamp((reach_chest.z - 0.12f) * 1.10f,  0.00f, 0.38f);
        Quaternion q_clav_local = QuaternionMultiply(
            QuaternionFromAxisAngle((Vector3){0, 1, 0}, +prot_ang),
            QuaternionFromAxisAngle((Vector3){0, 0, 1}, -elev_ang)
        );
        Quaternion q_clav = QuaternionMultiply(spine_accum_rot, q_clav_local);
        Vector3 clav_bind_offset = Vector3Subtract(arm_bind_rest, sh_bind_rest);
        S = Vector3Add(sh_bind, Vector3RotateByQuaternion(clav_bind_offset, q_clav));
        anim->keyframePoses[0][ch->sh].translation = sh_bind;
        anim->keyframePoses[0][ch->sh].rotation = QuaternionMultiply(q_clav, sayoriModel.skeleton.bindPose[ch->sh].rotation);
        if (ch->sh_c >= 0) {
            anim->keyframePoses[0][ch->sh_c].translation = S;
            anim->keyframePoses[0][ch->sh_c].rotation = QuaternionMultiply(q_clav, sayoriModel.skeleton.bindPose[ch->sh_c].rotation);
        }

        float tuck = (is_crouching ? 0.12f : 0.0f) + wall_lift_t * 0.22f;
        Vector3 local_pole = Vector3Normalize((Vector3){
            -0.44f - look_up_t * 0.20f - look_dn_t * 0.04f + tuck,
            -0.82f - wall_lift_t * 0.20f,
            Lerp(-0.36f, -0.18f, look_dn_t) + look_up_t * 0.12f
        });
        pole = Vector3RotateByQuaternion(local_pole, spine_accum_rot);
    } else {
        Vector3 P_bind = Vector3CrossProduct(F_bind, T_bind);
        P_bind_ref = P_bind;
        palm_offset_bind = Vector3Add(
            Vector3Add(Vector3Scale(F_bind, 0.058f), Vector3Scale(T_bind, 0.008f)),
            Vector3Scale(P_bind, 0.014f)
        );

        Vector3 F_gun = Vector3Normalize((Vector3){ +0.28f, -0.14f, -0.95f });
        Vector3 P_raw = Vector3Normalize((Vector3){ +0.95f, +0.08f, +0.28f });

        float drop_t  = inspect ? inspect->hand_drop_t   : 0.0f;
        float reach_t = inspect ? inspect->press_reach_t : 0.0f;
        float pull_t  = inspect ? inspect->press_pull_t  : 0.0f;

        float r_mag_t   = reload ? reload->lhand_mag_blend   : 0.0f;
        float r_belt_t  = reload ? reload->lhand_belt_blend  : 0.0f;
        float r_slide_t = reload ? reload->lhand_slide_blend : 0.0f;

        if (drop_t > 0.001f) {
            Vector3 F_drop = Vector3Normalize((Vector3){ +0.18f, -0.34f, -0.92f });
            Vector3 P_drop = Vector3Normalize((Vector3){ +0.88f, +0.38f, +0.28f });
            F_gun = Vector3Normalize(Vector3Lerp(F_gun, F_drop, drop_t));
            P_raw = Vector3Normalize(Vector3Lerp(P_raw, P_drop, drop_t));
        }
        if (reach_t > 0.001f) {
            Vector3 F_press = Vector3Normalize((Vector3){ +0.46f, +0.52f, -0.72f });
            Vector3 P_press = Vector3Normalize((Vector3){ +0.86f, -0.38f, +0.34f });
            F_gun = Vector3Normalize(Vector3Lerp(F_gun, F_press, reach_t));
            P_raw = Vector3Normalize(Vector3Lerp(P_raw, P_press, reach_t));
        }
        if (r_mag_t > 0.001f) {
            bool is_mag_check = (reload->mode == M1911_ACT_MAG_CHECK);
            Vector3 F_mag = is_mag_check
                ? Vector3Normalize((Vector3){ +0.26f, +0.46f, -0.85f })
                : Vector3Normalize((Vector3){ +0.32f, +0.38f, -0.87f });
            Vector3 P_mag = is_mag_check
                ? Vector3Normalize((Vector3){ +0.20f, +0.30f, +0.93f })
                : Vector3Normalize((Vector3){ +0.76f, +0.34f, +0.55f });
            F_gun = Vector3Normalize(Vector3Lerp(F_gun, F_mag, r_mag_t));
            P_raw = Vector3Normalize(Vector3Lerp(P_raw, P_mag, r_mag_t));
        }
        if (r_slide_t > 0.001f) {
            Vector3 F_sl = Vector3Normalize((Vector3){ +0.44f, +0.48f, -0.76f });
            Vector3 P_sl = Vector3Normalize((Vector3){ +0.86f, -0.36f, +0.36f });
            F_gun = Vector3Normalize(Vector3Lerp(F_gun, F_sl, r_slide_t));
            P_raw = Vector3Normalize(Vector3Lerp(P_raw, P_sl, r_slide_t));
        }

        Vector3 P_gun = Vector3Normalize(Vector3Subtract(P_raw, Vector3Scale(F_gun, Vector3DotProduct(P_raw, F_gun))));
        Vector3 T_gun = Vector3CrossProduct(P_gun, F_gun);

        Vector3 F_mod = Vector3Normalize(TransformDirByMatrix(F_gun, gunToModel));
        Vector3 T_mod = Vector3Normalize(TransformDirByMatrix(T_gun, gunToModel));
        Vector3 P_mod = Vector3CrossProduct(F_mod, T_mod);

        q_wrist_delta = QuaternionFromBasisMapping(F_bind, T_bind, P_bind, F_mod, T_mod, P_mod);

        if (fabsf(shear_yaw) > 0.001f) {
            Quaternion q_shear = QuaternionFromAxisAngle((Vector3){ 0.0f, 1.0f, 0.0f }, shear_yaw * DEG2RAD);
            q_wrist_delta = QuaternionMultiply(q_shear, q_wrist_delta);
        }

        Vector3 socket_gun = { -0.016f + shear_z * 0.18f, -0.026f, -0.002f - shear_z };
        if (drop_t > 0.001f) {
            Vector3 socket_drop = { -0.044f, -0.056f, +0.018f };
            socket_gun = Vector3Lerp(socket_gun, socket_drop, drop_t);
        }
        if (reach_t > 0.001f) {
            Vector3 socket_press = { -0.016f, +0.022f, -0.124f + 0.0175f * pull_t };
            socket_gun = Vector3Lerp(socket_gun, socket_press, reach_t);
        }
        if (r_mag_t > 0.001f) {
            bool is_mag_check = (reload->mode == M1911_ACT_MAG_CHECK);
            Vector3 mag_base_local = is_mag_check
                ? (Vector3){
                    +0.015f + reload->mag_pos_add.x,
                    -0.040f + reload->mag_pos_add.y,
                    -0.010f + reload->mag_pos_add.z
                  }
                : (Vector3){
                    +0.006f + reload->mag_pos_add.x,
                    -0.048f + reload->mag_pos_add.y,
                    +0.006f + reload->mag_pos_add.z
                  };
            socket_gun = Vector3Lerp(socket_gun, mag_base_local, r_mag_t);
        }
        if (r_slide_t > 0.001f) {
            float sl_pull = reload ? reload->slide_override : 0.0f;
            Vector3 socket_sl = { -0.016f, +0.040f, -0.028f + 0.038f + 0.015f * sl_pull };
            socket_gun = Vector3Lerp(socket_gun, socket_sl, r_slide_t);
        }
        Vector3 socket_mod = Vector3Transform(socket_gun, gunToModel);
        Vector3 wrist_target_gun = Vector3Subtract(socket_mod, Vector3RotateByQuaternion(palm_offset_bind, q_wrist_delta));
        wrist_target = wrist_target_gun;

        if (r_belt_t > 0.001f) {
            Vector3 belt_off_thorax = { +0.030f, -0.340f, +0.165f };
            Vector3 wrist_target_belt = Vector3Add(
                arm_posed_base,
                Vector3RotateByQuaternion(belt_off_thorax, spine_accum_rot)
            );
            wrist_target = Vector3Lerp(wrist_target, wrist_target_belt, r_belt_t);
        }

        if (jog_blend > 0.001f) {
            float jog_fwd = sinf(jog_gait_cycle);
            float jog_up  = cosf(jog_gait_cycle * 2.0f);
            Vector3 jog_off_thorax = {
                -0.018f - 0.028f * jog_fwd,
                -0.095f + 0.058f * jog_fwd + 0.010f * jog_up,
                +0.275f + 0.040f * jog_fwd
            };
            Vector3 wrist_target_jog = Vector3Add(
                arm_posed_base,
                Vector3RotateByQuaternion(jog_off_thorax, spine_accum_rot)
            );
            wrist_target = Vector3Lerp(wrist_target_gun, wrist_target_jog, jog_blend);
        }

        Vector3 reach_vec = Vector3Subtract(wrist_target, arm_posed_base);
        Vector3 reach_chest = Vector3RotateByQuaternion(reach_vec, QuaternionInvert(spine_accum_rot));
        float elev_ang = Clamp((reach_chest.y - 0.02f) * 1.15f, -0.18f, 0.36f);
        float prot_ang = Clamp((reach_chest.z - 0.10f) * 1.25f,  0.00f, 0.42f);
        Quaternion q_clav_local = QuaternionMultiply(
            QuaternionFromAxisAngle((Vector3){0, 1, 0}, -prot_ang),
            QuaternionFromAxisAngle((Vector3){0, 0, 1}, +elev_ang)
        );
        Quaternion q_clav = QuaternionMultiply(spine_accum_rot, q_clav_local);
        Vector3 clav_bind_offset = Vector3Subtract(arm_bind_rest, sh_bind_rest);
        S = Vector3Add(sh_bind, Vector3RotateByQuaternion(clav_bind_offset, q_clav));
        anim->keyframePoses[0][ch->sh].translation = sh_bind;
        anim->keyframePoses[0][ch->sh].rotation = QuaternionMultiply(q_clav, sayoriModel.skeleton.bindPose[ch->sh].rotation);
        if (ch->sh_c >= 0) {
            anim->keyframePoses[0][ch->sh_c].translation = S;
            anim->keyframePoses[0][ch->sh_c].rotation = QuaternionMultiply(q_clav, sayoriModel.skeleton.bindPose[ch->sh_c].rotation);
        }

        float tuck = (is_crouching ? 0.12f : 0.0f) + wall_lift_t * 0.22f + reach_t * 0.25f;
        Vector3 local_pole_gun = Vector3Normalize((Vector3){
            +0.36f + look_up_t * 0.18f + look_dn_t * 0.04f - tuck,
            -0.86f - wall_lift_t * 0.20f - reach_t * 0.35f,
            Lerp(-0.34f, -0.16f, look_dn_t) + look_up_t * 0.12f
        });
        Vector3 local_pole_jog = Vector3Normalize((Vector3){ +0.38f, -0.82f, -0.42f });
        Vector3 local_pole = Vector3Lerp(local_pole_gun, local_pole_jog, jog_blend);
        pole = Vector3RotateByQuaternion(local_pole, spine_accum_rot);
    }

    Vector3 sw = Vector3Subtract(wrist_target, S);
    float d = Vector3Length(sw);
    float max_d = (L1 + L2) * 0.992f;
    float min_d = fabsf(L1 - L2) + 0.035f;
    Vector3 u_sw = (d > 1e-5f) ? Vector3Scale(sw, 1.0f / d) : (Vector3){0, 0, 1};
    float d_clamped = Clamp(d, min_d, max_d);
    Vector3 W = Vector3Add(S, Vector3Scale(u_sw, d_clamped));

    float cos_a = Clamp((L1 * L1 + d_clamped * d_clamped - L2 * L2) / (2.0f * L1 * d_clamped), -1.0f, 1.0f);
    float sin_a = sqrtf(fmaxf(0.0f, 1.0f - cos_a * cos_a));

    Vector3 bend_dir = Vector3Subtract(pole, Vector3Scale(u_sw, Vector3DotProduct(pole, u_sw)));
    if (Vector3LengthSqr(bend_dir) < 1e-6f) bend_dir = (Vector3){ 0.0f, -1.0f, 0.0f };
    bend_dir = Vector3Normalize(bend_dir);

    float inspect_suppress_swivel = inspect ? inspect->active_blend : 0.0f;
    float base_clr = ChestSwivelClearance(S, u_sw, W, L1, cos_a, sin_a, bend_dir, 0.0f, chest_center, spine_accum_rot);
    if (base_clr < 1.0f && inspect_suppress_swivel < 0.5f) {
        float sgn = is_right ? -1.0f : +1.0f;
        const float step = 3.0f * DEG2RAD;
        float best_theta = 0.0f;
        float best_val = base_clr;
        bool found = false;
        for (int k = 1; k <= 14 && !found; k++) {
            float th = k * step;
            float val = ChestSwivelClearance(S, u_sw, W, L1, cos_a, sin_a, bend_dir, sgn * th, chest_center, spine_accum_rot);
            if (val > best_val) {
                best_val = val;
                best_theta = sgn * th;
            }
            if (val >= 1.0f) {
                float lo = (k - 1) * step, hi = th;
                for (int it = 0; it < 6; it++) {
                    float mid = 0.5f * (lo + hi);
                    float vm = ChestSwivelClearance(S, u_sw, W, L1, cos_a, sin_a, bend_dir, sgn * mid, chest_center, spine_accum_rot);
                    if (vm >= 1.0f) hi = mid; else lo = mid;
                }
                best_theta = sgn * hi;
                found = true;
            }
        }
        bend_dir = Vector3Normalize(Vector3RotateByAxisAngle(bend_dir, u_sw, best_theta));
    }

    Vector3 E = Vector3Add(S, Vector3Add(Vector3Scale(u_sw, L1 * cos_a), Vector3Scale(bend_dir, L1 * sin_a)));

    Vector3 u_up_bind = Vector3Normalize(Vector3Subtract(elbow_bind, arm_bind_rest));
    Vector3 u_up_cur  = Vector3Normalize(Vector3Subtract(E, S));
    Quaternion q_up   = QuaternionFromVector3ToVector3(u_up_bind, u_up_cur);

    anim->keyframePoses[0][ch->arm].translation = S;
    anim->keyframePoses[0][ch->arm].rotation = QuaternionMultiply(q_up, sayoriModel.skeleton.bindPose[ch->arm].rotation);

    int up_tw_bones[3] = { ch->arm_tw1, ch->arm_tw, ch->arm_tw3 };
    for (int i = 0; i < 3; i++) {
        int tb = up_tw_bones[i];
        if (tb < 0) continue;
        Vector3 off = Vector3Subtract(sayoriModel.skeleton.bindPose[tb].translation, arm_bind_rest);
        anim->keyframePoses[0][tb].translation = Vector3Add(S, Vector3RotateByQuaternion(off, q_up));
        anim->keyframePoses[0][tb].rotation = QuaternionMultiply(q_up, sayoriModel.skeleton.bindPose[tb].rotation);
    }

    Vector3 u_fore_cur = Vector3Normalize(Vector3Subtract(W, E));
    Quaternion q_fore_swing = QuaternionFromVector3ToVector3(F_bind, u_fore_cur);

    if (!is_right && reload && reload->active_blend > 0.001f) {
        float r_straight = fmaxf(reload->lhand_mag_blend, fmaxf(reload->lhand_belt_blend, reload->lhand_slide_blend));
        if (r_straight > 0.001f) {
            Vector3 P_want_local;
            if (reload->mode == M1911_ACT_MAG_CHECK) {
                P_want_local = Vector3Normalize((Vector3){ -0.18f, +0.30f, -0.94f });
            } else if (reload->lhand_slide_blend > reload->lhand_mag_blend && reload->lhand_slide_blend > reload->lhand_belt_blend) {
                P_want_local = Vector3Normalize((Vector3){ -0.74f, -0.52f, -0.42f });
            } else {
                P_want_local = Vector3Normalize((Vector3){ -0.76f, +0.34f, -0.55f });
            }
            Vector3 P_rel_raw = Vector3RotateByQuaternion(P_want_local, spine_accum_rot);
            Vector3 P_rel_ortho = Vector3Subtract(P_rel_raw, Vector3Scale(u_fore_cur, Vector3DotProduct(P_rel_raw, u_fore_cur)));
            if (Vector3LengthSqr(P_rel_ortho) > 1e-6f) {
                P_rel_ortho = Vector3Normalize(P_rel_ortho);
                Vector3 F_rel_mod = u_fore_cur;
                Vector3 P_rel_mod = P_rel_ortho;
                Vector3 T_rel_mod = Vector3CrossProduct(P_rel_mod, F_rel_mod);
                Quaternion q_wrist_rel = QuaternionFromBasisMapping(F_bind, T_bind, P_bind_ref, F_rel_mod, T_rel_mod, P_rel_mod);
                q_wrist_delta = QuaternionSlerp(q_wrist_delta, q_wrist_rel, Clamp(r_straight, 0.0f, 1.0f));
            }
        }
    }

    if (!is_right && jog_blend > 0.001f) {
        Vector3 P_jog_raw = Vector3RotateByQuaternion(Vector3Normalize((Vector3){ -0.94f, -0.22f, +0.25f }), spine_accum_rot);
        Vector3 P_jog_ortho = Vector3Normalize(Vector3Subtract(P_jog_raw, Vector3Scale(u_fore_cur, Vector3DotProduct(P_jog_raw, u_fore_cur))));
        Vector3 F_jog_mod = Vector3Normalize(Vector3Add(u_fore_cur, Vector3Scale(P_jog_ortho, -0.14f)));
        Vector3 P_jog_mod = Vector3Normalize(Vector3Subtract(P_jog_ortho, Vector3Scale(F_jog_mod, Vector3DotProduct(P_jog_ortho, F_jog_mod))));
        Vector3 T_jog_mod = Vector3CrossProduct(P_jog_mod, F_jog_mod);
        Quaternion q_wrist_jog = QuaternionFromBasisMapping(F_bind, T_bind, P_bind_ref, F_jog_mod, T_jog_mod, P_jog_mod);
        q_wrist_delta = QuaternionSlerp(q_wrist_delta, q_wrist_jog, jog_blend);
    }

    Vector3 P_swing = Vector3RotateByQuaternion(P_bind_ref, q_fore_swing);
    Vector3 P_wrist = Vector3RotateByQuaternion(P_bind_ref, q_wrist_delta);
    Vector3 P_wrist_perp = Vector3Subtract(P_wrist, Vector3Scale(u_fore_cur, Vector3DotProduct(P_wrist, u_fore_cur)));
    float twist_ang = 0.0f;
    if (Vector3LengthSqr(P_wrist_perp) > 1e-6f) {
        P_wrist_perp = Vector3Normalize(P_wrist_perp);
        twist_ang = atan2f(Vector3DotProduct(Vector3CrossProduct(P_swing, P_wrist_perp), u_fore_cur),
                           Clamp(Vector3DotProduct(P_swing, P_wrist_perp), -1.0f, 1.0f));
        twist_ang = Clamp(twist_ang, -1.85f, 1.85f);
    }

    anim->keyframePoses[0][ch->elbow].translation = E;
    anim->keyframePoses[0][ch->elbow].rotation = QuaternionMultiply(q_fore_swing, sayoriModel.skeleton.bindPose[ch->elbow].rotation);

    int fore_tw_bones[4] = { ch->hand_tw1, ch->hand_tw2, ch->hand_tw, ch->hand_tw3 };
    float fore_fracs[4]  = { 0.30f, 0.52f, 0.65f, 0.82f };
    for (int i = 0; i < 4; i++) {
        int tb = fore_tw_bones[i];
        if (tb < 0) continue;
        Quaternion q_seg = QuaternionMultiply(QuaternionFromAxisAngle(u_fore_cur, twist_ang * fore_fracs[i]), q_fore_swing);
        Vector3 off = Vector3Subtract(sayoriModel.skeleton.bindPose[tb].translation, elbow_bind);
        anim->keyframePoses[0][tb].translation = Vector3Add(E, Vector3RotateByQuaternion(off, q_fore_swing));
        anim->keyframePoses[0][tb].rotation = QuaternionMultiply(q_seg, sayoriModel.skeleton.bindPose[tb].rotation);
    }

    anim->keyframePoses[0][ch->wrist].translation = W;
    anim->keyframePoses[0][ch->wrist].rotation = QuaternionMultiply(q_wrist_delta, sayoriModel.skeleton.bindPose[ch->wrist].rotation);
}

/**
 * @brief Bone indices for the five finger chains of one hand (3 joints each).
 *
 * -1 = bone absent.
 */
typedef struct {
    int thumb[3];
    int index[3];
    int middle[3];
    int ring[3];
    int little[3];
} SayoriHandFingers;

/**
 * @brief Poses a 3-bone finger chain relative to its wrist.
 *
 * Propagates the wrist's posed delta down the chain (each joint keeps
 * its bind-pose offset rotated by the accumulated delta), then applies
 * a per-joint curl rotation.
 * @param[in,out] anim     Target animation (keyframePoses[0] is modified).
 * @param[in]     sayori   Model with bind pose.
 * @param[in]     wrist_b  Wrist bone index (chain root).
 * @param[in]     chain    3 bone indices, proximal -> distal.
 * @param[in]     q_curl0, q_curl1, q_curl2  Extra local rotation per joint.
 * @note No-op if any chain index or the wrist is -1.
 */
static void ApplyFingerChain(ModelAnimation *anim, const Model *sayori,
                             int wrist_b, const int chain[3],
                             Quaternion q_curl0, Quaternion q_curl1, Quaternion q_curl2) {
    if (!anim || !anim->keyframePoses || !anim->keyframePoses[0]) return;
    if (chain[0] < 0 || chain[1] < 0 || chain[2] < 0 || wrist_b < 0) return;

    Transform *poses = anim->keyframePoses[0];
    const Transform *bind = sayori->skeleton.bindPose;

    Vector3 wrist_posed_pos = poses[wrist_b].translation;
    Quaternion wrist_posed_rot = poses[wrist_b].rotation;

    Quaternion q_w_delta = QuaternionMultiply(wrist_posed_rot, QuaternionInvert(bind[wrist_b].rotation));

    Vector3 off0 = Vector3Subtract(bind[chain[0]].translation, bind[wrist_b].translation);
    poses[chain[0]].translation = Vector3Add(wrist_posed_pos, Vector3RotateByQuaternion(off0, q_w_delta));
    poses[chain[0]].rotation = QuaternionMultiply(QuaternionMultiply(q_w_delta, bind[chain[0]].rotation), q_curl0);

    Quaternion q_p0_delta = QuaternionMultiply(poses[chain[0]].rotation, QuaternionInvert(bind[chain[0]].rotation));
    Vector3 off1 = Vector3Subtract(bind[chain[1]].translation, bind[chain[0]].translation);
    poses[chain[1]].translation = Vector3Add(poses[chain[0]].translation, Vector3RotateByQuaternion(off1, q_p0_delta));
    poses[chain[1]].rotation = QuaternionMultiply(QuaternionMultiply(q_p0_delta, bind[chain[1]].rotation), q_curl1);

    Quaternion q_p1_delta = QuaternionMultiply(poses[chain[1]].rotation, QuaternionInvert(bind[chain[1]].rotation));
    Vector3 off2 = Vector3Subtract(bind[chain[2]].translation, bind[chain[1]].translation);
    poses[chain[2]].translation = Vector3Add(poses[chain[1]].translation, Vector3RotateByQuaternion(off2, q_p1_delta));
    poses[chain[2]].rotation = QuaternionMultiply(QuaternionMultiply(q_p1_delta, bind[chain[2]].rotation), q_curl2);
}

/**
 * @brief Grip pressure, recoil reflex, and ADS tension state for hand posing.
 */
typedef struct {
    float r_flex_add;      // right hand middle/ring/little flexion delta (deg)
    float r_adduct_add;    // right hand finger adduction delta (deg)
    float r_thumb_clamp;   // right thumb frame/safety clamping pressure (deg)
    float trigger_kick;    // trigger finger reactive separation (deg)
    float l_wrap_add;      // left hand wrap clamping flexion delta (deg)
    float l_thumb_press;   // left thumb dust-cover clamping pressure (deg)
} SayoriGripDynamics;

/**
 * @brief Poses both hands for the active weapon grip (pistol only).
 */
static void ApplySayoriHandGrip(ModelAnimation *anim, Model sayoriModel,
                                int wrist_r, int wrist_l,
                                const SayoriHandFingers *f_r, const SayoriHandFingers *f_l,
                                int cur_wp, float trigger_travel, float wall_lift_t, bool is_sprinting,
                                float jog_blend, const M1911InspectState *inspect,
                                const M1911ReloadState *reload,
                                const SayoriGripDynamics *grip) {
    if (cur_wp != 1) return;

    float insp_blend = inspect ? inspect->active_blend   : 0.0f;
    float drop_t     = inspect ? inspect->hand_drop_t    : 0.0f;
    float reach_t    = inspect ? inspect->press_reach_t  : 0.0f;
    float pull_t     = inspect ? inspect->press_pull_t   : 0.0f;
    float safety_t   = inspect ? inspect->safety_check_t : 0.0f;

    float rel_blend  = reload ? reload->active_blend     : 0.0f;
    float r_pinch_t  = reload ? reload->lhand_pinch_t    : 0.0f;
    float r_slide_t  = reload ? reload->lhand_slide_blend: 0.0f;
    float r_magrel_t = reload ? reload->rthumb_release_t : 0.0f;
    float eff_reach  = fmaxf(reach_t, r_slide_t);

    float r_flex     = grip ? grip->r_flex_add : 0.0f;
    float r_adduct   = grip ? grip->r_adduct_add : 0.0f;
    float r_th       = grip ? grip->r_thumb_clamp : 0.0f;
    float trig_kick  = grip ? grip->trigger_kick : 0.0f;
    float l_wrap     = grip ? grip->l_wrap_add : 0.0f;
    float l_th       = grip ? grip->l_thumb_press : 0.0f;

    Quaternion q_mid0 = QuaternionMultiply(
        QuaternionFromAxisAngle((Vector3){0, 0, 1}, -r_adduct * DEG2RAD),
        QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+74.0f + r_flex) * DEG2RAD)
    );
    Quaternion q_mid1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+82.0f + r_flex * 0.9f) * DEG2RAD);
    Quaternion q_mid2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-45.0f - r_flex * 0.6f) * DEG2RAD);
    ApplyFingerChain(anim, &sayoriModel, wrist_r, f_r->middle, q_mid0, q_mid1, q_mid2);

    Quaternion q_ring0 = QuaternionMultiply(
        QuaternionFromAxisAngle((Vector3){0, 0, 1}, -r_adduct * 0.6f * DEG2RAD),
        QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+78.0f + r_flex * 0.95f) * DEG2RAD)
    );
    Quaternion q_ring1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+86.0f + r_flex * 0.85f) * DEG2RAD);
    Quaternion q_ring2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-48.0f - r_flex * 0.55f) * DEG2RAD);
    ApplyFingerChain(anim, &sayoriModel, wrist_r, f_r->ring, q_ring0, q_ring1, q_ring2);

    Quaternion q_lit0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+82.0f + r_flex * 0.9f) * DEG2RAD);
    Quaternion q_lit1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+88.0f + r_flex * 0.8f) * DEG2RAD);
    Quaternion q_lit2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-50.0f - r_flex * 0.5f) * DEG2RAD);
    ApplyFingerChain(anim, &sayoriModel, wrist_r, f_r->little, q_lit0, q_lit1, q_lit2);

    Quaternion q_th0_r = QuaternionMultiply(
        QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+14.0f - 8.0f * safety_t + 12.0f * r_magrel_t + r_th) * DEG2RAD),
        QuaternionFromAxisAngle((Vector3){0, 0, 1}, (+10.0f - 14.0f * safety_t + 10.0f * r_magrel_t - r_th * 0.6f) * DEG2RAD)
    );
    Quaternion q_th1_r = QuaternionMultiply(
        QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+12.0f + 10.0f * r_magrel_t + r_th * 0.7f) * DEG2RAD),
        QuaternionFromAxisAngle((Vector3){0, 0, 1}, (-14.0f + 10.0f * safety_t - 6.0f * r_magrel_t) * DEG2RAD)
    );
    Quaternion q_th2_r = QuaternionFromAxisAngle((Vector3){0, 0, 1}, (-18.0f + 12.0f * safety_t) * DEG2RAD);
    ApplyFingerChain(anim, &sayoriModel, wrist_r, f_r->thumb, q_th0_r, q_th1_r, q_th2_r);

    if (is_sprinting || wall_lift_t > 0.40f || insp_blend > 0.25f || rel_blend > 0.20f) {
        Quaternion q_idx0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +14.0f * DEG2RAD);
        Quaternion q_idx1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +12.0f * DEG2RAD);
        Quaternion q_idx2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -6.0f * DEG2RAD);
        ApplyFingerChain(anim, &sayoriModel, wrist_r, f_r->index, q_idx0, q_idx1, q_idx2);
    } else {
        float base_prep = (cur_wp == 1 && wall_lift_t < 0.2f) ? 46.0f : 40.0f;
        float pull_deg  = base_prep + trigger_travel * 18.0f + trig_kick;
        float mid_curl  = 52.0f + trigger_travel * 16.0f + trig_kick * 0.8f;
        float tip_curl  = 28.0f + trigger_travel * 12.0f + trig_kick * 0.5f;
        Quaternion q_idx0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +pull_deg * DEG2RAD);
        Quaternion q_idx1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +mid_curl * DEG2RAD);
        Quaternion q_idx2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -tip_curl * DEG2RAD);
        ApplyFingerChain(anim, &sayoriModel, wrist_r, f_r->index, q_idx0, q_idx1, q_idx2);
    }

    Quaternion q_idx_aim_l  = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){0, 0, 1}, -10.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 1, 0}, +12.0f * DEG2RAD));
    Quaternion q_ring_aim_l = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){0, 0, 1}, +10.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 1, 0}, -12.0f * DEG2RAD));
    Quaternion q_lit_aim_l  = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){0, 0, 1}, +20.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 1, 0}, -24.0f * DEG2RAD));

    Quaternion q_idx_wrap0 = QuaternionMultiply(q_idx_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-64.0f - l_wrap) * DEG2RAD));
    Quaternion q_idx_wrap1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-72.0f - l_wrap * 0.95f) * DEG2RAD);
    Quaternion q_idx_wrap2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+38.0f + l_wrap * 0.6f) * DEG2RAD);

    Quaternion q_mid_wrap0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-68.0f - l_wrap) * DEG2RAD);
    Quaternion q_mid_wrap1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-76.0f - l_wrap * 0.95f) * DEG2RAD);
    Quaternion q_mid_wrap2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+40.0f + l_wrap * 0.6f) * DEG2RAD);

    Quaternion q_ring_wrap0 = QuaternionMultiply(q_ring_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-72.0f - l_wrap * 0.95f) * DEG2RAD));
    Quaternion q_ring_wrap1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-78.0f - l_wrap * 0.9f) * DEG2RAD);
    Quaternion q_ring_wrap2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+42.0f + l_wrap * 0.55f) * DEG2RAD);

    Quaternion q_lit_wrap0 = QuaternionMultiply(q_lit_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-74.0f - l_wrap * 0.9f) * DEG2RAD));
    Quaternion q_lit_wrap1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-80.0f - l_wrap * 0.85f) * DEG2RAD);
    Quaternion q_lit_wrap2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+44.0f + l_wrap * 0.5f) * DEG2RAD);

    Quaternion q_th_wrap0 = QuaternionMultiply(
        QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-14.0f - l_th * 0.6f) * DEG2RAD),
        QuaternionFromAxisAngle((Vector3){0, 0, 1}, (+10.0f + l_th) * DEG2RAD)
    );
    Quaternion q_th_wrap1 = QuaternionMultiply(
        QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-12.0f - l_th * 0.5f) * DEG2RAD),
        QuaternionFromAxisAngle((Vector3){0, 0, 1}, (+12.0f + l_th * 0.8f) * DEG2RAD)
    );
    Quaternion q_th_wrap2 = QuaternionFromAxisAngle((Vector3){0, 0, 1}, (+14.0f + l_th * 0.6f) * DEG2RAD);

    if (drop_t > 0.01f) {
        Quaternion q_idx_drop0 = QuaternionMultiply(q_idx_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -38.0f * DEG2RAD));
        Quaternion q_idx_drop1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -44.0f * DEG2RAD);
        Quaternion q_idx_drop2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +22.0f * DEG2RAD);
        q_idx_wrap0 = QuaternionSlerp(q_idx_wrap0, q_idx_drop0, drop_t);
        q_idx_wrap1 = QuaternionSlerp(q_idx_wrap1, q_idx_drop1, drop_t);
        q_idx_wrap2 = QuaternionSlerp(q_idx_wrap2, q_idx_drop2, drop_t);

        Quaternion q_mid_drop0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -44.0f * DEG2RAD);
        Quaternion q_mid_drop1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -50.0f * DEG2RAD);
        Quaternion q_mid_drop2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +25.0f * DEG2RAD);
        q_mid_wrap0 = QuaternionSlerp(q_mid_wrap0, q_mid_drop0, drop_t);
        q_mid_wrap1 = QuaternionSlerp(q_mid_wrap1, q_mid_drop1, drop_t);
        q_mid_wrap2 = QuaternionSlerp(q_mid_wrap2, q_mid_drop2, drop_t);

        Quaternion q_ring_drop0 = QuaternionMultiply(q_ring_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -50.0f * DEG2RAD));
        Quaternion q_ring_drop1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -56.0f * DEG2RAD);
        Quaternion q_ring_drop2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +28.0f * DEG2RAD);
        q_ring_wrap0 = QuaternionSlerp(q_ring_wrap0, q_ring_drop0, drop_t);
        q_ring_wrap1 = QuaternionSlerp(q_ring_wrap1, q_ring_drop1, drop_t);
        q_ring_wrap2 = QuaternionSlerp(q_ring_wrap2, q_ring_drop2, drop_t);

        Quaternion q_lit_drop0 = QuaternionMultiply(q_lit_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -56.0f * DEG2RAD));
        Quaternion q_lit_drop1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -62.0f * DEG2RAD);
        Quaternion q_lit_drop2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +30.0f * DEG2RAD);
        q_lit_wrap0 = QuaternionSlerp(q_lit_wrap0, q_lit_drop0, drop_t);
        q_lit_wrap1 = QuaternionSlerp(q_lit_wrap1, q_lit_drop1, drop_t);
        q_lit_wrap2 = QuaternionSlerp(q_lit_wrap2, q_lit_drop2, drop_t);
    }

    if (r_pinch_t > 0.01f) {
        Quaternion q_idx_mp0 = QuaternionMultiply(q_idx_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -46.0f * DEG2RAD));
        Quaternion q_idx_mp1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -58.0f * DEG2RAD);
        Quaternion q_idx_mp2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +34.0f * DEG2RAD);
        q_idx_wrap0 = QuaternionSlerp(q_idx_wrap0, q_idx_mp0, r_pinch_t);
        q_idx_wrap1 = QuaternionSlerp(q_idx_wrap1, q_idx_mp1, r_pinch_t);
        q_idx_wrap2 = QuaternionSlerp(q_idx_wrap2, q_idx_mp2, r_pinch_t);

        Quaternion q_mid_mp0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -56.0f * DEG2RAD);
        Quaternion q_mid_mp1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -68.0f * DEG2RAD);
        Quaternion q_mid_mp2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +38.0f * DEG2RAD);
        q_mid_wrap0 = QuaternionSlerp(q_mid_wrap0, q_mid_mp0, r_pinch_t);
        q_mid_wrap1 = QuaternionSlerp(q_mid_wrap1, q_mid_mp1, r_pinch_t);
        q_mid_wrap2 = QuaternionSlerp(q_mid_wrap2, q_mid_mp2, r_pinch_t);

        Quaternion q_ring_mp0 = QuaternionMultiply(q_ring_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -64.0f * DEG2RAD));
        Quaternion q_ring_mp1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -74.0f * DEG2RAD);
        Quaternion q_ring_mp2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +42.0f * DEG2RAD);
        q_ring_wrap0 = QuaternionSlerp(q_ring_wrap0, q_ring_mp0, r_pinch_t);
        q_ring_wrap1 = QuaternionSlerp(q_ring_wrap1, q_ring_mp1, r_pinch_t);
        q_ring_wrap2 = QuaternionSlerp(q_ring_wrap2, q_ring_mp2, r_pinch_t);

        Quaternion q_lit_mp0 = QuaternionMultiply(q_lit_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -68.0f * DEG2RAD));
        Quaternion q_lit_mp1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -78.0f * DEG2RAD);
        Quaternion q_lit_mp2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +44.0f * DEG2RAD);
        q_lit_wrap0 = QuaternionSlerp(q_lit_wrap0, q_lit_mp0, r_pinch_t);
        q_lit_wrap1 = QuaternionSlerp(q_lit_wrap1, q_lit_mp1, r_pinch_t);
        q_lit_wrap2 = QuaternionSlerp(q_lit_wrap2, q_lit_mp2, r_pinch_t);

        Quaternion q_th_mp0 = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0}, -22.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 0, 1}, +24.0f * DEG2RAD));
        Quaternion q_th_mp1 = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0}, -16.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 0, 1}, +28.0f * DEG2RAD));
        Quaternion q_th_mp2 = QuaternionFromAxisAngle((Vector3){0, 0, 1}, +24.0f * DEG2RAD);
        q_th_wrap0 = QuaternionSlerp(q_th_wrap0, q_th_mp0, r_pinch_t);
        q_th_wrap1 = QuaternionSlerp(q_th_wrap1, q_th_mp1, r_pinch_t);
        q_th_wrap2 = QuaternionSlerp(q_th_wrap2, q_th_mp2, r_pinch_t);
    }

    if (eff_reach > 0.01f) {
        float pinch_tight = pull_t * 10.0f + r_slide_t * 6.0f;
        Quaternion q_idx_pr0 = QuaternionMultiply(q_idx_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-52.0f - pinch_tight) * DEG2RAD));
        Quaternion q_idx_pr1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (-72.0f - pinch_tight) * DEG2RAD);
        Quaternion q_idx_pr2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, (+42.0f + pinch_tight * 0.5f) * DEG2RAD);
        q_idx_wrap0 = QuaternionSlerp(q_idx_wrap0, q_idx_pr0, eff_reach);
        q_idx_wrap1 = QuaternionSlerp(q_idx_wrap1, q_idx_pr1, eff_reach);
        q_idx_wrap2 = QuaternionSlerp(q_idx_wrap2, q_idx_pr2, eff_reach);

        Quaternion q_mid_pr0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -78.0f * DEG2RAD);
        Quaternion q_mid_pr1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -88.0f * DEG2RAD);
        Quaternion q_mid_pr2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +48.0f * DEG2RAD);
        q_mid_wrap0 = QuaternionSlerp(q_mid_wrap0, q_mid_pr0, eff_reach);
        q_mid_wrap1 = QuaternionSlerp(q_mid_wrap1, q_mid_pr1, eff_reach);
        q_mid_wrap2 = QuaternionSlerp(q_mid_wrap2, q_mid_pr2, eff_reach);

        Quaternion q_ring_pr0 = QuaternionMultiply(q_ring_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -82.0f * DEG2RAD));
        Quaternion q_ring_pr1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -92.0f * DEG2RAD);
        Quaternion q_ring_pr2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +52.0f * DEG2RAD);
        q_ring_wrap0 = QuaternionSlerp(q_ring_wrap0, q_ring_pr0, eff_reach);
        q_ring_wrap1 = QuaternionSlerp(q_ring_wrap1, q_ring_pr1, eff_reach);
        q_ring_wrap2 = QuaternionSlerp(q_ring_wrap2, q_ring_pr2, eff_reach);

        Quaternion q_lit_pr0 = QuaternionMultiply(q_lit_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -86.0f * DEG2RAD));
        Quaternion q_lit_pr1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -95.0f * DEG2RAD);
        Quaternion q_lit_pr2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +55.0f * DEG2RAD);
        q_lit_wrap0 = QuaternionSlerp(q_lit_wrap0, q_lit_pr0, eff_reach);
        q_lit_wrap1 = QuaternionSlerp(q_lit_wrap1, q_lit_pr1, eff_reach);
        q_lit_wrap2 = QuaternionSlerp(q_lit_wrap2, q_lit_pr2, eff_reach);

        Quaternion q_th_pr0 = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0}, -20.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 0, 1}, (+20.0f + pinch_tight * 0.8f) * DEG2RAD));
        Quaternion q_th_pr1 = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0}, -14.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 0, 1}, (+26.0f + pinch_tight * 0.6f) * DEG2RAD));
        Quaternion q_th_pr2 = QuaternionFromAxisAngle((Vector3){0, 0, 1}, +28.0f * DEG2RAD);
        q_th_wrap0 = QuaternionSlerp(q_th_wrap0, q_th_pr0, eff_reach);
        q_th_wrap1 = QuaternionSlerp(q_th_wrap1, q_th_pr1, eff_reach);
        q_th_wrap2 = QuaternionSlerp(q_th_wrap2, q_th_pr2, eff_reach);
    }

    if (jog_blend > 0.05f) {
        Quaternion q_idx_jog0 = QuaternionMultiply(q_idx_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -72.0f * DEG2RAD));
        Quaternion q_idx_jog1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -82.0f * DEG2RAD);
        Quaternion q_idx_jog2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +45.0f * DEG2RAD);

        Quaternion q_mid_jog0 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -76.0f * DEG2RAD);
        Quaternion q_mid_jog1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -86.0f * DEG2RAD);
        Quaternion q_mid_jog2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +48.0f * DEG2RAD);

        Quaternion q_ring_jog0 = QuaternionMultiply(q_ring_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -80.0f * DEG2RAD));
        Quaternion q_ring_jog1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -90.0f * DEG2RAD);
        Quaternion q_ring_jog2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +51.0f * DEG2RAD);

        Quaternion q_lit_jog0 = QuaternionMultiply(q_lit_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -84.0f * DEG2RAD));
        Quaternion q_lit_jog1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -94.0f * DEG2RAD);
        Quaternion q_lit_jog2 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +54.0f * DEG2RAD);

        Quaternion q_th_jog0 = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0}, -18.0f * DEG2RAD),
                                                  QuaternionFromAxisAngle((Vector3){0, 0, 1}, +18.0f * DEG2RAD));
        Quaternion q_th_jog1 = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0}, -14.0f * DEG2RAD),
                                                  QuaternionFromAxisAngle((Vector3){0, 0, 1}, +28.0f * DEG2RAD));
        Quaternion q_th_jog2 = QuaternionFromAxisAngle((Vector3){0, 0, 1}, +32.0f * DEG2RAD);

        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->index,  QuaternionSlerp(q_idx_wrap0,  q_idx_jog0,  jog_blend),
                                                                  QuaternionSlerp(q_idx_wrap1,  q_idx_jog1,  jog_blend),
                                                                  QuaternionSlerp(q_idx_wrap2,  q_idx_jog2,  jog_blend));
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->middle, QuaternionSlerp(q_mid_wrap0,  q_mid_jog0,  jog_blend),
                                                                  QuaternionSlerp(q_mid_wrap1,  q_mid_jog1,  jog_blend),
                                                                  QuaternionSlerp(q_mid_wrap2,  q_mid_jog2,  jog_blend));
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->ring,   QuaternionSlerp(q_ring_wrap0, q_ring_jog0, jog_blend),
                                                                  QuaternionSlerp(q_ring_wrap1, q_ring_jog1, jog_blend),
                                                                  QuaternionSlerp(q_ring_wrap2, q_ring_jog2, jog_blend));
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->little, QuaternionSlerp(q_lit_wrap0,  q_lit_jog0,  jog_blend),
                                                                  QuaternionSlerp(q_lit_wrap1,  q_lit_jog1,  jog_blend),
                                                                  QuaternionSlerp(q_lit_wrap2,  q_lit_jog2,  jog_blend));
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->thumb,  QuaternionSlerp(q_th_wrap0,   q_th_jog0,   jog_blend),
                                                                  QuaternionSlerp(q_th_wrap1,   q_th_jog1,   jog_blend),
                                                                  QuaternionSlerp(q_th_wrap2,   q_th_jog2,   jog_blend));
    } else {
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->index,  q_idx_wrap0,  q_idx_wrap1,  q_idx_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->middle, q_mid_wrap0,  q_mid_wrap1,  q_mid_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->ring,   q_ring_wrap0, q_ring_wrap1, q_ring_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->little, q_lit_wrap0,  q_lit_wrap1,  q_lit_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->thumb,  q_th_wrap0,   q_th_wrap1,   q_th_wrap2);
    }
}

/**
 * @brief One bullet-impact spark particle.
 *
 * pos/vel in world space; life/max_life in seconds (alpha = life/max_life).
 */
typedef struct {
    Vector3 pos;
    Vector3 vel;
    float life;
    float max_life;
    Color color;
} BulletSpark;
#define MAX_SPARKS 64
static BulletSpark world_sparks[MAX_SPARKS] = {0};

/**
 * @brief Emits 6 spark particles at a bullet impact point.
 *
 * @param[in] hit_pos  Impact point (world space).
 * @param[in] norm     Impact normal (typically -ray_dir).
 * @param[in] col      Base color; alpha is overwritten by lifetime.
 * @note Dropped silently if the 64-slot pool is full.
 */
static void SpawnBulletSparks(Vector3 hit_pos, Vector3 norm, Color col) {
    for (int k = 0; k < 6; k++) {
        for (int i = 0; i < MAX_SPARKS; i++) {
            if (world_sparks[i].life <= 0.0f) {
                world_sparks[i].pos = hit_pos;
                float rx = ((float)GetRandomValue(-100, 100) / 100.0f) * 1.5f;
                float ry = ((float)GetRandomValue(50, 200) / 100.0f) * 1.5f;
                float rz = ((float)GetRandomValue(-100, 100) / 100.0f) * 1.5f;
                world_sparks[i].vel = (Vector3){ norm.x * 2.0f + rx, norm.y * 2.0f + ry, norm.z * 2.0f + rz };
                world_sparks[i].life = (float)GetRandomValue(15, 35) / 100.0f;
                world_sparks[i].max_life = world_sparks[i].life;
                world_sparks[i].color = col;
                break;
            }
        }
    }
}

/**
 * @brief One ejected shell brass casing with bounce physics.
 */
typedef struct {
    Vector3 pos;
    Vector3 vel;
    Vector3 axis;
    Vector3 spin;
    float life;
    float max_life;
    int bounces;
} ShellCasing;

/**
 * @brief One rising translucent gunpowder smoke billboard.
 */
typedef struct {
    Vector3 pos;
    Vector3 vel;
    float life;
    float max_life;
    float size;
    float grow_rate;
    float alpha_scale;
} SmokePuff;

#define MAX_CASINGS 24
#define MAX_SMOKE   24
#define MAX_DROPPED_MAGS 8
static ShellCasing world_casings[MAX_CASINGS] = {0};
static SmokePuff   world_smoke[MAX_SMOKE]     = {0};

/**
 * @brief Rigid-body state for a dropped empty magazine on the ground.
 */
typedef struct {
    Vector3 pos;
    Vector3 vel;
    Quaternion rot;
    Vector3 ang_vel;
    float life;
    float max_life;
    int bounces;
    bool settled;
} DroppedMag;
static DroppedMag world_mags[MAX_DROPPED_MAGS] = {0};

/**
 * @brief Spawns a physically simulated empty magazine at the grip magwell.
 *
 * Inherits player velocity plus a slight downward/forward impulse so the empty
 * magazine drops and bounces visibly in front of the player.
 * @param[in] gunWorldMat  Current M1911 world transform.
 * @param[in] playerVel    Current player world velocity.
 */
static void SpawnDroppedM1911Mag(Matrix gunWorldMat, Vector3 playerVel) {
    int slot = 0;
    float lowest_life = 1e9f;
    for (int i = 0; i < MAX_DROPPED_MAGS; i++) {
        if (world_mags[i].life <= 0.0f) {
            slot = i;
            break;
        }
        if (world_mags[i].life < lowest_life) {
            lowest_life = world_mags[i].life;
            slot = i;
        }
    }

    Vector3 mag_local = { 0.0f, -0.0243f, +0.0059f };
    Vector3 mag_world = Vector3Transform(mag_local, gunWorldMat);
    Vector3 down_dir  = Vector3Normalize(TransformDirByMatrix(M1911_MAG_DOWN_AXIS, gunWorldMat));
    Vector3 gun_right = Vector3Normalize((Vector3){ gunWorldMat.m0, gunWorldMat.m1, gunWorldMat.m2 });
    Vector3 gun_fwd   = Vector3Normalize((Vector3){ -gunWorldMat.m8, -gunWorldMat.m9, -gunWorldMat.m10 });

    Quaternion q_gun = QuaternionFromMatrix(gunWorldMat);
    Quaternion q_mag_local = QuaternionFromAxisAngle((Vector3){ 1.0f, 0.0f, 0.0f }, -12.4f * DEG2RAD);

    float jx = ((float)GetRandomValue(-100, 100) / 100.0f) * 0.14f;
    float jz = ((float)GetRandomValue(-100, 100) / 100.0f) * 0.14f;

    world_mags[slot].pos = Vector3Add(mag_world, Vector3Scale(down_dir, 0.045f));
    world_mags[slot].vel = Vector3Add(playerVel,
        Vector3Add(Vector3Scale(down_dir, 0.70f),
        Vector3Add(Vector3Scale(gun_fwd, 0.65f),
                   Vector3Add(Vector3Scale(gun_right, jx), (Vector3){ 0.0f, -0.10f, jz }))));
    world_mags[slot].rot = QuaternionNormalize(QuaternionMultiply(q_gun, q_mag_local));
    world_mags[slot].ang_vel = (Vector3){
        ((float)GetRandomValue(-28, 28)) * 0.12f,
        ((float)GetRandomValue(-22, 22)) * 0.10f,
        ((float)GetRandomValue(-32, 32)) * 0.12f
    };
    world_mags[slot].life = 15.0f;
    world_mags[slot].max_life = 15.0f;
    world_mags[slot].bounces = 0;
    world_mags[slot].settled = false;
}

/**
 * @brief Ejects one shell brass casing and spawns muzzle/port smoke wisps.
 *
 * @param[in] gunWorldMat  Current M1911 world transform.
 * @param[in] playerVel    Current player world velocity.
 */
static void SpawnM1911FiringFX(Matrix gunWorldMat, Vector3 playerVel) {
    Vector3 gun_right = Vector3Normalize((Vector3){ gunWorldMat.m0, gunWorldMat.m1, gunWorldMat.m2 });
    Vector3 gun_up    = Vector3Normalize((Vector3){ gunWorldMat.m4, gunWorldMat.m5, gunWorldMat.m6 });
    Vector3 gun_back  = Vector3Normalize((Vector3){ gunWorldMat.m8, gunWorldMat.m9, gunWorldMat.m10 });
    Vector3 gun_fwd   = Vector3Negate(gun_back);

    Vector3 port_world   = Vector3Transform((Vector3){ +0.015f, +0.044f, -0.042f }, gunWorldMat);
    Vector3 muzzle_world = Vector3Transform((Vector3){  0.000f, +0.0455f, -0.178f }, gunWorldMat);

    for (int i = 0; i < MAX_CASINGS; i++) {
        if (world_casings[i].life <= 0.0f) {
            float r_spd = 1.15f + ((float)GetRandomValue(0, 65) / 100.0f);
            float u_spd = 1.25f + ((float)GetRandomValue(0, 60) / 100.0f);
            float b_spd = 0.15f + ((float)GetRandomValue(0, 45) / 100.0f);
            world_casings[i].pos = port_world;
            world_casings[i].vel = Vector3Add(playerVel,
                Vector3Add(Vector3Scale(gun_right, r_spd),
                Vector3Add(Vector3Scale(gun_up, u_spd), Vector3Scale(gun_back, b_spd))));
            world_casings[i].axis = gun_fwd;
            world_casings[i].spin = (Vector3){
                (float)GetRandomValue(-18, 18),
                (float)GetRandomValue(-18, 18),
                (float)GetRandomValue(-18, 18)
            };
            world_casings[i].life = 3.2f;
            world_casings[i].max_life = 3.2f;
            world_casings[i].bounces = 0;
            break;
        }
    }

    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < MAX_SMOKE; i++) {
            if (world_smoke[i].life <= 0.0f) {
                bool is_port = (k == 2);
                float jx = ((float)GetRandomValue(-100, 100) / 100.0f) * 0.14f;
                float jy = ((float)GetRandomValue(20, 100) / 100.0f) * 0.22f;
                float jz = ((float)GetRandomValue(-100, 100) / 100.0f) * 0.14f;
                world_smoke[i].pos = is_port ? port_world : Vector3Add(muzzle_world, Vector3Scale(gun_fwd, 0.02f * k));
                Vector3 impulse = is_port
                    ? Vector3Add(Vector3Scale(gun_right, 0.18f), Vector3Scale(gun_up, 0.28f))
                    : Vector3Add(Vector3Scale(gun_fwd, 0.55f + 0.35f * k), Vector3Scale(gun_up, 0.18f));
                world_smoke[i].vel = Vector3Add(Vector3Scale(playerVel, 0.25f),
                    Vector3Add(impulse, (Vector3){ jx, jy, jz }));
                world_smoke[i].life = is_port ? 0.65f : (0.52f + 0.14f * k);
                world_smoke[i].max_life = world_smoke[i].life;
                world_smoke[i].size = is_port ? 0.045f : (0.068f + 0.020f * k);
                world_smoke[i].grow_rate = is_port ? 0.16f : 0.28f;
                world_smoke[i].alpha_scale = is_port ? 0.36f : 0.48f;
                break;
            }
        }
    }
}

static pthread_mutex_t input_mutex = PTHREAD_MUTEX_INITIALIZER;
static InputPacket current_input = {0};

/**
 * @brief Input thread: reads InputPackets from stdin forever.
 *
 * Full packets are merged into current_input under input_mutex:
 * mouse deltas are accumulated, all other fields overwritten
 * (time_of_day is ignored in arena mode 1, which runs its own
 * day/night cycle).
 * @param[in] arg  Unused.
 * @note Calls exit(0) on EOF or any short read - this is the process
 *       shutdown path when the host closes stdin.
 */
void *input_listener(void *arg) {
  InputPacket packet;
  while (1) {
    size_t bytes_read = fread(&packet, 1, sizeof(InputPacket), stdin);
    if (bytes_read == sizeof(InputPacket)) {
      pthread_mutex_lock(&input_mutex);
      current_input.w = packet.w;
      current_input.s = packet.s;
      current_input.a = packet.a;
      current_input.d = packet.d;
      current_input.left = packet.left;
      current_input.right = packet.right;
      current_input.up = packet.up;
      current_input.down = packet.down;
      current_input.space = packet.space;
      current_input.shift = packet.shift;
      current_input.ctrl = packet.ctrl;
      current_input.shoot = packet.shoot;
      current_input.mouse_dx += packet.mouse_dx;
      current_input.mouse_dy += packet.mouse_dy;

      if (is_arena_mode != 1) {
        current_cam.time_of_day = packet.time_of_day;
      }
      current_cam.lighting_quality = packet.lighting_quality;
      current_cam.shadows_enabled = packet.shadows_enabled;
      current_input.active_weapon = packet.active_weapon;
      current_input.bloom_enabled = packet.bloom_enabled;
      current_input.volumetric_clouds = packet.volumetric_clouds;
      current_input.rain_intensity = packet.rain_intensity;
      current_input.soft_shadows = packet.soft_shadows;
      current_input.is_aiming = packet.is_aiming;
      current_input.pistol_lvl = packet.pistol_lvl;
      current_input.shotgun_lvl = packet.shotgun_lvl;
      current_input.minigun_lvl = packet.minigun_lvl;
      current_input.flashlight_active = packet.flashlight_active;
      current_input.wp_hip_x = packet.wp_hip_x;
      current_input.wp_hip_y = packet.wp_hip_y;
      current_input.wp_hip_z = packet.wp_hip_z;
      current_input.wp_ads_x = packet.wp_ads_x;
      current_input.wp_ads_y = packet.wp_ads_y;
      current_input.wp_ads_z = packet.wp_ads_z;
      current_input.wp_pitch = packet.wp_pitch;
      current_input.wp_yaw = packet.wp_yaw;
      current_input.wp_roll = packet.wp_roll;
      current_input.wp_scale = packet.wp_scale;
      current_input.motion_blur_strength = packet.motion_blur_strength;
      pthread_mutex_unlock(&input_mutex);
    } else {
      exit(0);
    }
  }
  return NULL;
}

static int current_round = 0;
static float inter_round_timer = 0.0f;
static int yuritler_count = 0;
static int sniper_count = 0;
static float total_arena_time = 0.0f;
static float weather_timer = 5.0f;
static int weather_active = 0;

void StartNextArenaRound() {
  current_round++;
  inter_round_timer = 0.0f;
  SendEvent(30, current_round);

  // clean up bodys from previous rounds
  int write_idx = 0;
  for (int i = 0; i < num_enemies; i++) {
    if (enemies[i].state < 3) {
      enemies[write_idx++] = enemies[i];
    }
  }
  num_enemies = write_idx;

  // standard enemies (current_round guards)
  for (int s = 0; s < current_round; s++) {
    if (num_enemies >= MAX_ENEMIES || num_spawn_points == 0) break;
    int sp = rand() % num_spawn_points;
    float jx = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
    float jz = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
    enemies[num_enemies].x = spawn_points[sp].x + jx;
    enemies[num_enemies].z = spawn_points[sp].z + jz;
    enemies[num_enemies].type = 4;
    enemies[num_enemies].hp = 100.0f;
    enemies[num_enemies].max_hp = 100.0f;
    enemies[num_enemies].move_speed = 1.5f + ((float)(rand() % 100) / 100.0f - 0.5f) * 0.2f;
    enemies[num_enemies].damage = 10.0f;
    enemies[num_enemies].attack_range = 15.0f;
    enemies[num_enemies].timer = 1.0f;
    enemies[num_enemies].state = 1;
    enemies[num_enemies].y = 2.0f;
    enemies[num_enemies].move_timer = 0.0f;
    enemies[num_enemies].anim_frame = 0;
    enemies[num_enemies].burst_count = 0;
    enemies[num_enemies].reload_timer = 0.0f;
    enemies[num_enemies].dodge_timer = 0.0f;
    num_enemies++;
  }

  // yuritler Boss, every 10 rounds or 15% on even rounds
  int spawn_yuritler = 0;
  if (current_round % 10 == 0) {
    spawn_yuritler = 1;
  } else if (current_round % 2 == 0) {
    if (rand() % 100 < 15) spawn_yuritler = 1;
  }
  if (spawn_yuritler && num_enemies < MAX_ENEMIES && num_spawn_points > 0) {
    yuritler_count++;
    int sp = rand() % num_spawn_points;
    float jx = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
    float jz = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
    enemies[num_enemies].x = spawn_points[sp].x + jx;
    enemies[num_enemies].z = spawn_points[sp].z + jz;
    enemies[num_enemies].type = 9;
    enemies[num_enemies].hp = 150.0f + (yuritler_count - 1) * 50.0f;
    enemies[num_enemies].max_hp = enemies[num_enemies].hp;
    enemies[num_enemies].move_speed = 1.8f;
    enemies[num_enemies].damage = 5.0f;
    enemies[num_enemies].attack_range = 20.0f;
    enemies[num_enemies].timer = 1.0f;
    enemies[num_enemies].state = 1;
    enemies[num_enemies].y = 2.0f;
    enemies[num_enemies].move_timer = 0.0f;
    enemies[num_enemies].anim_frame = 0;
    enemies[num_enemies].burst_count = 0;
    enemies[num_enemies].reload_timer = 0.0f;
    enemies[num_enemies].dodge_timer = 0.0f;
    num_enemies++;
  }

  // elite enemies, every 5 rounds
  if (current_round % 5 == 0) {
    int num_elites = current_round / 5;
    for (int e = 0; e < num_elites; e++) {
      if (num_enemies >= MAX_ENEMIES || num_spawn_points == 0) break;
      int sp = rand() % num_spawn_points;
      float jx = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
      float jz = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
      enemies[num_enemies].x = spawn_points[sp].x + jx;
      enemies[num_enemies].z = spawn_points[sp].z + jz;
      enemies[num_enemies].type = 2;
      enemies[num_enemies].hp = 100.0f;
      enemies[num_enemies].max_hp = 100.0f;
      enemies[num_enemies].move_speed = 1.5f + ((float)(rand() % 100) / 100.0f - 0.5f) * 0.2f;
      enemies[num_enemies].damage = 4.0f;
      enemies[num_enemies].attack_range = 16.0f;
      enemies[num_enemies].timer = 1.0f;
      enemies[num_enemies].state = 1;
      enemies[num_enemies].y = 2.0f;
      enemies[num_enemies].move_timer = 0.0f;
      enemies[num_enemies].anim_frame = 0;
      enemies[num_enemies].burst_count = 0;
      enemies[num_enemies].reload_timer = 0.0f;
      enemies[num_enemies].dodge_timer = 0.0f;
      num_enemies++;
    }
  }

  // snipers, ddd rounds: 50% chance
  if (current_round % 2 != 0) {
    if (rand() % 100 < 50) {
      sniper_count++;
      for (int sn = 0; sn < sniper_count; sn++) {
        if (num_enemies >= MAX_ENEMIES || num_spawn_points == 0) break;
        int sp = rand() % num_spawn_points;
        float jx = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
        float jz = ((float)(rand() % 100) / 100.0f - 0.5f) * 0.6f;
        enemies[num_enemies].x = spawn_points[sp].x + jx;
        enemies[num_enemies].z = spawn_points[sp].z + jz;
        enemies[num_enemies].type = 3;
        enemies[num_enemies].hp = 100.0f;
        enemies[num_enemies].max_hp = 100.0f;
        enemies[num_enemies].move_speed = 3.0f;
        enemies[num_enemies].damage = 20.0f;
        enemies[num_enemies].attack_range = 28.0f;
        enemies[num_enemies].timer = 1.8f;
        enemies[num_enemies].state = 1;
        enemies[num_enemies].y = 2.0f;
        enemies[num_enemies].move_timer = 0.0f;
        enemies[num_enemies].anim_frame = 0;
        enemies[num_enemies].burst_count = 0;
        enemies[num_enemies].reload_timer = 0.0f;
        enemies[num_enemies].dodge_timer = 0.0f;
        num_enemies++;
      }
    }
  }
}

/**
 * @brief Six frustum planes as Vector4 (xyz = unit normal, w = offset).
 *
 * Order: left, right, bottom, top, near, far.
 */
typedef struct {
  Vector4 planes[6]; // left, right, bottom, top, near, far
} Frustum;

/**
 * @brief Extracts the six normalized Gribb-Hartmann planes from a view-projection matrix.
 *
 * @param[in] viewProj  Combined view * projection matrix.
 * @return Frustum with unit-length plane normals.
 */
static inline Frustum ExtractFrustum(Matrix viewProj) {
  Frustum f;
  f.planes[0] = (Vector4){viewProj.m3 + viewProj.m0, viewProj.m7 + viewProj.m4, viewProj.m11 + viewProj.m8, viewProj.m15 + viewProj.m12};
  f.planes[1] = (Vector4){viewProj.m3 - viewProj.m0, viewProj.m7 - viewProj.m4, viewProj.m11 - viewProj.m8, viewProj.m15 - viewProj.m12};
  f.planes[2] = (Vector4){viewProj.m3 + viewProj.m1, viewProj.m7 + viewProj.m5, viewProj.m11 + viewProj.m9, viewProj.m15 + viewProj.m13};
  f.planes[3] = (Vector4){viewProj.m3 - viewProj.m1, viewProj.m7 - viewProj.m5, viewProj.m11 - viewProj.m9, viewProj.m15 - viewProj.m13};
  f.planes[4] = (Vector4){viewProj.m3 + viewProj.m2, viewProj.m7 + viewProj.m6, viewProj.m11 + viewProj.m10, viewProj.m15 + viewProj.m14};
  f.planes[5] = (Vector4){viewProj.m3 - viewProj.m2, viewProj.m7 - viewProj.m6, viewProj.m11 - viewProj.m10, viewProj.m15 - viewProj.m14};
  for (int i = 0; i < 6; i++) {
    float len = sqrtf(f.planes[i].x * f.planes[i].x + f.planes[i].y * f.planes[i].y + f.planes[i].z * f.planes[i].z);
    if (len > 1e-6f) {
      f.planes[i].x /= len;
      f.planes[i].y /= len;
      f.planes[i].z /= len;
      f.planes[i].w /= len;
    }
  }
  return f;
}

/**
 * @brief AABB-vs-frustum containment test (conservative).
 *
 * @param[in] f    Frustum planes (normalized).
 * @param[in] box  Axis-aligned bounding box (world space).
 * @return true if the box is fully or partially inside the frustum.
 */
static inline bool FrustumContainsBox(Frustum f, BoundingBox box) {
  for (int i = 0; i < 6; i++) {
    Vector4 p = f.planes[i];
    float px = (p.x > 0.0f) ? box.max.x : box.min.x;
    float py = (p.y > 0.0f) ? box.max.y : box.min.y;
    float pz = (p.z > 0.0f) ? box.max.z : box.min.z;
    if (p.x * px + p.y * py + p.z * pz + p.w < 0.0f) {
      return false;
    }
  }
  return true;
}

/**
 * @brief One world-grid triangle, precomputed for fast queries.
 *
 * v0..v2 are world-space vertices; normal is the unit face normal;
 * minY/maxY bound the vertex y range; is_walkable marks near-flat
 * ground (normal.y >= 0.7).
 */
typedef struct {
  Vector3 v0, v1, v2;
  Vector3 normal;
  float minY, maxY;
  int is_walkable;
} WorldTri;

/**
 * @brief One grid cell: a dynamically grown list of triangle indices.
 */
typedef struct {
  int *indices;
  int count;
  int capacity;
} WorldGridCell;

/**
 * @brief Spatial hash of the 3D world model's triangles (arena modes 2/3).
 *
 * Built once by InitWorldGrid from the model's meshes; used for ground
 * height, wall collision and forward wall distance. The XZ extent is
 * divided into cols x rows cells of `cellSize` units each.
 */
typedef struct {
  float minX, minZ;
  float maxX, maxZ;
  float cellSize;
  int cols, rows;
  WorldGridCell *cells;
  WorldTri *triangles;
  int tri_count;
  bool is_initialized;
} WorldGrid;

static WorldGrid world_grid = {0};

/**
 * @brief Distance from a point to a segment in the XZ plane.
 *
 * @param[in]  px, pz          Point.
 * @param[in]  ax, az, bx, bz  Segment endpoints.
 * @param[out] closestX, closestZ  Closest point on the segment.
 * @return Euclidean distance.
 */
static inline float DistPointSegment2D(float px, float pz, float ax, float az,
                                       float bx, float bz, float *closestX,
                                       float *closestZ) {
  float abx = bx - ax;
  float abz = bz - az;
  float apx = px - ax;
  float apz = pz - az;

  float ab_len_sq = abx * abx + abz * abz;
  if (ab_len_sq < 1e-8f) {
    *closestX = ax;
    *closestZ = az;
    return sqrtf(apx * apx + apz * apz);
  }

  float t = (apx * abx + apz * abz) / ab_len_sq;
  if (t < 0.0f)
    t = 0.0f;
  else if (t > 1.0f)
    t = 1.0f;

  *closestX = ax + t * abx;
  *closestZ = az + t * abz;
  float dx = px - *closestX;
  float dz = pz - *closestZ;
  return sqrtf(dx * dx + dz * dz);
}

/**
 * @brief 2D (XZ-plane) point-in-triangle test with interpolated Y.
 *
 * @param[in]  px, pz  Point to test.
 * @param[in]  a, b, c Triangle vertices (world space).
 * @param[out] outY    Interpolated y at the point (valid on success).
 * @return true if the point lies inside the triangle (with a small
 *         negative epsilon margin).
 */
static inline bool PointInTriangle2D(float px, float pz, Vector3 a, Vector3 b,
                                     Vector3 c, float *outY) {
  float v0x = c.x - a.x, v0z = c.z - a.z;
  float v1x = b.x - a.x, v1z = b.z - a.z;
  float v2x = px - a.x,  v2z = pz - a.z;

  float dot00 = v0x * v0x + v0z * v0z;
  float dot01 = v0x * v1x + v0z * v1z;
  float dot02 = v0x * v2x + v0z * v2z;
  float dot11 = v1x * v1x + v1z * v1z;
  float dot12 = v1x * v2x + v1z * v2z;

  float invDenom = 1.0f / (dot00 * dot11 - dot01 * dot01 + 1e-10f);
  float u = (dot11 * dot02 - dot01 * dot12) * invDenom;
  float v = (dot00 * dot12 - dot01 * dot02) * invDenom;

  const float eps = -0.015f;
  if (u >= eps && v >= eps && (u + v) <= (1.0f - eps)) {
    *outY = a.y + v * (b.y - a.y) + u * (c.y - a.y);
    return true;
  }
  return false;
}

/**
 * @brief Builds the spatial triangle grid from a world model.
 *
 * Collects every triangle of every mesh with its normal, y range and
 * walkability flag, then bins each triangle into all grid cells its
 * XZ bounding box overlaps.
 * @param[in] model     World model (arena modes 2/3); its mesh vertices
 *                      must already be in world space.
 * @param[in] cellSize  Grid cell edge length in world units.
 * @note No-op if the grid is already initialized; call FreeWorldGrid
 *       before re-initializing.
 */
void InitWorldGrid(Model model, float cellSize) {
  if (world_grid.is_initialized) return;

  float minX = 1e9f, minZ = 1e9f, maxX = -1e9f, maxZ = -1e9f;
  int total_tris = 0;
  for (int m = 0; m < model.meshCount; m++) {
    Mesh *mesh = &model.meshes[m];
    total_tris += mesh->triangleCount;
    for (int v = 0; v < mesh->vertexCount; v++) {
      float x = mesh->vertices[v * 3];
      float z = mesh->vertices[v * 3 + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
  }

  minX -= 4.0f; minZ -= 4.0f;
  maxX += 4.0f; maxZ += 4.0f;

  world_grid.minX = minX;
  world_grid.minZ = minZ;
  world_grid.maxX = maxX;
  world_grid.maxZ = maxZ;
  world_grid.cellSize = cellSize;
  world_grid.cols = (int)ceilf((maxX - minX) / cellSize);
  world_grid.rows = (int)ceilf((maxZ - minZ) / cellSize);
  world_grid.tri_count = total_tris;
  world_grid.triangles = (WorldTri *)malloc(total_tris * sizeof(WorldTri));
  world_grid.cells = (WorldGridCell *)calloc(world_grid.cols * world_grid.rows, sizeof(WorldGridCell));

  int tri_idx = 0;
  for (int m = 0; m < model.meshCount; m++) {
    Mesh *mesh = &model.meshes[m];
    for (int t = 0; t < mesh->triangleCount; t++) {
      int i0 = mesh->indices ? mesh->indices[t * 3] : (t * 3);
      int i1 = mesh->indices ? mesh->indices[t * 3 + 1] : (t * 3 + 1);
      int i2 = mesh->indices ? mesh->indices[t * 3 + 2] : (t * 3 + 2);

      Vector3 v0 = {mesh->vertices[i0 * 3], mesh->vertices[i0 * 3 + 1], mesh->vertices[i0 * 3 + 2]};
      Vector3 v1 = {mesh->vertices[i1 * 3], mesh->vertices[i1 * 3 + 1], mesh->vertices[i1 * 3 + 2]};
      Vector3 v2 = {mesh->vertices[i2 * 3], mesh->vertices[i2 * 3 + 1], mesh->vertices[i2 * 3 + 2]};

      Vector3 e1 = {v1.x - v0.x, v1.y - v0.y, v1.z - v0.z};
      Vector3 e2 = {v2.x - v0.x, v2.y - v0.y, v2.z - v0.z};
      Vector3 n = {
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x
      };
      float nlen = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
      if (nlen > 1e-6f) {
        n.x /= nlen; n.y /= nlen; n.z /= nlen;
      }

      WorldTri *wt = &world_grid.triangles[tri_idx];
      wt->v0 = v0; wt->v1 = v1; wt->v2 = v2;
      wt->normal = n;
      wt->minY = fminf(v0.y, fminf(v1.y, v2.y));
      wt->maxY = fmaxf(v0.y, fmaxf(v1.y, v2.y));
      wt->is_walkable = (n.y >= 0.70f);

      float t_minX = fminf(v0.x, fminf(v1.x, v2.x));
      float t_maxX = fmaxf(v0.x, fmaxf(v1.x, v2.x));
      float t_minZ = fminf(v0.z, fminf(v1.z, v2.z));
      float t_maxZ = fmaxf(v0.z, fmaxf(v1.z, v2.z));

      int c0 = (int)floorf((t_minX - minX) / cellSize);
      int c1 = (int)floorf((t_maxX - minX) / cellSize);
      int r0 = (int)floorf((t_minZ - minZ) / cellSize);
      int r1 = (int)floorf((t_maxZ - minZ) / cellSize);

      if (c0 < 0) c0 = 0; if (c1 >= world_grid.cols) c1 = world_grid.cols - 1;
      if (r0 < 0) r0 = 0; if (r1 >= world_grid.rows) r1 = world_grid.rows - 1;

      for (int r = r0; r <= r1; r++) {
        for (int c = c0; c <= c1; c++) {
          WorldGridCell *cell = &world_grid.cells[r * world_grid.cols + c];
          if (cell->count >= cell->capacity) {
            cell->capacity = cell->capacity == 0 ? 8 : cell->capacity * 2;
            cell->indices = (int *)realloc(cell->indices, cell->capacity * sizeof(int));
          }
          cell->indices[cell->count++] = tri_idx;
        }
      }
      tri_idx++;
    }
  }
  world_grid.is_initialized = true;
}

/**
 * @brief Releases all memory owned by the world grid.
 *
 * @note No-op if the grid was never initialized.
 */
void FreeWorldGrid(void) {
  if (!world_grid.is_initialized) return;
  if (world_grid.cells != NULL) {
    int total_cells = world_grid.cols * world_grid.rows;
    for (int i = 0; i < total_cells; i++) {
      if (world_grid.cells[i].indices != NULL) {
        free(world_grid.cells[i].indices);
      }
    }
    free(world_grid.cells);
    world_grid.cells = NULL;
  }
  if (world_grid.triangles != NULL) {
    free(world_grid.triangles);
    world_grid.triangles = NULL;
  }
  world_grid.is_initialized = false;
}

/**
 * @brief Samples the world grid for walkable ground height under a point.
 *
 * @param[in] px          World x of the probe.
 * @param[in] pz          World z of the probe.
 * @param[in] current_y   Current y; surfaces above current_y + max_step
 *                        are ignored (prevents snapping up ledges).
 * @param[in] max_step    Max allowed step-up, world units.
 * @return Highest walkable surface y; falls back to a 4-point cross
 *         probe (+/- 0.08) for single-cell gaps, then to current_y
 *         (if in range) or the hardcoded arena floor (-1.09f inside
 *         |x| <= 40, |z| <= 31), else -1000.0f (no ground: caller
 *         treats it as a fall).
 * @pre  InitWorldGrid() has been called for arena modes 2/3;
 *       returns 0.0f otherwise.
 */
typedef struct {
  float y;
  Vector3 normal;
  int valid;
} GroundSample;

typedef struct {
  float grade;           // Effective signed grade [-1, +1] + uphill, - downhill
  float slope_angle;     // Signed inclination angle along travel direction (radians)
  float step_height;     // Measured discrete step riser height (meters)
  float stair_factor;    // [0..1] discrete stair/stepped surface confidence
  float slope_factor;    // [0..1] continuous sloped/hill surface confidence
  Vector3 ground_normal; // World-space surface normal under player
} TerrainProfile;

/**
 * @brief Samples the world grid for walkable ground height and surface normal.
 *
 * @param[in] px          World x of the probe.
 * @param[in] pz          World z of the probe.
 * @param[in] current_y   Current y; surfaces above current_y + max_step
 *                        are ignored, prevents snapping up ledges.
 * @param[in] max_step    Max allowed step-up, world units.
 * @return GroundSample containing highest walkable surface y, its unit normal,
 *         and valid=1 when an actual triangle was hit.
 */
GroundSample GetGroundSample(float px, float pz, float current_y, float max_step) {
  GroundSample res = { 0.0f, { 0.0f, 1.0f, 0.0f }, 1 };
  if (!world_grid.is_initialized) return res;

  int col = (int)floorf((px - world_grid.minX) / world_grid.cellSize);
  int row = (int)floorf((pz - world_grid.minZ) / world_grid.cellSize);

  float best_y = -999.0f;
  Vector3 best_n = { 0.0f, 1.0f, 0.0f };
  float max_allowed_y = current_y + max_step;

  if (col >= 0 && col < world_grid.cols && row >= 0 && row < world_grid.rows) {
    WorldGridCell *cell = &world_grid.cells[row * world_grid.cols + col];
    for (int i = 0; i < cell->count; i++) {
      WorldTri *wt = &world_grid.triangles[cell->indices[i]];
      if (!wt->is_walkable) continue;

      float tri_y = 0.0f;
      if (PointInTriangle2D(px, pz, wt->v0, wt->v1, wt->v2, &tri_y)) {
        if (tri_y <= max_allowed_y && tri_y > best_y) {
          best_y = tri_y;
          best_n = wt->normal;
        }
      }
    }
  }

  if (best_y < -900.0f) {
    const float cross_off[4][2] = {{0.08f, 0.0f}, {-0.08f, 0.0f}, {0.0f, 0.08f}, {0.0f, -0.08f}};
    for (int s = 0; s < 4; s++) {
      float sx = px + cross_off[s][0];
      float sz = pz + cross_off[s][1];
      int scol = (int)floorf((sx - world_grid.minX) / world_grid.cellSize);
      int srow = (int)floorf((sz - world_grid.minZ) / world_grid.cellSize);
      if (scol < 0 || scol >= world_grid.cols || srow < 0 || srow >= world_grid.rows) continue;
      WorldGridCell *cell = &world_grid.cells[srow * world_grid.cols + scol];
      for (int i = 0; i < cell->count; i++) {
        WorldTri *wt = &world_grid.triangles[cell->indices[i]];
        if (!wt->is_walkable) continue;
        float tri_y = 0.0f;
        if (PointInTriangle2D(sx, sz, wt->v0, wt->v1, wt->v2, &tri_y)) {
          if (tri_y <= max_allowed_y && tri_y > best_y) {
            best_y = tri_y;
            best_n = wt->normal;
          }
        }
      }
      if (best_y > -900.0f) break;
    }
  }

  if (best_y > -900.0f) {
    res.y = best_y;
    res.normal = best_n;
    res.valid = 1;
    return res;
  }

  if (current_y > -500.0f && current_y > -0.5f) {
    res.y = current_y;
    res.normal = (Vector3){ 0.0f, 1.0f, 0.0f };
    res.valid = 0;
  } else if (px >= -40.0f && px <= 40.0f && pz >= -31.0f && pz <= 31.0f) {
    res.y = -1.09f;
    res.normal = (Vector3){ 0.0f, 1.0f, 0.0f };
    res.valid = 1;
  } else {
    res.y = -1000.0f;
    res.normal = (Vector3){ 0.0f, 1.0f, 0.0f };
    res.valid = 0;
  }
  return res;
}

float GetGroundHeight(float px, float pz, float current_y, float max_step) {
  return GetGroundSample(px, pz, current_y, max_step).y;
}

/**
 * @brief Probe terrain profiler separating discrete stairs from continuous slopes/hills.
 *
 * Chains 5 ground probes along the travel direction to estimate real step
 * riser height, continuous slope inclination, and effective locomotion grade.
 */
static TerrainProfile SampleTerrainProfile(float px, float pz, float current_y,
                                           float dir_x, float dir_z, bool is_traveling) {
  TerrainProfile tp = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, { 0.0f, 1.0f, 0.0f } };
  if (!world_grid.is_initialized) return tp;

  const float d_off[5] = { -0.22f, 0.0f, 0.18f, 0.38f, 0.58f };
  GroundSample s[5];
  float n_slope[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

  s[1] = GetGroundSample(px, pz, current_y, 0.60f);
  float ref_c = s[1].valid ? s[1].y : current_y;
  s[0] = GetGroundSample(px + dir_x * d_off[0], pz + dir_z * d_off[0], ref_c, 0.60f);

  float ref_fwd = ref_c;
  for (int i = 2; i < 5; i++) {
    s[i] = GetGroundSample(px + dir_x * d_off[i], pz + dir_z * d_off[i], ref_fwd, 0.60f);
    if (s[i].valid && fabsf(s[i].y - ref_fwd) <= 0.60f) {
      ref_fwd = s[i].y;
    }
  }

  if (s[1].valid) {
    tp.ground_normal = s[1].normal;
  }

  float tilt_sum = 0.0f;
  int tilt_cnt = 0;
  for (int i = 0; i < 5; i++) {
    if (!s[i].valid) continue;
    float ny = fmaxf(s[i].normal.y, 0.25f);
    // n.x * dx + n.y * dy + n.z * dz = 0 -> dy/ds = -(n.x*dir_x + n.z*dir_z)/n.y
    n_slope[i] = -(s[i].normal.x * dir_x + s[i].normal.z * dir_z) / ny;
    if (i <= 3) {
      tilt_sum += acosf(Clamp(s[i].normal.y, 0.0f, 1.0f));
      tilt_cnt++;
    }
  }

  const float pair_w[4] = { is_traveling ? 0.65f : 1.05f, 1.40f, 1.10f, 0.65f };
  float slope_num = 0.0f;
  float slope_den = 0.0f;
  float max_discrete_step = 0.0f;
  float signed_step_sum = 0.0f;
  int step_hits = 0;

  for (int p = 0; p < 4; p++) {
    if (!s[p].valid || !s[p + 1].valid) continue;
    float ds = d_off[p + 1] - d_off[p];
    float dy_actual = s[p + 1].y - s[p].y;
    if (fabsf(dy_actual) > 0.65f) continue; // sheer drops/walls

    float dy_smooth = 0.5f * (n_slope[p] + n_slope[p + 1]) * ds;
    float dy_discrete = dy_actual - dy_smooth;
    float abs_disc = fabsf(dy_discrete);

    if (abs_disc > 0.042f) {
      if (abs_disc > max_discrete_step) max_discrete_step = abs_disc;
      signed_step_sum += dy_discrete;
      step_hits++;
    }

    slope_num += pair_w[p] * (dy_actual / ds);
    slope_den += pair_w[p];
  }

  float overall_slope = (slope_den > 1e-4f) ? (slope_num / slope_den) : 0.0f;

  int first_v = -1, last_v = -1;
  for (int i = 0; i < 5; i++) {
    if (!s[i].valid) continue;
    if (first_v < 0) first_v = i;
    if (last_v < 0 || fabsf(s[i].y - s[last_v].y) <= 0.65f) last_v = i;
  }
  if (first_v >= 0 && last_v > first_v) {
    float span_ds = d_off[last_v] - d_off[first_v];
    float span_dy = s[last_v].y - s[first_v].y;
    if (span_ds > 0.15f && fabsf(span_dy) <= 1.25f) {
      overall_slope = Lerp(overall_slope, span_dy / span_ds, 0.35f);
    }
  }

  float avg_tilt = (tilt_cnt > 0) ? (tilt_sum / (float)tilt_cnt) : 0.0f;

  if (max_discrete_step > 0.042f) {
    tp.stair_factor = Clamp((max_discrete_step - 0.042f) / 0.088f, 0.0f, 1.0f);
    tp.step_height  = Clamp(max_discrete_step, 0.0f, 0.55f);
  }
  if (avg_tilt > 0.065f) {
    tp.slope_factor = Clamp((avg_tilt - 0.065f) / 0.14f, 0.0f, 1.0f);
  }

  if (fabsf(overall_slope) < 0.055f && tp.stair_factor < 0.05f && tp.slope_factor < 0.05f) {
    overall_slope = 0.0f;
  }

  tp.slope_angle = atanf(Clamp(overall_slope, -1.25f, 1.25f));
  tp.grade       = Clamp(overall_slope / 0.62f, -1.0f, 1.0f);
  if (step_hits > 0 && fabsf(tp.grade) < 0.18f) {
    float step_dir_sgn = (signed_step_sum >= 0.0f) ? 1.0f : -1.0f;
    tp.grade = step_dir_sgn * fmaxf(fabsf(tp.grade), Clamp(tp.step_height / 0.24f, 0.0f, 0.85f));
  }

  return tp;
}

/**
 * @brief Pushes a player circle out of non-walkable triangles (3 iterations).
 *
 * For every non-walkable triangle whose y range overlaps the player's
 * capsule (player_y + step_height .. player_y + height), the XZ
 * distance to each edge is tested and the point is pushed outward to
 * `radius`.
 * @param[in,out] px, pz  Player XZ position (modified).
 * @param[in]  player_y   Player feet height.
 * @param[in]  radius     Player collision radius.
 * @param[in]  height     Player collision height.
 * @param[in]  step_height  Step-up allowance (ignored triangles below
 *                          player_y + step_height).
 * @pre  World grid initialized.
 */
void ResolveWalls(float *px, float *pz, float player_y, float radius, float height, float step_height) {
  if (!world_grid.is_initialized) return;

  float p_minY = player_y + step_height;
  float p_maxY = player_y + height;

  int c0 = (int)floorf((*px - radius - world_grid.minX) / world_grid.cellSize);
  int c1 = (int)floorf((*px + radius - world_grid.minX) / world_grid.cellSize);
  int r0 = (int)floorf((*pz - radius - world_grid.minZ) / world_grid.cellSize);
  int r1 = (int)floorf((*pz + radius - world_grid.minZ) / world_grid.cellSize);

  if (c0 < 0) c0 = 0; if (c1 >= world_grid.cols) c1 = world_grid.cols - 1;
  if (r0 < 0) r0 = 0; if (r1 >= world_grid.rows) r1 = world_grid.rows - 1;

  for (int iter = 0; iter < 3; iter++) {
    for (int r = r0; r <= r1; r++) {
      for (int c = c0; c <= c1; c++) {
        WorldGridCell *cell = &world_grid.cells[r * world_grid.cols + c];
        for (int i = 0; i < cell->count; i++) {
          WorldTri *wt = &world_grid.triangles[cell->indices[i]];
          if (wt->is_walkable) continue;

          if (wt->maxY <= p_minY || wt->minY >= p_maxY) continue;

          Vector3 pts[3] = {wt->v0, wt->v1, wt->v2};
          for (int e = 0; e < 3; e++) {
            Vector3 a = pts[e];
            Vector3 b = pts[(e + 1) % 3];

            float closeX, closeZ;
            float dist = DistPointSegment2D(*px, *pz, a.x, a.z, b.x, b.z, &closeX, &closeZ);
            if (dist < radius && dist > 1e-5f) {
              float push = radius - dist;
              float nx = (*px - closeX) / dist;
              float nz = (*pz - closeZ) / dist;
              *px += nx * push;
              *pz += nz * push;
            }
          }
        }
      }
    }
  }
}

/**
 * @brief Distance from origin along dir to the first near-vertical wall face.
 *
 * Used for the wall-hug (sticking to walls) pose: skips walkable
 * triangles and faces with |normal.y| > 0.65, and ignores faces whose
 * top is below player_y + 0.45.
 * @param[in] origin     Ray origin (world space).
 * @param[in] dir        Ray direction (need not be normalized).
 * @param[in] max_dist   Max distance to search.
 * @param[in] player_y   Player feet height (low-face filter).
 * @return Distance to the first hit, or max_dist if none.
 * @note In arena modes < 2 falls back to a voxel ray-march; returns
 *       max_dist when no world grid exists.
 */
static float GetForwardWallDistance(Vector3 origin, Vector3 dir, float max_dist, float player_y) {
  float best_dist = max_dist;

  if (is_arena_mode >= 2 && world_grid.is_initialized) {
    Vector3 end_pt = Vector3Add(origin, Vector3Scale(dir, max_dist));
    float minX = fminf(origin.x, end_pt.x) - 0.05f;
    float maxX = fmaxf(origin.x, end_pt.x) + 0.05f;
    float minZ = fminf(origin.z, end_pt.z) - 0.05f;
    float maxZ = fmaxf(origin.z, end_pt.z) + 0.05f;
    float minY = fminf(origin.y, end_pt.y) - 0.06f;
    float maxY = fmaxf(origin.y, end_pt.y) + 0.06f;

    int c0 = (int)floorf((minX - world_grid.minX) / world_grid.cellSize);
    int c1 = (int)floorf((maxX - world_grid.minX) / world_grid.cellSize);
    int r0 = (int)floorf((minZ - world_grid.minZ) / world_grid.cellSize);
    int r1 = (int)floorf((maxZ - world_grid.minZ) / world_grid.cellSize);

    if (c0 < 0) c0 = 0;
    if (c1 >= world_grid.cols) c1 = world_grid.cols - 1;
    if (r0 < 0) r0 = 0;
    if (r1 >= world_grid.rows) r1 = world_grid.rows - 1;

    for (int r = r0; r <= r1; r++) {
      for (int c = c0; c <= c1; c++) {
        WorldGridCell *cell = &world_grid.cells[r * world_grid.cols + c];
        for (int i = 0; i < cell->count; i++) {
          WorldTri *wt = &world_grid.triangles[cell->indices[i]];
          if (wt->is_walkable || fabsf(wt->normal.y) > 0.65f) continue;
          if (wt->maxY < minY || wt->minY > maxY) continue;
          if (wt->maxY <= player_y + 0.45f) continue;

          Vector3 e1 = Vector3Subtract(wt->v1, wt->v0);
          Vector3 e2 = Vector3Subtract(wt->v2, wt->v0);
          Vector3 h  = Vector3CrossProduct(dir, e2);
          float a    = Vector3DotProduct(e1, h);
          if (fabsf(a) < 1e-6f) continue;

          float f = 1.0f / a;
          Vector3 s = Vector3Subtract(origin, wt->v0);
          float u = f * Vector3DotProduct(s, h);
          if (u < -0.005f || u > 1.005f) continue;

          Vector3 q = Vector3CrossProduct(s, e1);
          float v = f * Vector3DotProduct(dir, q);
          if (v < -0.005f || (u + v) > 1.005f) continue;

          float t = f * Vector3DotProduct(e2, q);
          if (t > 0.01f && t < best_dist) {
            best_dist = t;
          }
        }
      }
    }
  } else if (is_arena_mode < 2 && dynamic_map != NULL) {
    int layer = (int)floorf(player_y / 2.0f);
    for (float t = 0.05f; t < max_dist; t += 0.03f) {
      Vector3 p = Vector3Add(origin, Vector3Scale(dir, t));
      int bx = (int)roundf(p.x / 2.0f);
      int bz = (int)roundf(p.z / 2.0f);
      if (GetBlock(bx, layer, bz) > 0) {
        if (t < best_dist) best_dist = t;
        break;
      }
    }
  }

  return best_dist;
}

/**
 * @brief Two-bone leg IK in the sagittal (Y-Z) plane.
 *
 * Given the vertical (dy) and forward (dz) offset from hip to target
 * ankle, solves hip/knee/ankle X-axis angles via the law of cosines,
 * clamping the foot to the reachable range of the leg.
 * @param[in]  dy, dz   Ankle target relative to hip (body space).
 * @param[in]  L1, L2   Thigh / shin lengths.
 * @param[out] out_hip   Hip pitch (radians).
 * @param[out] out_knee  Knee bend (radians).
 * @param[out] out_ankle Ankle pitch (radians, compensating sum).
 */
static void SolveAnatomicalLegIK(float dy, float dz, float L1, float L2, float *out_hip, float *out_knee, float *out_ankle) {
  float dist = sqrtf(dy * dy + dz * dz);
  float max_dist = L1 + L2 - 0.003f;
  float min_dist = fabsf(L1 - L2) + 0.05f;
  if (dist > max_dist) {
    float s = max_dist / dist;
    dy *= s; dz *= s; dist = max_dist;
  } else if (dist < min_dist) {
    float s = min_dist / dist;
    dy *= s; dz *= s; dist = min_dist;
  }

  float psi = atan2f(dz, -dy);
  float cos_alpha = (L1 * L1 + dist * dist - L2 * L2) / (2.0f * L1 * dist);
  cos_alpha = fminf(1.0f, fmaxf(-1.0f, cos_alpha));
  float alpha = acosf(cos_alpha);

  float cos_beta = (L1 * L1 + L2 * L2 - dist * dist) / (2.0f * L1 * L2);
  cos_beta = fminf(1.0f, fmaxf(-1.0f, cos_beta));
  float knee_bend = PI - acosf(cos_beta);

  float thigh_angle = psi + alpha;

  *out_hip = -thigh_angle;
  *out_knee = knee_bend;
  *out_ankle = -(*out_hip + *out_knee);
}

/**
 * @brief Foot trajectory (stance + swing) for one gait phase.
 *
 * phi in [0, 2*PI): the stance phase (0 .. ~1.15*PI) stays on the
 * ground (lift = 0) with a toe-off/heel-strike ankle tilt; the swing
 * phase is a sine-shaped lift arc.
 * @param[in]  phi_in        Gait phase, radians (wrapped internally).
 * @param[in]  stride_reach  Forward reach of the stance foot.
 * @param[in]  stride_push   Backward push of the stance foot.
 * @param[in]  lift_max      Max swing lift height.
 * @param[in]  strafe_reach  Lateral reach (signed, strafe direction).
 * @param[in]  strafe_push   Lateral push (signed).
 * @param[out] out_dz          Forward offset (body space).
 * @param[out] out_dx          Lateral offset (body space).
 * @param[out] out_lift        Vertical lift.
 * @param[out] out_ankle_tilt  Ankle roll in degrees.
 */
static void GetBiomechanicalFootTrajectory(float phi_in, float stride_reach, float stride_push, float lift_max,
                                           float strafe_reach, float strafe_push,
                                           float *out_dz, float *out_dx, float *out_lift, float *out_ankle_tilt) {
  float phi = fmodf(phi_in, 2.0f * PI);
  if (phi < 0.0f) phi += 2.0f * PI;

  const float phi_toe_off = 1.15f * PI;

  if (phi < phi_toe_off) {
    float u = phi / phi_toe_off;
    *out_dz = stride_reach * (1.0f - u) - stride_push * u;
    *out_dx = strafe_reach * (1.0f - u) - strafe_push * u;
    *out_lift = 0.0f;

    if (u < 0.15f) {
      float t = u / 0.15f;
      *out_ankle_tilt = 12.0f * (1.0f - t);
    } else if (u < 0.70f) {
      *out_ankle_tilt = 0.0f;
    } else {
      float t = (u - 0.70f) / 0.30f;
      *out_ankle_tilt = -25.0f * (t * t);
    }
  } else {
    float s = (phi - phi_toe_off) / (2.0f * PI - phi_toe_off);
    float s_curve = s * s * (3.0f - 2.0f * s);
    *out_dz = -stride_push * (1.0f - s_curve) + stride_reach * s_curve;
    *out_dx = -strafe_push * (1.0f - s_curve) + strafe_reach * s_curve;

    float lift_curve = (s < 0.5f) ? powf(sinf(s * PI), 0.85f) : powf(sinf(s * PI), 1.25f);
    *out_lift = lift_max * lift_curve;

    if (s < 0.30f) {
      float t = s / 0.30f;
      *out_ankle_tilt = -25.0f * (1.0f - t);
    } else if (s < 0.70f) {
      *out_ankle_tilt = 0.0f;
    } else {
      float t = (s - 0.70f) / 0.30f;
      *out_ankle_tilt = 12.0f * t;
    }
  }
}

/**
 * @brief Closest point on a 3D segment to a point.
 *
 * @param[in] p   Query point.
 * @param[in] a, b  Segment endpoints.
 * @return Point on segment [a,b] nearest to p (a if degenerate).
 */
static Vector3 ClosestPtSegment(Vector3 p, Vector3 a, Vector3 b) {
  Vector3 ab = Vector3Subtract(b, a);
  float d2 = Vector3DotProduct(ab, ab);
  if (d2 < 1e-6f) return a;
  float t = Vector3DotProduct(Vector3Subtract(p, a), ab) / d2;
  t = fmaxf(0.0f, fminf(1.0f, t));
  return Vector3Add(a, Vector3Scale(ab, t));
}

/**
 * @brief Pushes a skirt cloth particle away from a thigh segment (XZ only).
 *
 * Keeps the cloth wrapped around the legs while crouching/running:
 * front columns (0, 10) push forward, side columns (3 left / 8 right)
 * push sideways, all other columns push backward.
 * @param[in,out] p           Particle position (modified in place).
 * @param[in]  hip, knee     Thigh segment endpoints (body space).
 * @param[in]  radius        Collision radius.
 * @param[in]  col           Skirt column 0..10 (0 and 10 = front).
 * @param[in]  is_left_thigh  true for the left leg.
 */
static void ResolveThighClothCollision(Vector3 *p, Vector3 hip, Vector3 knee, float radius, int col, bool is_left_thigh) {
  Vector3 knee_ext = Vector3Add(knee, (Vector3){ 0.0f, -0.015f, 0.025f });
  Vector3 close_pt = ClosestPtSegment(*p, hip, knee_ext);
  float dx = p->x - close_pt.x;
  float dz = p->z - close_pt.z;
  float horiz_dist = sqrtf(dx * dx + dz * dz);

  if (horiz_dist < radius) {
    bool is_front_col = (col <= 2) || (col >= 9);
    bool is_side_col = (col == 3 && is_left_thigh) || (col == 8 && !is_left_thigh);

    if (is_front_col) {
      float target_dz = sqrtf(fmaxf(0.001f, radius * radius - dx * dx));
      if (p->z < close_pt.z + target_dz) {
        p->z = close_pt.z + target_dz;
      }
    } else if (is_side_col) {
      float sign = is_left_thigh ? 1.0f : -1.0f;
      float target_dx = sign * sqrtf(fmaxf(0.001f, radius * radius - dz * dz));
      if (is_left_thigh ? (p->x < close_pt.x + target_dx) : (p->x > close_pt.x + target_dx)) {
        p->x = close_pt.x + target_dx;
      }
    } else {
      float target_dz = -sqrtf(fmaxf(0.001f, radius * radius - dx * dx));
      if (p->z > close_pt.z + target_dz) {
        p->z = close_pt.z + target_dz;
      }
    }
  }
}

/**
 * @brief Camera/gun roll basis: rotates the flat right/up axes by roll.
 *
 * @param[in]  fwd         Forward direction (not necessarily horizontal).
 * @param[in]  flat_right  Horizontal right axis.
 * @param[in]  roll_rad    Roll angle, radians.
 * @param[out] out_right  Rolled right axis.
 * @param[out] out_up     Rolled up axis.
 */
static void BuildRollBasis(Vector3 fwd, Vector3 flat_right, float roll_rad, Vector3 *out_right, Vector3 *out_up) {
    Vector3 up0 = Vector3Normalize(Vector3CrossProduct(flat_right, fwd));
    float c = cosf(roll_rad), s = sinf(roll_rad);
    *out_right = Vector3Add(Vector3Scale(flat_right, c), Vector3Scale(up0, -s));
    *out_up    = Vector3Add(Vector3Scale(up0, c), Vector3Scale(flat_right, s));
}

/**
 * @brief Result of ComputeSayoriSpinePose: posed spine state.
 *
 * posed_pos/accum_rot cover up to 256 bones, in model space;
 * eye_world / sh_world_r / sh_world_l are world-space landmarks used
 * to aim the camera and tether the gun to the shoulders.
 */
typedef struct {
    Vector3 posed_pos[256];
    Quaternion accum_rot[256];
    Vector3 eye_world;
    Vector3 sh_world_r;
    Vector3 sh_world_l;
} SayoriSpineState;

/**
 * @brief Procedural spine/torso pose for the Sayori model.
 *
 * Splits camera pitch, yaw difference, torso lean and ribcage breath
 * between lumbar and thoracic spine (35/65), propagates accumulated
 * rotations down the skeleton (8 fixed-point passes), and adds a
 * shoulder shrug when looking up. Fills out_state including the
 * world-space eye and shoulder landmarks.
 *
 * @param[in,out] out_state  Output spine state.
 * @param[in]     sayori     Model with bind pose.
 * @param[in]     s_upper_body, s_upper_body2  Lumbar / thoracic bone indices.
 * @param[in]     s_neck, s_head  Neck and head bone indices (-1 = none).
 * @param[in]     ch_r, ch_l  Arm chain indices (may be NULL).
 * @param[in]     current_cam_pitch  Camera pitch, degrees.
 * @param[in]     yaw_diff          Head-vs-pelvis yaw difference, degrees.
 * @param[in]     walk_hip_twist    Hip twist, radians.
 * @param[in]     torso_lean_pitch, torso_lean_roll  Acceleration-based lean, degrees.
 * @param[in]     ribcage_breath    Breath offset, world units.
 * @param[in]     body_yaw_rad      Pelvis yaw, radians.
 * @param[in]     body_pos          Pelvis position (world space).
 * @pre  sayori non-null with a skeleton; s_upper_body/s_upper_body2 valid.
 */
static void ComputeSayoriSpinePose(SayoriSpineState *out_state,
                                   const Model *sayori,
                                   int s_upper_body, int s_upper_body2,
                                   int s_neck, int s_head,
                                   const SayoriArmChainIdx *ch_r, const SayoriArmChainIdx *ch_l,
                                   float current_cam_pitch, float yaw_diff,
                                   float walk_hip_twist,
                                   float torso_lean_pitch, float torso_lean_roll, float ribcage_breath,
                                   float body_yaw_rad, Vector3 body_pos, float lean_norm) {
    if (!sayori || s_upper_body < 0 || s_upper_body2 < 0) return;
    int bcount = sayori->skeleton.boneCount;
    if (bcount > 256) bcount = 256;

    float pitch_up = fmaxf(0.0f, current_cam_pitch / 89.0f);
    float pitch_dn = fmaxf(0.0f, -current_cam_pitch / 89.0f);
    float spine_pitch_deg = 0.0f;
    if (pitch_up > 0.0f) {
        spine_pitch_deg = -10.5f * powf(pitch_up, 1.15f);
    } else if (pitch_dn > 0.0f) {
        spine_pitch_deg = +4.5f * powf(pitch_dn, 1.15f);
    }
    float total_pitch = spine_pitch_deg + torso_lean_pitch;
    float lumbar_pitch = total_pitch * 0.35f;
    float thoracic_pitch = total_pitch * 0.65f;

    float total_roll = torso_lean_roll + lean_norm * 17.5f;
    float lumbar_roll = total_roll * 0.35f;
    float thoracic_roll = total_roll * 0.65f;

    float lumbar_yaw = yaw_diff * 0.38f - walk_hip_twist * RAD2DEG * 0.70f;
    float thoracic_yaw = yaw_diff * 0.44f;

    Quaternion q_lumbar = QuaternionMultiply(
        QuaternionMultiply(
            QuaternionFromAxisAngle((Vector3){ 0, 1, 0 }, -lumbar_yaw * DEG2RAD),
            QuaternionFromAxisAngle((Vector3){ 1, 0, 0 }, lumbar_pitch * DEG2RAD)
        ),
        QuaternionFromAxisAngle((Vector3){ 0, 0, 1 }, lumbar_roll * DEG2RAD)
    );
    Quaternion q_thoracic = QuaternionMultiply(
        QuaternionMultiply(
            QuaternionFromAxisAngle((Vector3){ 0, 1, 0 }, -thoracic_yaw * DEG2RAD),
            QuaternionFromAxisAngle((Vector3){ 1, 0, 0 }, thoracic_pitch * DEG2RAD)
        ),
        QuaternionFromAxisAngle((Vector3){ 0, 0, 1 }, thoracic_roll * DEG2RAD)
    );

    for (int b = 0; b < bcount; b++) {
        out_state->accum_rot[b] = QuaternionIdentity();
        out_state->posed_pos[b] = sayori->skeleton.bindPose[b].translation;
    }
    if (s_upper_body2 >= 0 && s_upper_body2 < bcount) {
        out_state->posed_pos[s_upper_body2].y += ribcage_breath;
    }

    out_state->accum_rot[s_upper_body] = q_lumbar;
    int ub_parent = sayori->skeleton.bones[s_upper_body].parent;
    if (ub_parent >= 0) {
        Vector3 off = Vector3Subtract(sayori->skeleton.bindPose[s_upper_body].translation,
                                      sayori->skeleton.bindPose[ub_parent].translation);
        out_state->posed_pos[s_upper_body] = Vector3Add(sayori->skeleton.bindPose[ub_parent].translation,
                                                        Vector3RotateByQuaternion(off, q_lumbar));
    }

    for (int pass = 0; pass < 8; pass++) {
        for (int b = 0; b < bcount; b++) {
            if (b == s_upper_body) continue;
            int p = sayori->skeleton.bones[b].parent;
            if (p < 0) continue;

            bool p_has = (out_state->accum_rot[p].w != 1.0f || out_state->accum_rot[p].x != 0.0f ||
                          out_state->accum_rot[p].y != 0.0f || out_state->accum_rot[p].z != 0.0f);
            bool c_has = (out_state->accum_rot[b].w != 1.0f || out_state->accum_rot[b].x != 0.0f ||
                          out_state->accum_rot[b].y != 0.0f || out_state->accum_rot[b].z != 0.0f);

            if (p_has && !c_has) {
                if (b == s_upper_body2) {
                    out_state->accum_rot[b] = QuaternionMultiply(out_state->accum_rot[p], q_thoracic);
                } else {
                    out_state->accum_rot[b] = out_state->accum_rot[p];
                }
                Vector3 offset = Vector3Subtract(sayori->skeleton.bindPose[b].translation,
                                                 sayori->skeleton.bindPose[p].translation);
                out_state->posed_pos[b] = Vector3Add(out_state->posed_pos[p],
                                                     Vector3RotateByQuaternion(offset, out_state->accum_rot[p]));
            }
        }
    }

    float shrug_t = Clamp((current_cam_pitch - 15.0f) / 65.0f, 0.0f, 1.0f);
    shrug_t = shrug_t * shrug_t * (3.0f - 2.0f * shrug_t);
    float sh_lift = shrug_t * 0.026f;
    float sh_lean_r = -lean_norm * 0.014f;
    float sh_lean_l = +lean_norm * 0.014f;
    if (sh_lift > 0.0f || fabsf(lean_norm) > 0.001f) {
        if (ch_r) {
            int sh_p = (ch_r->sh >= 0 && ch_r->sh < bcount) ? sayori->skeleton.bones[ch_r->sh].parent : -1;
            if (sh_p >= 0 && sh_p < bcount)            out_state->posed_pos[sh_p].y += sh_lift + sh_lean_r;
            if (ch_r->sh >= 0 && ch_r->sh < bcount)     out_state->posed_pos[ch_r->sh].y += sh_lift + sh_lean_r;
            if (ch_r->sh_c >= 0 && ch_r->sh_c < bcount) out_state->posed_pos[ch_r->sh_c].y += sh_lift + sh_lean_r;
            if (ch_r->arm >= 0 && ch_r->arm < bcount)   out_state->posed_pos[ch_r->arm].y += sh_lift + sh_lean_r;
        }
        if (ch_l) {
            int sh_p = (ch_l->sh >= 0 && ch_l->sh < bcount) ? sayori->skeleton.bones[ch_l->sh].parent : -1;
            if (sh_p >= 0 && sh_p < bcount)            out_state->posed_pos[sh_p].y += sh_lift + sh_lean_l;
            if (ch_l->sh >= 0 && ch_l->sh < bcount)     out_state->posed_pos[ch_l->sh].y += sh_lift + sh_lean_l;
            if (ch_l->sh_c >= 0 && ch_l->sh_c < bcount) out_state->posed_pos[ch_l->sh_c].y += sh_lift + sh_lean_l;
            if (ch_l->arm >= 0 && ch_l->arm < bcount)   out_state->posed_pos[ch_l->arm].y += sh_lift + sh_lean_l;
        }
    }

    Matrix bodyMat = MatrixMultiply(
        MatrixRotateY(body_yaw_rad),
        MatrixTranslate(body_pos.x, body_pos.y, body_pos.z)
    );

    if (s_head >= 0) {
        Vector3 eye_local = { 0.0f, +0.004f, +0.076f };
        Vector3 eye_model = Vector3Add(out_state->posed_pos[s_head], Vector3RotateByQuaternion(eye_local, out_state->accum_rot[s_head]));
        out_state->eye_world = Vector3Transform(eye_model, bodyMat);
    } else {
        out_state->eye_world = body_pos;
    }

    if (ch_r && ch_r->arm >= 0) {
        out_state->sh_world_r = Vector3Transform(out_state->posed_pos[ch_r->arm], bodyMat);
    } else {
        out_state->sh_world_r = body_pos;
    }
    if (ch_l && ch_l->arm >= 0) {
        out_state->sh_world_l = Vector3Transform(out_state->posed_pos[ch_l->arm], bodyMat);
    } else {
        out_state->sh_world_l = body_pos;
    }
}

/**
 * @brief Pulls the gun back so both arms' reach can hold it, and keeps the grip off the chest.
 *
 * Iterates (3 passes): translates the gun along its sight axis so each
 * wrist socket stays within arm reach (94.5% of total arm length),
 * then pushes the grip at least 0.17 world units horizontally from the
 * chest center. While the jog blend is strong, only the dominant hand
 * constrains the gun.
 * @param[in,out] gun     Gun world matrix (translation modified).
 * @param[in]     sh_r, sh_l  World-space shoulder positions.
 * @param[in]     sayori      Model with bind pose (arm lengths).
 * @param[in]     chL, chR    Arm chain indices (must be complete).
 * @param[in]     ads_eff     ADS blend, 0..1.
 * @param[in]     jog_blend   Jog/low-stance blend, 0..1.
 */
static void TetherGunToShoulders(Matrix *gun, Vector3 sh_r, Vector3 sh_l, const Model *sayori,
                                 const SayoriArmChainIdx *chL, const SayoriArmChainIdx *chR, float ads_eff,
                                 float jog_blend) {
    if (chL->arm < 0 || chR->arm < 0 || chL->elbow < 0 || chR->elbow < 0 || chL->wrist < 0 || chR->wrist < 0) return;

    Vector3 sh[2] = { sh_r, sh_l };
    Vector3 sock[2], fdir[2];
    float reach[2];
    const SayoriArmChainIdx *chs[2] = { chR, chL };
    sock[0] = (Vector3){ +0.015f, -0.022f, +0.008f };
    sock[1] = (Vector3){ -0.016f, -0.026f, -0.002f };
    fdir[0] = Vector3Normalize((Vector3){ -0.22f, -0.17f, -0.96f });
    fdir[1] = Vector3Normalize((Vector3){ +0.28f, -0.14f, -0.95f });
    for (int h = 0; h < 2; h++) {
        Vector3 a = sayori->skeleton.bindPose[chs[h]->arm].translation;
        Vector3 e = sayori->skeleton.bindPose[chs[h]->elbow].translation;
        Vector3 w = sayori->skeleton.bindPose[chs[h]->wrist].translation;
        reach[h] = 0.945f * (Vector3Distance(a, e) + Vector3Distance(e, w));
    }

    Vector3 sight_axis = Vector3Normalize(TransformDirByMatrix((Vector3){ 0.0f, 0.0f, -1.0f }, *gun));
    int hand_count = (jog_blend > 0.40f) ? 1 : 2;

    for (int it = 0; it < 3; it++) {
        for (int h = 0; h < hand_count; h++) {
            Vector3 wr = Vector3Subtract(Vector3Transform(sock[h], *gun),
                                         Vector3Scale(TransformDirByMatrix(fdir[h], *gun), 0.057f));
            Vector3 d = Vector3Subtract(wr, sh[h]);
            float len = Vector3Length(d);
            float excess = len - reach[h];
            if (excess > 0.0f && len > 1e-5f) {
                Vector3 push = Vector3Scale(sight_axis, -excess);
                gun->m12 += push.x;
                gun->m13 += push.y;
                gun->m14 += push.z;
            }
        }

        Vector3 chest_mid = Vector3Scale(Vector3Add(sh[0], sh[1]), 0.5f);
        chest_mid.y -= 0.04f;
        Vector3 grip_w = Vector3Transform((Vector3){ 0.0f, -0.024f, 0.003f }, *gun);
        Vector3 d_chest = Vector3Subtract(grip_w, chest_mid);
        float d_horiz = sqrtf(d_chest.x * d_chest.x + d_chest.z * d_chest.z);
        const float min_chest_dist = 0.170f;
        if (d_horiz < min_chest_dist && d_horiz > 1e-5f && d_chest.y > -0.22f && d_chest.y < 0.22f) {
            float push_mag = min_chest_dist - d_horiz;
            Vector3 push_dir = Vector3Normalize((Vector3){ d_chest.x, 0.0f, d_chest.z });
            gun->m12 += push_dir.x * push_mag;
            gun->m14 += push_dir.z * push_mag;
        }
    }
}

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

  while (!WindowShouldClose()) {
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
    heel_shock_spring.target = 0.0f;

    UpdateSpringDamper(&recoil_pitch_spring, 540.0f, 38.0f, dt);
    UpdateSpringDamper(&recoil_z_spring, 520.0f, 36.0f, dt);
    UpdateSpringDamper(&recoil_roll_spring, 540.0f, 38.0f, dt);
    UpdateSpringDamper(&recoil_yaw_spring, 540.0f, 38.0f, dt);
    UpdateSpringDamper(&cam_recoil_pitch_spring, 640.0f, 44.0f, dt);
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
          ev_fumble_bump = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.in_knots[4] && !ev_mag_seated) {
          m1911_mag_ammo = 7;
          recoil_pitch_spring.vel += 28.0f * m1911_reload_prof.tap_scale;
          recoil_z_spring.vel     -= 0.09f * m1911_reload_prof.tap_scale;
          lag_roll.vel            += 10.0f * m1911_reload_prof.tap_scale;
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
          ev_mag_dropped = true;
        }
        if (m1911_reload_prof.has_mag_fumble && m1911_reload_time >= m1911_reload_prof.fumble_hit_t && !ev_fumble_bump) {
          recoil_pitch_spring.vel += 20.0f;
          recoil_roll_spring.vel  += m1911_reload_prof.fumble_sign * 26.0f;
          recoil_z_spring.vel     -= 0.05f;
          ev_fumble_bump = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.in_knots[3] && !ev_mag_seated) {
          m1911_mag_ammo = 7;
          recoil_pitch_spring.vel += 32.0f * m1911_reload_prof.tap_scale;
          recoil_z_spring.vel     -= 0.10f * m1911_reload_prof.tap_scale;
          lag_roll.vel            += 12.0f * m1911_reload_prof.tap_scale;
          ev_mag_seated = true;
        }
        if (m1911_reload_prof.has_slide_hesitate && m1911_reload_time >= m1911_reload_prof.slide_slip_t && !ev_slide_slip) {
          recoil_pitch_spring.vel -= 10.0f;
          recoil_roll_spring.vel  += 16.0f;
          ev_slide_slip = true;
        }
        if (m1911_reload_time >= m1911_reload_prof.in_knots[4] && !ev_slide_released) {
          m1911_chambered = 1;
          if (m1911_mag_ammo > 0) m1911_mag_ammo--;
          recoil_z_spring.vel     -= 0.18f;
          recoil_pitch_spring.vel -= 22.0f;
          lag_roll.vel            += 14.0f;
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

    float cam_roll_deg = (cur_wp == 1 ? (0.9f * ads_eff) : 0.0f) + lag_roll.pos * 0.08f + torso_lean_roll.pos * 0.12f + lean_spring.pos * 9.2f;
    float cam_roll_rad = cam_roll_deg * DEG2RAD;
    Vector3 cam_fwd_n = Vector3Normalize(vis_cam_fwd);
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
          SolveSayoriWorldArmIK(&sayori_anim, sayoriModel, invBodyMat, gunWorldMat, gunAnchor, &s_chain_r, true,  wall_lift_t, is_crouching, current_cam.pitch,
                                arm_base_r, sh_base_r, q_spine, chest_center, 0.0f, 0.0f, 0.0f, 0.0f, &m1911_inspect, &m1911_reload);
          SolveSayoriWorldArmIK(&sayori_anim, sayoriModel, invBodyMat, gunWorldMat, gunAnchor, &s_chain_l, false, wall_lift_t, is_crouching, current_cam.pitch,
                                arm_base_l, sh_base_l, q_spine, chest_center, support_shear_z.pos, support_shear_yaw.pos, jog_blend, gait_cycle, &m1911_inspect, &m1911_reload);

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
                              &m1911_reload, &grip_dynamics);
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

      for (int i = 0; i < MAX_SPARKS; i++) {
        if (world_sparks[i].life > 0.0f) {
          world_sparks[i].life -= dt;
          world_sparks[i].vel.y -= 9.8f * dt;
          world_sparks[i].pos = Vector3Add(world_sparks[i].pos, Vector3Scale(world_sparks[i].vel, dt));
          float alpha = Clamp(world_sparks[i].life / world_sparks[i].max_life, 0.0f, 1.0f);
          Color c = world_sparks[i].color;
          c.a = (unsigned char)(alpha * 255);
          Vector3 p1 = world_sparks[i].pos;
          Vector3 p2 = Vector3Subtract(p1, Vector3Scale(world_sparks[i].vel, 0.02f));
          DrawLine3D(p1, p2, c);
        }
      }

      int flat_norm_casing = 0;
      SetShaderValue(dyn_light_shader, dyn_flat_norm_loc, &flat_norm_casing, SHADER_UNIFORM_INT);
      for (int i = 0; i < MAX_CASINGS; i++) {
        if (world_casings[i].life > 0.0f) {
          world_casings[i].life -= dt;
          if (world_casings[i].bounces < 3) {
            world_casings[i].vel.y -= 9.81f * dt;
            world_casings[i].pos = Vector3Add(world_casings[i].pos, Vector3Scale(world_casings[i].vel, dt));
            Vector3 ax = world_casings[i].axis;
            ax = Vector3Add(ax, Vector3Scale(Vector3CrossProduct(world_casings[i].spin, ax), dt));
            world_casings[i].axis = (Vector3LengthSqr(ax) > 1e-5f) ? Vector3Normalize(ax) : (Vector3){1, 0, 0};

            float floor_y = (is_arena_mode >= 2)
                ? GetGroundHeight(world_casings[i].pos.x, world_casings[i].pos.z, world_casings[i].pos.y, 0.35f)
                : 0.02f;
            if (world_casings[i].pos.y <= floor_y + 0.008f) {
              world_casings[i].pos.y = floor_y + 0.008f;
              world_casings[i].vel.y = fabsf(world_casings[i].vel.y) * 0.40f;
              world_casings[i].vel.x *= 0.58f;
              world_casings[i].vel.z *= 0.58f;
              world_casings[i].spin = Vector3Scale(world_casings[i].spin, 0.45f);
              world_casings[i].bounces++;
              if (world_casings[i].bounces >= 3 || fabsf(world_casings[i].vel.y) < 0.25f) {
                world_casings[i].bounces = 3;
                world_casings[i].axis = Vector3Normalize((Vector3){ world_casings[i].axis.x, 0.0f, world_casings[i].axis.z + 0.01f });
              }
            }
          }
          float fade = Clamp(world_casings[i].life / 0.6f, 0.0f, 1.0f);
          casing_mat.maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 228, 188, 92, (unsigned char)(fade * 255.0f) };
          Quaternion q_case = QuaternionFromVector3ToVector3((Vector3){0.0f, 1.0f, 0.0f}, world_casings[i].axis);
          Matrix m_case = MatrixMultiply(
              MatrixMultiply(MatrixTranslate(0.0f, -0.010f, 0.0f), QuaternionToMatrix(q_case)),
              MatrixTranslate(world_casings[i].pos.x, world_casings[i].pos.y, world_casings[i].pos.z)
          );
          DrawMesh(casing_mesh, casing_mat, m_case);
        }
      }

      int flat_norm_mag = 1;
      SetShaderValue(dyn_light_shader, dyn_flat_norm_loc, &flat_norm_mag, SHADER_UNIFORM_INT);
      for (int i = 0; i < MAX_DROPPED_MAGS; i++) {
        if (world_mags[i].life > 0.0f) {
          world_mags[i].life -= dt;
          if (!world_mags[i].settled) {
            world_mags[i].vel.y -= 9.81f * dt;
            Vector3 next_pos = Vector3Add(world_mags[i].pos, Vector3Scale(world_mags[i].vel, dt));

            if (is_arena_mode >= 2) {
              float rx = next_pos.x, rz = next_pos.z;
              ResolveWalls(&rx, &rz, next_pos.y, 0.05f, 0.14f, 0.0f);
              if (fabsf(rx - next_pos.x) > 1e-4f) world_mags[i].vel.x *= -0.35f;
              if (fabsf(rz - next_pos.z) > 1e-4f) world_mags[i].vel.z *= -0.35f;
              next_pos.x = rx;
              next_pos.z = rz;
            }
            world_mags[i].pos = next_pos;

            float ang_spd = Vector3Length(world_mags[i].ang_vel);
            if (ang_spd > 1e-4f) {
              Quaternion dq = QuaternionFromAxisAngle(Vector3Scale(world_mags[i].ang_vel, 1.0f / ang_spd), ang_spd * dt);
              world_mags[i].rot = QuaternionNormalize(QuaternionMultiply(dq, world_mags[i].rot));
            }

            float floor_y = (is_arena_mode >= 2)
                ? GetGroundHeight(world_mags[i].pos.x, world_mags[i].pos.z, world_mags[i].pos.y, 0.45f)
                : 0.01f;
            float half_thick = 0.016f;
            if (world_mags[i].pos.y <= floor_y + half_thick) {
              world_mags[i].pos.y = floor_y + half_thick;
              world_mags[i].vel.y = fabsf(world_mags[i].vel.y) * 0.28f;
              world_mags[i].vel.x *= 0.52f;
              world_mags[i].vel.z *= 0.52f;
              world_mags[i].ang_vel = Vector3Scale(world_mags[i].ang_vel, 0.42f);
              world_mags[i].bounces++;
              if (world_mags[i].bounces >= 3 || fabsf(world_mags[i].vel.y) < 0.24f) {
                world_mags[i].settled = true;
                world_mags[i].vel = (Vector3){ 0.0f, 0.0f, 0.0f };
                world_mags[i].pos.y = floor_y + 0.0085f;
                Vector3 fwd_flat = Vector3RotateByQuaternion((Vector3){ 0.0f, 1.0f, 0.0f }, world_mags[i].rot);
                float settle_yaw = atan2f(fwd_flat.x, fwd_flat.z);
                world_mags[i].rot = QuaternionMultiply(
                    QuaternionFromAxisAngle((Vector3){ 0.0f, 1.0f, 0.0f }, settle_yaw),
                    QuaternionMultiply(
                        QuaternionFromAxisAngle((Vector3){ 1.0f, 0.0f, 0.0f }, 90.0f * DEG2RAD),
                        QuaternionFromAxisAngle((Vector3){ 0.0f, 1.0f, 0.0f }, 90.0f * DEG2RAD)
                    )
                );
              }
            }
          }
          float fade = Clamp(world_mags[i].life / 1.0f, 0.0f, 1.0f);
          mag_mat.maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 54, 58, 66, (unsigned char)(fade * 255.0f) };
          Matrix m_mag = MatrixMultiply(
              QuaternionToMatrix(world_mags[i].rot),
              MatrixTranslate(world_mags[i].pos.x, world_mags[i].pos.y, world_mags[i].pos.z)
          );
          DrawMesh(mag_mesh, mag_mat, m_mag);
          Matrix m_base = MatrixMultiply(MatrixTranslate(0.0f, -0.052f, 0.0f), m_mag);
          mag_mat.maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 36, 39, 45, (unsigned char)(fade * 255.0f) };
          DrawMesh(mag_base_mesh, mag_mat, m_base);
        }
      }

      rlDisableDepthMask();
      rlSetBlendFactorsSeparate(0x0302, 0x0303, 1, 0x0303, 0x8006, 0x8006);
      BeginBlendMode(BLEND_CUSTOM_SEPARATE);
      float smoke_r = Clamp(world_amb_col.x * 0.85f + world_light_col.x * 0.40f + muz_int * 0.65f, 0.14f, 1.0f);
      float smoke_g = Clamp(world_amb_col.y * 0.85f + world_light_col.y * 0.40f + muz_int * 0.48f, 0.16f, 1.0f);
      float smoke_b = Clamp(world_amb_col.z * 0.85f + world_light_col.z * 0.40f + muz_int * 0.22f, 0.20f, 1.0f);
      for (int i = 0; i < MAX_SMOKE; i++) {
        if (world_smoke[i].life > 0.0f) {
          world_smoke[i].life -= dt;
          world_smoke[i].vel.x *= (1.0f - fminf(1.0f, 2.8f * dt));
          world_smoke[i].vel.z *= (1.0f - fminf(1.0f, 2.8f * dt));
          world_smoke[i].vel.y += 0.22f * dt;
          world_smoke[i].pos = Vector3Add(world_smoke[i].pos, Vector3Scale(world_smoke[i].vel, dt));
          world_smoke[i].size += world_smoke[i].grow_rate * dt;
          float t_life = Clamp(world_smoke[i].life / world_smoke[i].max_life, 0.0f, 1.0f);
          float fade = sinf(t_life * PI * 0.5f) * t_life * world_smoke[i].alpha_scale;
          Color scol = (Color){
            (unsigned char)(smoke_r * 235.0f),
            (unsigned char)(smoke_g * 232.0f),
            (unsigned char)(smoke_b * 228.0f),
            (unsigned char)Clamp(fade * 255.0f, 0.0f, 255.0f)
          };
          DrawBillboard(camera, smoke_puff_tex, world_smoke[i].pos, world_smoke[i].size, scol);
        }
      }
      EndBlendMode();
      rlEnableDepthMask();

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
      float ui_a = Clamp(m1911_reload.mag_check_ui_alpha, 0.0f, 1.0f);
      char mag_txt[16];
      snprintf(mag_txt, sizeof(mag_txt), "%d/7", m1911_mag_ammo);

      int fw = final_target.texture.width;
      int fh = final_target.texture.height;
      int font_sz = (int)Clamp((float)fh * 0.044f, 18.0f, 36.0f);
      int txt_w = MeasureText(mag_txt, font_sz);
      int pad_x = (int)(font_sz * 0.45f);
      int pad_y = (int)(font_sz * 0.24f);
      int box_w = txt_w + pad_x * 2;
      int box_h = font_sz + pad_y * 2;

      float bx = Clamp(mag_ui_screen.x - (float)box_w * 0.5f, 12.0f, (float)(fw - box_w - 12));
      float by = Clamp(mag_ui_screen.y - (float)box_h * 0.5f, 12.0f, (float)(fh - box_h - 12));

      Rectangle pill = { bx, by, (float)box_w, (float)box_h };
      Color bg_col  = { 14, 16, 22, (unsigned char)(175.0f * ui_a) };
      Color brd_col = (m1911_mag_ammo == 0)
          ? (Color){ 235, 88, 78, (unsigned char)(210.0f * ui_a) }
          : (m1911_mag_ammo <= 2)
              ? (Color){ 245, 190, 82, (unsigned char)(200.0f * ui_a) }
              : (Color){ 225, 232, 240, (unsigned char)(140.0f * ui_a) };
      Color txt_col = (m1911_mag_ammo == 0)
          ? (Color){ 255, 108, 98, (unsigned char)(255.0f * ui_a) }
          : (m1911_mag_ammo <= 2)
              ? (Color){ 255, 212, 110, (unsigned char)(255.0f * ui_a) }
              : (Color){ 246, 248, 252, (unsigned char)(255.0f * ui_a) };

      DrawRectangleRounded(pill, 0.35f, 6, bg_col);
      DrawRectangleRoundedLinesEx(pill, 0.35f, 6, 1.5f, brd_col);
      DrawText(mag_txt, (int)bx + pad_x + 1, (int)by + pad_y + 1, font_sz, (Color){ 0, 0, 0, (unsigned char)(160.0f * ui_a) });
      DrawText(mag_txt, (int)bx + pad_x,     (int)by + pad_y,     font_sz, txt_col);
    }

    EndTextureMode();

    Image img = LoadImageFromTexture(final_target.texture);
    ImageFlipVertical(&img);
    ImageFormat(&img, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);

    int dataSize = img.width * img.height * 4;
    int msg_type = 0;
    fwrite(&msg_type, sizeof(int), 1, stdout);
    fwrite(&dataSize, sizeof(int), 1, stdout);
    fwrite(img.data, 1, dataSize, stdout);
    fflush(stdout);
    UnloadImage(img);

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
  shadow_mat.shader.id = 0;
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
  casing_mat.shader.id = 0;
  UnloadMaterial(casing_mat);
  UnloadMesh(casing_mesh);
  mag_mat.shader.id = 0;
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
  return 0;
}
