#ifndef RB_SERVER_TYPES_H
#define RB_SERVER_TYPES_H

/**
 * @brief Shared types, GLAD bindings, world globals, and math helpers for raylib_server.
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

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <stdarg.h>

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

#endif
