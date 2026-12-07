/**
 * @brief M1911 inspection, procedural unique reloads, Mag Check, stress tremor, and world firing FX.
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
    float lhand_open_t;
    float lhand_transit_arc;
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
            p->fumble_amp_x = ReloadRandRange(0.0085f, 0.0120f) * (0.85f + 0.25f * p->stress_at_start);
            p->fumble_amp_z = ReloadRandRange(0.0055f, 0.0085f) * (0.85f + 0.25f * p->stress_at_start);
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
        p->fumble_hit_t = p->in_knots[3] + (p->in_knots[4] - p->in_knots[3]) * 0.36f;
    } else {
        float ok[6] = { 0.00f, 0.22f, 0.78f, 1.26f, 1.66f, 2.15f };
        for (int i = 0; i < 6; i++) p->out_knots[i] = ok[i];
        p->in_knots[0] = 0.00f;
        p->in_knots[1] = p->in_knots[0] + (ok[1] - ok[0]) / spd_tilt;
        p->in_knots[2] = p->in_knots[1] + (ok[2] - ok[1]) / spd_belt;
        p->in_knots[3] = p->in_knots[2] + (ok[3] - ok[2]) / spd_insert + fumble_extra;
        p->in_knots[4] = p->in_knots[3] + (ok[4] - ok[3]) / spd_rack + slip_extra;
        p->in_knots[5] = p->in_knots[4] + (ok[5] - ok[4]) / spd_tilt;
        p->fumble_hit_t = p->in_knots[2] + (p->in_knots[3] - p->in_knots[2]) * 0.36f;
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

    out->lhand_mag_blend   = InspectSmoothStep(0.04f, 0.30f, hold_p);
    out->lhand_pinch_t     = InspectSmoothStep(0.18f, 0.44f, hold_p);
    out->lhand_open_t      = InspectWindow(hold_p, 0.02f, 0.14f, 0.20f, 0.34f);
    out->lhand_transit_arc = InspectWindow(hold_p, 0.02f, 0.14f, 0.20f, 0.34f);
    out->rthumb_release_t  = InspectWindow(hold_p, 0.04f, 0.14f, 0.24f, 0.38f);
    out->mag_check_ui_alpha = (r_held && present_w > 0.35f) ? ui_alpha : 0.0f;
}

/**
 * @brief Evaluates zero-clip magazine insertion along the magwell axis with rim-stop gate.
 */
static void EvaluateMagInsertCurve(float u, float start_dist, const M1911ReloadProfile *prof,
                                   Vector3 trem, float *out_dist, Vector3 *out_off,
                                   Vector3 *out_rot, float *out_rim_jolt, float *out_push_w) {
    const float rim_gate = 0.103f;
    float dist = 0.0f;
    Vector3 off = { 0.0f, 0.0f, 0.0f };
    Vector3 rot = { 0.0f, 0.0f, 0.0f };
    float rim_jolt = 0.0f;
    float push_w = 0.0f;

    if (prof->has_mag_fumble) {
        if (u < 0.36f) {
            float a = InspectSmoothStep(0.00f, 0.36f, u);
            dist = Lerp(start_dist, rim_gate, a);
            float off_w = sinf(a * PI * 0.5f);
            off.x = prof->fumble_sign * prof->fumble_amp_x * off_w;
            off.z = prof->fumble_amp_z * off_w;
            rot.z = prof->fumble_sign * 5.5f * off_w;
            rot.x = 3.5f * off_w;
        } else if (u < 0.58f) {
            float b = InspectSmoothStep(0.36f, 0.58f, u);
            float back_arc = sinf(b * PI);
            dist = rim_gate + 0.022f * back_arc;
            float corr = 1.0f - b;
            off.x = prof->fumble_sign * prof->fumble_amp_x * corr;
            off.z = prof->fumble_amp_z * corr;
            rot.z = prof->fumble_sign * 5.5f * corr;
            rot.x = 3.5f * corr;
        } else {
            float c = Clamp((u - 0.58f) / 0.42f, 0.0f, 1.0f);
            float c_snap = powf(c, 1.30f);
            dist = Lerp(rim_gate, 0.0f, c_snap);
            push_w = InspectSmoothStep(0.45f, 1.0f, c);
        }
        rim_jolt = InspectWindow(u, 0.33f, 0.36f, 0.38f, 0.48f);
    } else {
        float u_in = powf(u, 1.18f);
        dist = start_dist * (1.0f - InspectSmoothStep(0.0f, 1.0f, u_in));
        float outside_w = InspectSmoothStep(0.100f, 0.132f, dist);
        float hunt_w = sinf(u * PI);
        off.x = prof->hunt_sign * prof->hunt_amp * hunt_w * outside_w;
        rot.z = prof->hunt_sign * 2.8f * hunt_w * outside_w;
        push_w = InspectSmoothStep(0.62f, 1.0f, u);
    }

    float free_gate = InspectSmoothStep(0.100f, 0.130f, dist);
    off.x += trem.x * 0.0026f * free_gate;
    off.y += trem.y * 0.0022f * free_gate;
    off.z += trem.z * 0.0020f * free_gate;

    *out_dist = dist;
    *out_off = off;
    *out_rot = rot;
    *out_rim_jolt = rim_jolt;
    *out_push_w = push_w;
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
    float ext_tug  = InspectWindow(t, 0.27f, 0.33f, 0.36f, 0.46f);

    float extract_dist = 0.0f;
    Vector3 extra_mag_off = { 0.0f, 0.0f, 0.0f };
    Vector3 extra_mag_rot = { 0.0f, 0.0f, 0.0f };
    float rim_jolt = 0.0f;
    float push_w = 0.0f;

    if (t < 0.28f) {
        extract_dist = 0.0f;
    } else if (t < 0.68f) {
        float u_ext = Clamp((t - 0.28f) / 0.40f, 0.0f, 1.0f);
        float fric_e = u_ext * u_ext * (1.75f - 0.75f * u_ext);
        extract_dist = 0.175f * Clamp(fric_e, 0.0f, 1.0f);
    } else if (t < 1.00f) {
        extract_dist = 0.185f;
        out->mag_scale = 0.0f;
    } else if (t < 1.44f) {
        float u = Clamp((t - 1.00f) / (1.44f - 1.00f), 0.0f, 1.0f);
        EvaluateMagInsertCurve(u, 0.175f, prof, trem, &extract_dist, &extra_mag_off, &extra_mag_rot, &rim_jolt, &push_w);
    } else {
        extract_dist = 0.0f;
    }

    out->gun_pos_add = (Vector3){
        +0.010f * w_tilt,
        (+0.072f + prof->gun_y_delta) * w_tilt - 0.0045f * ext_tug + 0.0055f * push_w + 0.014f * tap_bump,
        +0.022f * w_tilt
    };
    out->gun_pitch_add = (+26.0f + prof->tilt_pitch_delta) * w_tilt - 1.8f * ext_tug + 2.2f * push_w + 6.0f * tap_bump + 4.0f * rim_jolt;
    out->gun_yaw_add   = (-28.0f + prof->tilt_yaw_delta)   * w_tilt;
    out->gun_roll_add  = (-38.0f + prof->tilt_roll_delta)  * w_tilt + 5.0f * tap_bump + prof->fumble_sign * 4.5f * rim_jolt;

    out->mag_pos_add = Vector3Add(Vector3Scale(M1911_MAG_DOWN_AXIS, extract_dist), extra_mag_off);
    out->mag_rot_deg = extra_mag_rot;

    float grab_out = InspectWindow(t, 0.06f, 0.26f, 0.64f, 0.72f);
    float seat_in  = InspectWindow(t, 0.90f, 1.00f, 1.44f, 1.66f);
    out->lhand_mag_blend   = Clamp(grab_out + seat_in, 0.0f, 1.0f);
    out->lhand_belt_blend  = InspectWindow(t, 0.60f, 0.72f, 0.88f, 1.00f);
    out->lhand_pinch_t     = InspectWindow(t, 0.22f, 0.30f, 1.42f, 1.54f);
    out->lhand_open_t      = Clamp(InspectWindow(t, 0.04f, 0.14f, 0.20f, 0.28f) +
                                   InspectWindow(t, 1.44f, 1.54f, 1.62f, 1.76f), 0.0f, 1.0f);
    out->lhand_transit_arc = Clamp(InspectWindow(t, 0.04f, 0.16f, 0.22f, 0.30f) +
                                   InspectWindow(t, 1.46f, 1.58f, 1.66f, 1.80f), 0.0f, 1.0f);
    out->rthumb_release_t  = InspectWindow(t, 0.10f, 0.22f, 0.32f, 0.44f);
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

    Vector3 extra_mag_off = { 0.0f, 0.0f, 0.0f };
    Vector3 extra_mag_rot = { 0.0f, 0.0f, 0.0f };
    float rim_jolt = 0.0f;
    float push_w = 0.0f;

    if (t >= 0.22f && t < 0.78f) {
        out->mag_scale = 0.0f;
        out->mag_pos_add = Vector3Scale(M1911_MAG_DOWN_AXIS, 0.175f);
    } else if (t >= 0.78f && t < 1.26f) {
        float u = Clamp((t - 0.78f) / (1.26f - 0.78f), 0.0f, 1.0f);
        float dist = 0.0f;
        EvaluateMagInsertCurve(u, 0.175f, prof, trem, &dist, &extra_mag_off, &extra_mag_rot, &rim_jolt, &push_w);
        out->mag_pos_add = Vector3Add(Vector3Scale(M1911_MAG_DOWN_AXIS, dist), extra_mag_off);
        out->mag_rot_deg = extra_mag_rot;
    } else {
        out->mag_pos_add = (Vector3){ 0.0f, 0.0f, 0.0f };
    }

    float slide_pull = (0.14f + prof->slingshot_extra) * InspectWindow(t, 1.50f, 1.61f, 1.65f, 1.70f);
    float slip_w = 0.0f;
    if (prof->has_slide_hesitate) {
        slip_w = InspectWindow(t, 1.38f, 1.45f, 1.49f, 1.56f);
        slide_pull += 0.06f * slip_w;
    }
    out->slide_override = slide_pull;

    out->gun_pos_add = (Vector3){
        +0.012f * w_tilt - 0.008f * w_rack,
        (+0.076f + prof->gun_y_delta) * w_tilt + 0.006f * push_w + 0.016f * tap_bump + 0.036f * w_rack,
        +0.022f * w_tilt + 0.022f * w_rack - 0.011f * slide_pull
    };
    out->gun_pitch_add = (+28.0f + prof->tilt_pitch_delta) * w_tilt + 7.0f * flick + 2.5f * push_w + 6.0f * tap_bump + 14.0f * w_rack + 4.5f * rim_jolt - 3.0f * slip_w;
    out->gun_yaw_add   = (-30.0f + prof->tilt_yaw_delta)   * w_tilt - 16.0f * w_rack;
    out->gun_roll_add  = (-42.0f + prof->tilt_roll_delta)  * w_tilt - 10.0f * flick - 26.0f * w_rack + prof->fumble_sign * 5.0f * rim_jolt + 4.5f * slip_w;

    out->lhand_belt_blend  = InspectWindow(t, 0.08f, 0.30f, 0.62f, 0.78f);
    out->lhand_mag_blend   = InspectWindow(t, 0.68f, 0.78f, 1.26f, 1.38f);
    out->lhand_slide_blend = InspectWindow(t, 1.34f, 1.50f, 1.74f, 1.96f);
    out->lhand_pinch_t     = InspectWindow(t, 0.56f, 0.76f, 1.26f, 1.35f);
    out->lhand_open_t      = Clamp(InspectWindow(t, 1.28f, 1.38f, 1.46f, 1.54f) +
                                   InspectWindow(t, 1.72f, 1.82f, 1.90f, 2.04f), 0.0f, 1.0f);
    out->lhand_transit_arc = Clamp(InspectWindow(t, 1.26f, 1.38f, 1.46f, 1.55f) +
                                   InspectWindow(t, 1.72f, 1.84f, 1.92f, 2.08f), 0.0f, 1.0f);
    out->rthumb_release_t  = InspectWindow(t, 0.06f, 0.18f, 0.26f, 0.38f);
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

/**
 * @brief Updates and renders world-space bullet sparks, 3D casings, dropped magazines, and smoke puffs.
 *
 * @param[in] dt               Frame delta time in seconds.
 * @param[in] camera           Active 3D camera for smoke billboarding.
 * @param[in] dyn_light_shader World dynamic lighting shader bound to casings and magazines.
 * @param[in] dyn_flat_norm_loc Uniform location of u_use_flat_normals.
 * @param[in] casing_mesh      Static 3D brass casing cylinder mesh.
 * @param[in,out] casing_mat   Brass casing material (diffuse alpha updated per fade).
 * @param[in] mag_mesh         Static 3D magazine body mesh.
 * @param[in] mag_base_mesh    Static 3D magazine baseplate mesh.
 * @param[in,out] mag_mat      Dropped magazine material.
 * @param[in] smoke_puff_tex   Procedural radial smoke billboard texture.
 * @param[in] world_amb_col    Current world ambient color for smoke lighting tint.
 * @param[in] world_light_col  Current world directional light color for smoke lighting tint.
 * @param[in] muz_int          Current muzzle flash intensity.
 */
static void UpdateAndDrawM1911WorldFX(float dt, Camera3D camera,
                                      Shader dyn_light_shader, int dyn_flat_norm_loc,
                                      Mesh casing_mesh, Material *casing_mat,
                                      Mesh mag_mesh, Mesh mag_base_mesh, Material *mag_mat,
                                      Texture2D smoke_puff_tex,
                                      Vector3 world_amb_col, Vector3 world_light_col, float muz_int) {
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
            casing_mat->maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 228, 188, 92, (unsigned char)(fade * 255.0f) };
            Quaternion q_case = QuaternionFromVector3ToVector3((Vector3){0.0f, 1.0f, 0.0f}, world_casings[i].axis);
            Matrix m_case = MatrixMultiply(
                MatrixMultiply(MatrixTranslate(0.0f, -0.010f, 0.0f), QuaternionToMatrix(q_case)),
                MatrixTranslate(world_casings[i].pos.x, world_casings[i].pos.y, world_casings[i].pos.z)
            );
            DrawMesh(casing_mesh, *casing_mat, m_case);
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
            mag_mat->maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 54, 58, 66, (unsigned char)(fade * 255.0f) };
            Matrix m_mag = MatrixMultiply(
                QuaternionToMatrix(world_mags[i].rot),
                MatrixTranslate(world_mags[i].pos.x, world_mags[i].pos.y, world_mags[i].pos.z)
            );
            DrawMesh(mag_mesh, *mag_mat, m_mag);
            Matrix m_base = MatrixMultiply(MatrixTranslate(0.0f, -0.052f, 0.0f), m_mag);
            mag_mat->maps[MATERIAL_MAP_DIFFUSE].color = (Color){ 36, 39, 45, (unsigned char)(fade * 255.0f) };
            DrawMesh(mag_base_mesh, *mag_mat, m_base);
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
}

/**
 * @brief Renders the diegetic N/7 magazine count overlay anchored to the magazine screen position.
 *
 * @param[in] screen_pos  Projected 2D magazine center in final_target pixel coordinates.
 * @param[in] fw, fh      Final render target width and height in pixels.
 * @param[in] mag_ammo    Remaining rounds inside the magazine (0..7).
 * @param[in] ui_alpha    Fade weight in (0, 1].
 */
static void DrawMagCheckOverlay(Vector2 screen_pos, int fw, int fh, int mag_ammo, float ui_alpha) {
    float ui_a = Clamp(ui_alpha, 0.0f, 1.0f);
    char mag_txt[16];
    snprintf(mag_txt, sizeof(mag_txt), "%d/7", mag_ammo);

    int font_sz = (int)Clamp((float)fh * 0.044f, 18.0f, 36.0f);
    int txt_w = MeasureText(mag_txt, font_sz);
    int pad_x = (int)(font_sz * 0.45f);
    int pad_y = (int)(font_sz * 0.24f);
    int box_w = txt_w + pad_x * 2;
    int box_h = font_sz + pad_y * 2;

    float bx = Clamp(screen_pos.x - (float)box_w * 0.5f, 12.0f, (float)(fw - box_w - 12));
    float by = Clamp(screen_pos.y - (float)box_h * 0.5f, 12.0f, (float)(fh - box_h - 12));

    Rectangle pill = { bx, by, (float)box_w, (float)box_h };
    Color bg_col  = { 14, 16, 22, (unsigned char)(175.0f * ui_a) };
    Color brd_col = (mag_ammo == 0)
        ? (Color){ 235, 88, 78, (unsigned char)(210.0f * ui_a) }
        : (mag_ammo <= 2)
            ? (Color){ 245, 190, 82, (unsigned char)(200.0f * ui_a) }
            : (Color){ 225, 232, 240, (unsigned char)(140.0f * ui_a) };
    Color txt_col = (mag_ammo == 0)
        ? (Color){ 255, 108, 98, (unsigned char)(255.0f * ui_a) }
        : (mag_ammo <= 2)
            ? (Color){ 255, 212, 110, (unsigned char)(255.0f * ui_a) }
            : (Color){ 246, 248, 252, (unsigned char)(255.0f * ui_a) };

    DrawRectangleRounded(pill, 0.35f, 6, bg_col);
    DrawRectangleRoundedLinesEx(pill, 0.35f, 6, 1.5f, brd_col);
    DrawText(mag_txt, (int)bx + pad_x + 1, (int)by + pad_y + 1, font_sz, (Color){ 0, 0, 0, (unsigned char)(160.0f * ui_a) });
    DrawText(mag_txt, (int)bx + pad_x,     (int)by + pad_y,     font_sz, txt_col);
}
