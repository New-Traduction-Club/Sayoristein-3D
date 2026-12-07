/**
 * @brief Sayori full-body procedural IK: spine, adaptive legs, arms, fingers, and skirt cloth.
 */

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
 * @brief Solves two-bone arm joint positions (elbow E and wrist W) with optional thorax swivel clearance.
 *
 * @param[in]  S, wrist_target   Shoulder origin and desired wrist position (body space).
 * @param[in]  L1, L2            Upper-arm and forearm lengths.
 * @param[in]  pole              Elbow pole direction (body space).
 * @param[in]  is_right          True for right arm, false for left arm.
 * @param[in]  chest_center      Thorax ellipsoid center (body space).
 * @param[in]  spine_accum_rot   Thorax accumulated rotation.
 * @param[in]  suppress_swivel   When >= 0.5 disables thorax swivel search.
 * @param[out] out_E, out_W      Solved elbow and clamped wrist positions.
 */
static void SolveTwoBoneArmPositions(Vector3 S, Vector3 wrist_target, float L1, float L2,
                                     Vector3 pole, bool is_right,
                                     Vector3 chest_center, Quaternion spine_accum_rot,
                                     float suppress_swivel,
                                     Vector3 *out_E, Vector3 *out_W) {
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

    float base_clr = ChestSwivelClearance(S, u_sw, W, L1, cos_a, sin_a, bend_dir, 0.0f, chest_center, spine_accum_rot);
    if (base_clr < 1.0f && suppress_swivel < 0.5f) {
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

    *out_E = Vector3Add(S, Vector3Add(Vector3Scale(u_sw, L1 * cos_a), Vector3Scale(bend_dir, L1 * sin_a)));
    *out_W = W;
}

/**
 * @brief Computes a straight-wrist quaternion aligned with forearm axis u_fore_cur.
 *
 * @param[in] F_bind, T_bind, P_bind_ref  Wrist bind-pose orthonormal frame.
 * @param[in] u_fore_cur                  Unit forearm vector from elbow to wrist.
 * @param[in] P_want_mod                  Desired palm normal in body/model space.
 * @param[in] fallback                    Fallback wrist delta if degenerate.
 * @return Straight-wrist rotation delta in body space.
 */
static Quaternion ComputeStraightLeftWrist(Vector3 F_bind, Vector3 T_bind, Vector3 P_bind_ref,
                                           Vector3 u_fore_cur, Vector3 P_want_mod,
                                           Quaternion fallback) {
    Vector3 P_rel_ortho = Vector3Subtract(P_want_mod, Vector3Scale(u_fore_cur, Vector3DotProduct(P_want_mod, u_fore_cur)));
    if (Vector3LengthSqr(P_rel_ortho) <= 1e-6f) return fallback;
    P_rel_ortho = Vector3Normalize(P_rel_ortho);
    Vector3 F_rel_mod = u_fore_cur;
    Vector3 P_rel_mod = P_rel_ortho;
    Vector3 T_rel_mod = Vector3CrossProduct(P_rel_mod, F_rel_mod);
    return QuaternionFromBasisMapping(F_bind, T_bind, P_bind_ref, F_rel_mod, T_rel_mod, P_rel_mod);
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
                                  const M1911ReloadState *reload,
                                  float eff_slide_back, float dt) {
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
    Vector3 contact_offset_bind;
    Vector3 P_bind_ref;
    Vector3 socket_mod = { 0.0f, 0.0f, 0.0f };
    Vector3 wrist_target;
    Vector3 S;
    Vector3 pole;
    float r_couple_w = 0.0f;
    Vector3 P_want_reload_mod = { -0.76f, +0.34f, -0.55f };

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
        socket_mod = Vector3Transform(socket_gun, gunToModel);
        contact_offset_bind = palm_offset_bind;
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

        float r_mag_t     = reload ? reload->lhand_mag_blend   : 0.0f;
        float r_belt_t    = reload ? reload->lhand_belt_blend  : 0.0f;
        float r_slide_t   = reload ? reload->lhand_slide_blend : 0.0f;
        float r_transit_t = reload ? reload->lhand_transit_arc : 0.0f;

        Vector3 mag_contact_bind = Vector3Add(
            Vector3Add(Vector3Scale(F_bind, 0.064f), Vector3Scale(T_bind, 0.010f)),
            Vector3Scale(P_bind, 0.020f)
        );
        Vector3 slide_contact_bind = Vector3Add(
            Vector3Add(Vector3Scale(F_bind, 0.068f), Vector3Scale(T_bind, 0.014f)),
            Vector3Scale(P_bind, 0.022f)
        );
        contact_offset_bind = palm_offset_bind;
        if (r_mag_t > 0.001f) {
            contact_offset_bind = Vector3Lerp(contact_offset_bind, mag_contact_bind, r_mag_t);
        }
        if (r_slide_t > 0.001f) {
            contact_offset_bind = Vector3Lerp(contact_offset_bind, slide_contact_bind, r_slide_t);
        }

        Quaternion q_mag_extra = QuaternionIdentity();
        if (reload && (fabsf(reload->mag_rot_deg.x) > 0.01f ||
                       fabsf(reload->mag_rot_deg.y) > 0.01f ||
                       fabsf(reload->mag_rot_deg.z) > 0.01f)) {
            q_mag_extra = QuaternionFromEuler(
                reload->mag_rot_deg.x * DEG2RAD,
                reload->mag_rot_deg.y * DEG2RAD,
                reload->mag_rot_deg.z * DEG2RAD
            );
        }

        if (reload && reload->active_blend > 0.001f) {
            if (reload->mode == M1911_ACT_MAG_CHECK) {
                P_want_reload_mod = Vector3RotateByQuaternion(
                    Vector3Normalize((Vector3){ -0.18f, +0.30f, -0.94f }),
                    spine_accum_rot
                );
            } else if (r_slide_t > r_mag_t && r_slide_t > r_belt_t) {
                Vector3 p_sl_gun = Vector3Normalize((Vector3){ +0.62f, -0.76f, +0.18f });
                P_want_reload_mod = Vector3Normalize(TransformDirByMatrix(p_sl_gun, gunToModel));
            } else {
                Vector3 p_mag_gun = Vector3RotateByQuaternion(
                    Vector3Normalize((Vector3){ +0.86f, +0.26f, +0.44f }),
                    q_mag_extra
                );
                P_want_reload_mod = Vector3Normalize(TransformDirByMatrix(p_mag_gun, gunToModel));
            }
            r_couple_w = Clamp(fmaxf(r_mag_t, r_slide_t) * (1.0f - r_belt_t), 0.0f, 1.0f);
        }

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
            Vector3 mag_pivot = Vector3Add((Vector3){ 0.0f, -0.0243f, +0.0059f }, reload->mag_pos_add);
            Vector3 mag_rel_grip = is_mag_check
                ? (Vector3){ -0.004f, -0.014f, -0.010f }
                : (Vector3){ +0.002f, -0.024f, +0.002f };
            Vector3 mag_base_local = Vector3Add(mag_pivot, Vector3RotateByQuaternion(mag_rel_grip, q_mag_extra));
            socket_gun = Vector3Lerp(socket_gun, mag_base_local, r_mag_t);
        }
        if (r_slide_t > 0.001f) {
            Vector3 socket_sl = { -0.004f, +0.055f, -0.034f + eff_slide_back };
            socket_gun = Vector3Lerp(socket_gun, socket_sl, r_slide_t);
        }
        if (r_transit_t > 0.001f) {
            socket_gun.x -= 0.034f * r_transit_t;
            socket_gun.z += 0.012f * r_transit_t;
        }
        {
            static Vector3 sm_l_socket_gun = { 0.0f, 0.0f, 0.0f };
            static bool sm_l_socket_inited = false;
            bool action_active = ((reload && reload->active_blend > 0.001f) || (inspect && inspect->active_blend > 0.001f));
            if (!sm_l_socket_inited || !action_active || dt <= 0.0f) {
                sm_l_socket_gun = socket_gun;
                sm_l_socket_inited = true;
            } else {
                float alpha = 1.0f - expf(-30.0f * dt);
                sm_l_socket_gun = Vector3Lerp(sm_l_socket_gun, socket_gun, Clamp(alpha, 0.0f, 1.0f));
                socket_gun = sm_l_socket_gun;
            }
        }
        socket_mod = Vector3Transform(socket_gun, gunToModel);
        Vector3 wrist_target_gun = Vector3Subtract(socket_mod, Vector3RotateByQuaternion(contact_offset_bind, q_wrist_delta));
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

    float suppress_swivel = fmaxf(inspect ? inspect->active_blend : 0.0f,
                                  reload  ? reload->active_blend  : 0.0f);
    Vector3 E, W;
    SolveTwoBoneArmPositions(S, wrist_target, L1, L2, pole, is_right, chest_center, spine_accum_rot, suppress_swivel, &E, &W);

    if (!is_right && reload && reload->active_blend > 0.001f && r_couple_w > 0.001f) {
        Vector3 u_fore_p1 = Vector3Normalize(Vector3Subtract(W, E));
        Quaternion q_w_p1 = ComputeStraightLeftWrist(F_bind, T_bind, P_bind_ref, u_fore_p1, P_want_reload_mod, q_wrist_delta);
        Quaternion q_w_blend = QuaternionSlerp(q_wrist_delta, q_w_p1, r_couple_w);
        Vector3 wrist_target_p2 = Vector3Subtract(socket_mod, Vector3RotateByQuaternion(contact_offset_bind, q_w_blend));
        wrist_target = Vector3Lerp(wrist_target, wrist_target_p2, r_couple_w);

        Vector3 reach_vec2 = Vector3Subtract(wrist_target, arm_posed_base);
        Vector3 reach_chest2 = Vector3RotateByQuaternion(reach_vec2, QuaternionInvert(spine_accum_rot));
        float elev2 = Clamp((reach_chest2.y - 0.02f) * 1.15f, -0.18f, 0.36f);
        float prot2 = Clamp((reach_chest2.z - 0.10f) * 1.25f,  0.00f, 0.42f);
        Quaternion q_clav_local2 = QuaternionMultiply(
            QuaternionFromAxisAngle((Vector3){0, 1, 0}, -prot2),
            QuaternionFromAxisAngle((Vector3){0, 0, 1}, +elev2)
        );
        Quaternion q_clav2 = QuaternionMultiply(spine_accum_rot, q_clav_local2);
        Vector3 clav_bind_offset2 = Vector3Subtract(arm_bind_rest, sh_bind_rest);
        S = Vector3Add(sh_bind, Vector3RotateByQuaternion(clav_bind_offset2, q_clav2));
        anim->keyframePoses[0][ch->sh].translation = sh_bind;
        anim->keyframePoses[0][ch->sh].rotation = QuaternionMultiply(q_clav2, sayoriModel.skeleton.bindPose[ch->sh].rotation);
        if (ch->sh_c >= 0) {
            anim->keyframePoses[0][ch->sh_c].translation = S;
            anim->keyframePoses[0][ch->sh_c].rotation = QuaternionMultiply(q_clav2, sayoriModel.skeleton.bindPose[ch->sh_c].rotation);
        }

        SolveTwoBoneArmPositions(S, wrist_target, L1, L2, pole, is_right, chest_center, spine_accum_rot, suppress_swivel, &E, &W);
    }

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
            Quaternion q_wrist_rel = ComputeStraightLeftWrist(F_bind, T_bind, P_bind_ref, u_fore_cur, P_want_reload_mod, q_wrist_delta);
            q_wrist_delta = QuaternionSlerp(q_wrist_delta, q_wrist_rel, Clamp(r_straight, 0.0f, 1.0f));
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
 * @brief Signed distance from point p to an axis-aligned bounding box [bmin, bmax].
 *
 * Negative inside the box, zero on the surface, positive outside.
 */
static float SignedDistAABB(Vector3 p, Vector3 bmin, Vector3 bmax) {
    Vector3 c = Vector3Scale(Vector3Add(bmin, bmax), 0.5f);
    Vector3 h = Vector3Scale(Vector3Subtract(bmax, bmin), 0.5f);
    Vector3 q = { fabsf(p.x - c.x) - h.x, fabsf(p.y - c.y) - h.y, fabsf(p.z - c.z) - h.z };
    float outside = Vector3Length((Vector3){ fmaxf(q.x, 0.0f), fmaxf(q.y, 0.0f), fmaxf(q.z, 0.0f) });
    float inside  = fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f);
    return outside + inside;
}

/**
 * @brief Signed distance from a gun-local point to the M1911 slide, grip, and magazine volumes.
 *
 * @param[in] p_gun          Query point in M1911 local space.
 * @param[in] eff_slide_back Current slide rearward travel in meters.
 * @param[in] reload         Optional reload state providing magazine offset, rotation, and visibility.
 * @return Minimum signed distance in meters.
 */
static float EvalM1911SignedDist(Vector3 p_gun, float eff_slide_back, const M1911ReloadState *reload) {
    float d_slide = SignedDistAABB(
        p_gun,
        (Vector3){ -0.0118f, +0.0238f, -0.1703f + eff_slide_back },
        (Vector3){ +0.0118f, +0.0610f, +0.0203f + eff_slide_back }
    );
    float d_grip = SignedDistAABB(
        p_gun,
        (Vector3){ -0.0158f, -0.0728f, -0.0300f },
        (Vector3){ +0.0158f, +0.0260f, +0.0360f }
    );
    float d_min = fminf(d_slide, d_grip);

    if (!reload || reload->mag_scale > 0.5f) {
        Vector3 mag_ctr = { 0.0f, -0.0243f, +0.0059f };
        Quaternion q_mag = QuaternionFromAxisAngle((Vector3){ 1.0f, 0.0f, 0.0f }, -12.4f * DEG2RAD);
        if (reload) {
            mag_ctr = Vector3Add(mag_ctr, reload->mag_pos_add);
            if (fabsf(reload->mag_rot_deg.x) > 0.01f ||
                fabsf(reload->mag_rot_deg.y) > 0.01f ||
                fabsf(reload->mag_rot_deg.z) > 0.01f) {
                Quaternion q_ex = QuaternionFromEuler(
                    reload->mag_rot_deg.x * DEG2RAD,
                    reload->mag_rot_deg.y * DEG2RAD,
                    reload->mag_rot_deg.z * DEG2RAD
                );
                q_mag = QuaternionMultiply(q_ex, q_mag);
            }
        }
        Vector3 p_mag = Vector3RotateByQuaternion(Vector3Subtract(p_gun, mag_ctr), QuaternionInvert(q_mag));
        float d_mag = SignedDistAABB(
            p_mag,
            (Vector3){ -0.0078f, -0.0518f, -0.0170f },
            (Vector3){ +0.0078f, +0.0518f, +0.0170f }
        );
        d_min = fminf(d_min, d_mag);
    }
    return d_min;
}

/**
 * @brief Evaluates minimum signed clearance of a finger chain's distal phalanges to the M1911.
 */
static float EvalFingerClearanceToGun(const ModelAnimation *anim, const Model *sayori,
                                      int wrist_b, const int chain[3],
                                      Quaternion q0, Quaternion q1, Quaternion q2,
                                      Matrix modelToGun, float eff_slide_back,
                                      const M1911ReloadState *reload) {
    const Transform *poses = anim->keyframePoses[0];
    const Transform *bind = sayori->skeleton.bindPose;

    Vector3 wrist_pos = poses[wrist_b].translation;
    Quaternion q_w_delta = QuaternionMultiply(poses[wrist_b].rotation, QuaternionInvert(bind[wrist_b].rotation));

    Vector3 off0 = Vector3Subtract(bind[chain[0]].translation, bind[wrist_b].translation);
    Vector3 p0 = Vector3Add(wrist_pos, Vector3RotateByQuaternion(off0, q_w_delta));
    Quaternion r0 = QuaternionMultiply(QuaternionMultiply(q_w_delta, bind[chain[0]].rotation), q0);

    Quaternion q_p0_delta = QuaternionMultiply(r0, QuaternionInvert(bind[chain[0]].rotation));
    Vector3 off1 = Vector3Subtract(bind[chain[1]].translation, bind[chain[0]].translation);
    Vector3 p1 = Vector3Add(p0, Vector3RotateByQuaternion(off1, q_p0_delta));
    Quaternion r1 = QuaternionMultiply(QuaternionMultiply(q_p0_delta, bind[chain[1]].rotation), q1);

    Quaternion q_p1_delta = QuaternionMultiply(r1, QuaternionInvert(bind[chain[1]].rotation));
    Vector3 off2 = Vector3Subtract(bind[chain[2]].translation, bind[chain[1]].translation);
    Vector3 p2 = Vector3Add(p1, Vector3RotateByQuaternion(off2, q_p1_delta));
    Quaternion r2 = QuaternionMultiply(QuaternionMultiply(q_p1_delta, bind[chain[2]].rotation), q2);

    Quaternion q_p2_delta = QuaternionMultiply(r2, QuaternionInvert(bind[chain[2]].rotation));
    Vector3 seg2 = Vector3Subtract(p2, p1);
    Vector3 tip = Vector3Add(p2, Vector3RotateByQuaternion(Vector3Scale(off2, 0.72f), q_p2_delta));
    Vector3 mid12 = Vector3Lerp(p1, p2, 0.5f);
    (void)seg2;

    float d1 = EvalM1911SignedDist(Vector3Transform(p1, modelToGun), eff_slide_back, reload);
    float dm = EvalM1911SignedDist(Vector3Transform(mid12, modelToGun), eff_slide_back, reload);
    float d2 = EvalM1911SignedDist(Vector3Transform(p2, modelToGun), eff_slide_back, reload);
    float dt = EvalM1911SignedDist(Vector3Transform(tip, modelToGun), eff_slide_back, reload);
    return fminf(fminf(d1, dm), fminf(d2, dt));
}

/**
 * @brief Poses a finger chain using Curl-to-OBB contact bisection to prevent clipping.
 *
 * Closes each finger from q_open toward q_target and stops flush at finger_radius
 * outside the slide, grip, and magazine surfaces via 5-step binary search.
 */
static void ApplyFingerChainWithContact(ModelAnimation *anim, const Model *sayori,
                                        int wrist_b, const int chain[3],
                                        Quaternion q_open0, Quaternion q_open1, Quaternion q_open2,
                                        Quaternion q_target0, Quaternion q_target1, Quaternion q_target2,
                                        Matrix modelToGun, float eff_slide_back,
                                        const M1911ReloadState *reload, float finger_radius) {
    if (!anim || !anim->keyframePoses || !anim->keyframePoses[0]) return;
    if (chain[0] < 0 || chain[1] < 0 || chain[2] < 0 || wrist_b < 0) return;

    float d_closed = EvalFingerClearanceToGun(anim, sayori, wrist_b, chain,
                                              q_target0, q_target1, q_target2,
                                              modelToGun, eff_slide_back, reload);
    if (d_closed >= finger_radius) {
        ApplyFingerChain(anim, sayori, wrist_b, chain, q_target0, q_target1, q_target2);
        return;
    }

    float d_open = EvalFingerClearanceToGun(anim, sayori, wrist_b, chain,
                                            q_open0, q_open1, q_open2,
                                            modelToGun, eff_slide_back, reload);
    if (d_open < finger_radius) {
        ApplyFingerChain(anim, sayori, wrist_b, chain, q_open0, q_open1, q_open2);
        return;
    }

    float lo = 0.0f;
    float hi = 1.0f;
    for (int it = 0; it < 5; it++) {
        float mid = 0.5f * (lo + hi);
        Quaternion q0 = QuaternionSlerp(q_open0, q_target0, mid);
        Quaternion q1 = QuaternionSlerp(q_open1, q_target1, mid);
        Quaternion q2 = QuaternionSlerp(q_open2, q_target2, mid);
        float d_mid = EvalFingerClearanceToGun(anim, sayori, wrist_b, chain,
                                               q0, q1, q2,
                                               modelToGun, eff_slide_back, reload);
        if (d_mid >= finger_radius) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    ApplyFingerChain(anim, sayori, wrist_b, chain,
                     QuaternionSlerp(q_open0, q_target0, lo),
                     QuaternionSlerp(q_open1, q_target1, lo),
                     QuaternionSlerp(q_open2, q_target2, lo));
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
                                const SayoriGripDynamics *grip,
                                Matrix gunToModel, float eff_slide_back) {
    if (cur_wp != 1) return;

    float insp_blend = inspect ? inspect->active_blend   : 0.0f;
    float drop_t     = inspect ? inspect->hand_drop_t    : 0.0f;
    float reach_t    = inspect ? inspect->press_reach_t  : 0.0f;
    float pull_t     = inspect ? inspect->press_pull_t   : 0.0f;
    float safety_t   = inspect ? inspect->safety_check_t : 0.0f;

    float rel_blend  = reload ? reload->active_blend     : 0.0f;
    float r_pinch_t  = reload ? reload->lhand_pinch_t    : 0.0f;
    float r_open_t   = reload ? reload->lhand_open_t     : 0.0f;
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

    Quaternion q_idx_open0  = QuaternionMultiply(q_idx_aim_l,  QuaternionFromAxisAngle((Vector3){1, 0, 0}, -12.0f * DEG2RAD));
    Quaternion q_idx_open1  = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -14.0f * DEG2RAD);
    Quaternion q_idx_open2  = QuaternionFromAxisAngle((Vector3){1, 0, 0},  +8.0f * DEG2RAD);
    Quaternion q_mid_open0  = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -14.0f * DEG2RAD);
    Quaternion q_mid_open1  = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -16.0f * DEG2RAD);
    Quaternion q_mid_open2  = QuaternionFromAxisAngle((Vector3){1, 0, 0},  +8.0f * DEG2RAD);
    Quaternion q_ring_open0 = QuaternionMultiply(q_ring_aim_l, QuaternionFromAxisAngle((Vector3){1, 0, 0}, -16.0f * DEG2RAD));
    Quaternion q_ring_open1 = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -18.0f * DEG2RAD);
    Quaternion q_ring_open2 = QuaternionFromAxisAngle((Vector3){1, 0, 0},  +9.0f * DEG2RAD);
    Quaternion q_lit_open0  = QuaternionMultiply(q_lit_aim_l,  QuaternionFromAxisAngle((Vector3){1, 0, 0}, -18.0f * DEG2RAD));
    Quaternion q_lit_open1  = QuaternionFromAxisAngle((Vector3){1, 0, 0}, -20.0f * DEG2RAD);
    Quaternion q_lit_open2  = QuaternionFromAxisAngle((Vector3){1, 0, 0}, +10.0f * DEG2RAD);
    Quaternion q_th_open0   = QuaternionMultiply(QuaternionFromAxisAngle((Vector3){1, 0, 0},  -6.0f * DEG2RAD),
                                                 QuaternionFromAxisAngle((Vector3){0, 0, 1},  +6.0f * DEG2RAD));
    Quaternion q_th_open1   = QuaternionFromAxisAngle((Vector3){0, 0, 1},  +6.0f * DEG2RAD);
    Quaternion q_th_open2   = QuaternionFromAxisAngle((Vector3){0, 0, 1},  +6.0f * DEG2RAD);

    if (r_open_t > 0.01f) {
        float ow = Clamp(r_open_t * 0.78f, 0.0f, 1.0f);
        q_idx_wrap0  = QuaternionSlerp(q_idx_wrap0,  q_idx_open0,  ow);
        q_idx_wrap1  = QuaternionSlerp(q_idx_wrap1,  q_idx_open1,  ow);
        q_idx_wrap2  = QuaternionSlerp(q_idx_wrap2,  q_idx_open2,  ow);
        q_mid_wrap0  = QuaternionSlerp(q_mid_wrap0,  q_mid_open0,  ow);
        q_mid_wrap1  = QuaternionSlerp(q_mid_wrap1,  q_mid_open1,  ow);
        q_mid_wrap2  = QuaternionSlerp(q_mid_wrap2,  q_mid_open2,  ow);
        q_ring_wrap0 = QuaternionSlerp(q_ring_wrap0, q_ring_open0, ow);
        q_ring_wrap1 = QuaternionSlerp(q_ring_wrap1, q_ring_open1, ow);
        q_ring_wrap2 = QuaternionSlerp(q_ring_wrap2, q_ring_open2, ow);
        q_lit_wrap0  = QuaternionSlerp(q_lit_wrap0,  q_lit_open0,  ow);
        q_lit_wrap1  = QuaternionSlerp(q_lit_wrap1,  q_lit_open1,  ow);
        q_lit_wrap2  = QuaternionSlerp(q_lit_wrap2,  q_lit_open2,  ow);
        q_th_wrap0   = QuaternionSlerp(q_th_wrap0,   q_th_open0,   ow);
        q_th_wrap1   = QuaternionSlerp(q_th_wrap1,   q_th_open1,   ow);
        q_th_wrap2   = QuaternionSlerp(q_th_wrap2,   q_th_open2,   ow);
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
    } else if (rel_blend > 0.02f || insp_blend > 0.02f) {
        Matrix modelToGun = MatrixInvertRigid(gunToModel);
        const float f_rad = 0.0042f;
        const float t_rad = 0.0048f;
        ApplyFingerChainWithContact(anim, &sayoriModel, wrist_l, f_l->index,
                                    q_idx_open0, q_idx_open1, q_idx_open2,
                                    q_idx_wrap0, q_idx_wrap1, q_idx_wrap2,
                                    modelToGun, eff_slide_back, reload, f_rad);
        ApplyFingerChainWithContact(anim, &sayoriModel, wrist_l, f_l->middle,
                                    q_mid_open0, q_mid_open1, q_mid_open2,
                                    q_mid_wrap0, q_mid_wrap1, q_mid_wrap2,
                                    modelToGun, eff_slide_back, reload, f_rad);
        ApplyFingerChainWithContact(anim, &sayoriModel, wrist_l, f_l->ring,
                                    q_ring_open0, q_ring_open1, q_ring_open2,
                                    q_ring_wrap0, q_ring_wrap1, q_ring_wrap2,
                                    modelToGun, eff_slide_back, reload, f_rad);
        ApplyFingerChainWithContact(anim, &sayoriModel, wrist_l, f_l->little,
                                    q_lit_open0, q_lit_open1, q_lit_open2,
                                    q_lit_wrap0, q_lit_wrap1, q_lit_wrap2,
                                    modelToGun, eff_slide_back, reload, f_rad);
        ApplyFingerChainWithContact(anim, &sayoriModel, wrist_l, f_l->thumb,
                                    q_th_open0, q_th_open1, q_th_open2,
                                    q_th_wrap0, q_th_wrap1, q_th_wrap2,
                                    modelToGun, eff_slide_back, reload, t_rad);
    } else {
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->index,  q_idx_wrap0,  q_idx_wrap1,  q_idx_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->middle, q_mid_wrap0,  q_mid_wrap1,  q_mid_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->ring,   q_ring_wrap0, q_ring_wrap1, q_ring_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->little, q_lit_wrap0,  q_lit_wrap1,  q_lit_wrap2);
        ApplyFingerChain(anim, &sayoriModel, wrist_l, f_l->thumb,  q_th_wrap0,   q_th_wrap1,   q_th_wrap2);
    }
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
