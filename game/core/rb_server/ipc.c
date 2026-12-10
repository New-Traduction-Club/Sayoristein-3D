/**
 * @brief Stdin input thread, stdout event channel, and raylib stderr log sink.
 */

static volatile int g_server_should_exit = 0;

/**
 * @brief Sends a discrete game event to the host over stdout.
 *
 * Wire format: 3 x int32 (msg_type=1, event_id, event_value), flushed
 * immediately.
 * @param[in] event_id    Event code, see the "Event ids" table in the
 *                        file header.
 * @param[in] event_value Meaning depends on event_id.
 * @note Intersperses with frame data on stdout; the host dispatches on
 *       msg_type. Sets g_server_should_exit on broken pipe.
 */
void SendEvent(int event_id, int event_value) {
  int msg_type = 1;
  if (fwrite(&msg_type, sizeof(int), 1, stdout) != 1 ||
      fwrite(&event_id, sizeof(int), 1, stdout) != 1 ||
      fwrite(&event_value, sizeof(int), 1, stdout) != 1 ||
      fflush(stdout) != 0) {
    g_server_should_exit = 1;
  }
}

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
 * @note Sets g_server_should_exit on EOF or short read so the main
 *       thread exits cleanly, falling back to _exit(0) after 150ms
 *       if the main thread is blocked on stdout or the GL driver.
 */
void *input_listener(void *arg) {
  InputPacket packet;
  while (!g_server_should_exit) {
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
      g_server_should_exit = 1;
      usleep(150000);
      _exit(0);
    }
  }
  return NULL;
}
