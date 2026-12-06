/**
 * @brief Projectile spawning and arena wave progression.
 */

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
