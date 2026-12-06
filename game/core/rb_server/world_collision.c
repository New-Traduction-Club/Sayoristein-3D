/**
 * @brief Voxel map lookup, spatial WorldGrid, terrain/stair sampling, and wall resolution.
 */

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
