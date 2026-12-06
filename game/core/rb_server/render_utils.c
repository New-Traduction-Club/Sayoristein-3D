/**
 * @brief Offscreen FBO builders, procedural textures, texture loading, and frustum culling.
 */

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
