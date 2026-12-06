#version 330

/**
 * @brief Half-resolution screen-space ambient occlusion pass.
 *
 * texture0: raw SSAO texture (used in mode 1).
 * u_depth_tex: scene depth texture bound at slot 11.
 * u_mode:
 *   0 = 8-tap interleaved-gradient-rotated horizon SSAO (fades on close arms < 0.65m and > 48m)
 *   1 = 5-tap depth-aware bilateral blur preserving geometric corners
 * u_texel_size: 1.0 / half_res_size.
 */

in vec2 fragTexCoord;
in vec4 fragColor;

uniform sampler2D texture0;
uniform sampler2D u_depth_tex;
uniform int u_mode;
uniform vec2 u_texel_size;
uniform float u_near;
uniform float u_far;
uniform float u_tan_half_fov;
uniform float u_aspect;

out vec4 finalColor;

float LinearizeDepth(float d)
{
    float z = d * 2.0 - 1.0;
    return (2.0 * u_near * u_far) / (u_far + u_near - z * (u_far - u_near));
}

vec3 ReconstructViewPos(vec2 uv, float linZ)
{
    vec2 ndc = uv * 2.0 - 1.0;
    return vec3(ndc.x * u_aspect * u_tan_half_fov * linZ,
                ndc.y * u_tan_half_fov * linZ,
                -linZ);
}

void main()
{
    float d0 = texture(u_depth_tex, fragTexCoord).r;
    if (d0 >= 0.9999)
    {
        finalColor = vec4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    float linZ = LinearizeDepth(d0);

    if (u_mode == 0)
    {
        if (linZ < 0.65 || linZ > 48.0)
        {
            finalColor = vec4(1.0, 1.0, 1.0, 1.0);
            return;
        }

        vec3 P = ReconstructViewPos(fragTexCoord, linZ);
        vec3 dX = dFdx(P);
        vec3 dY = dFdy(P);
        vec3 crossN = cross(dX, dY);
        float cLen = length(crossN);
        if (cLen < 1e-7)
        {
            finalColor = vec4(1.0, 1.0, 1.0, 1.0);
            return;
        }
        vec3 N = crossN / cLen;

        const float aoRadius = 0.52;
        float projR = (aoRadius / max(linZ * u_tan_half_fov, 0.05)) * 0.5;
        float screenR = clamp(projR, u_texel_size.y * 2.5, 0.055);
        vec2 radUV = vec2(screenR / max(u_aspect, 0.5), screenR);

        float angle = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
        float s = sin(angle);
        float c = cos(angle);
        mat2 rot = mat2(c, -s, s, c);

        const vec2 spiral8[8] = vec2[8](
            vec2( 0.25,  0.10),
            vec2(-0.18,  0.34),
            vec2(-0.42, -0.22),
            vec2( 0.30, -0.48),
            vec2( 0.64,  0.18),
            vec2(-0.35,  0.66),
            vec2(-0.78, -0.35),
            vec2( 0.55, -0.78)
        );

        float occ = 0.0;
        for (int i = 0; i < 8; i++)
        {
            vec2 uvS = clamp(fragTexCoord + (rot * spiral8[i]) * radUV, vec2(0.002), vec2(0.998));
            float dS = texture(u_depth_tex, uvS).r;
            if (dS >= 0.9999) continue;

            float zS = LinearizeDepth(dS);
            vec3 Ps = ReconstructViewPos(uvS, zS);
            vec3 diff = Ps - P;
            float dist = length(diff);
            if (dist < 0.015 || dist > aoRadius * 1.45) continue;

            float ndot = dot(N, diff / dist) - 0.10;
            if (ndot > 0.0)
            {
                float rangeW = smoothstep(aoRadius * 1.45, aoRadius * 0.15, dist);
                occ += ndot * rangeW;
            }
        }

        float nearFade = smoothstep(0.65, 1.15, linZ);
        float farFade  = smoothstep(48.0, 26.0, linZ);
        float ao = clamp(1.0 - (occ / 8.0) * 1.85 * nearFade * farFade, 0.28, 1.0);
        finalColor = vec4(ao, ao, ao, 1.0);
        return;
    }

    float centerAO = texture(texture0, fragTexCoord).r;
    float sumAO = centerAO * 0.36;
    float sumW  = 0.36;

    vec2 off = u_texel_size * 1.35;
    const vec2 dirs[4] = vec2[4](
        vec2( 1.0,  1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0, -1.0)
    );
    for (int i = 0; i < 4; i++)
    {
        vec2 uvN = clamp(fragTexCoord + dirs[i] * off, vec2(0.002), vec2(0.998));
        float dN = texture(u_depth_tex, uvN).r;
        float zN = LinearizeDepth(dN);
        float depthDiff = abs(zN - linZ) / max(linZ * 0.12, 0.12);
        float w = 0.16 * exp(-depthDiff * depthDiff);
        sumAO += texture(texture0, uvN).r * w;
        sumW  += w;
    }

    float finalAO = sumAO / max(sumW, 1e-4);
    finalColor = vec4(finalAO, finalAO, finalAO, 1.0);
}
