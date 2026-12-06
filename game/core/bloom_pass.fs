#version 330

/**
 * @brief Quarter-resolution separable Gaussian bloom pass.
 *
 * u_mode:
 *   0 = soft-knee bright extraction + 4-tap bilinear downsample (ignoring sky alpha < 0.05)
 *   1 = horizontal 5-tap bilinear Gaussian blur
 *   2 = vertical 5-tap bilinear Gaussian blur
 * u_texel_size: 1.0 / input_texture_resolution.
 */

in vec2 fragTexCoord;
in vec4 fragColor;

uniform sampler2D texture0;
uniform int u_mode;
uniform vec2 u_texel_size;

out vec4 finalColor;

vec3 ExtractBright(vec4 s)
{
    if (s.a < 0.05) return vec3(0.0);
    vec3 col = max(s.rgb, vec3(0.0));
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    const float threshold = 0.88;
    const float knee = 0.35;
    float soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-5);
    float contrib = max(lum - threshold, soft) / max(lum, 1e-4);
    return col * clamp(contrib, 0.0, 2.5);
}

void main()
{
    if (u_mode == 0)
    {
        vec2 off = u_texel_size * 1.0;
        vec3 s0 = ExtractBright(texture(texture0, clamp(fragTexCoord + vec2(-off.x, -off.y), vec2(0.001), vec2(0.999))));
        vec3 s1 = ExtractBright(texture(texture0, clamp(fragTexCoord + vec2( off.x, -off.y), vec2(0.001), vec2(0.999))));
        vec3 s2 = ExtractBright(texture(texture0, clamp(fragTexCoord + vec2(-off.x,  off.y), vec2(0.001), vec2(0.999))));
        vec3 s3 = ExtractBright(texture(texture0, clamp(fragTexCoord + vec2( off.x,  off.y), vec2(0.001), vec2(0.999))));
        finalColor = vec4((s0 + s1 + s2 + s3) * 0.25, 1.0);
        return;
    }

    vec2 dir = (u_mode == 1) ? vec2(u_texel_size.x, 0.0) : vec2(0.0, u_texel_size.y);
    vec3 sum = texture(texture0, fragTexCoord).rgb * 0.22702703;
    sum += texture(texture0, clamp(fragTexCoord + dir * 1.38461538, vec2(0.001), vec2(0.999))).rgb * 0.31621622;
    sum += texture(texture0, clamp(fragTexCoord - dir * 1.38461538, vec2(0.001), vec2(0.999))).rgb * 0.31621622;
    sum += texture(texture0, clamp(fragTexCoord + dir * 3.23076923, vec2(0.001), vec2(0.999))).rgb * 0.07027027;
    sum += texture(texture0, clamp(fragTexCoord - dir * 3.23076923, vec2(0.001), vec2(0.999))).rgb * 0.07027027;

    finalColor = vec4(sum, 1.0);
}
