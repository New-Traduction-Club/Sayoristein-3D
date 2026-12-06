#version 330

in vec3 fragPosition;
in vec2 fragTexCoord;
in vec4 fragColor;
in vec3 fragNormal;

uniform sampler2D texture0;
uniform vec4 colDiffuse;

uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient_color;
uniform vec3 u_ground_ambient;
uniform vec3 u_view_pos;
uniform float u_rim_power;
uniform vec3 u_rim_color;
uniform float u_metal_gloss;

uniform int u_flashlight_active;
uniform vec3 u_flashlight_pos;
uniform vec3 u_flashlight_dir;
uniform vec3 u_flashlight_color;

uniform float u_muzzle_flash_intensity;
uniform vec3 u_muzzle_flash_pos;
uniform vec3 u_muzzle_flash_color;

uniform vec3 u_fog_color;
uniform vec3 u_fog_sun_color;
uniform float u_fog_density;

uniform sampler2D u_shadow_map;
uniform mat4 u_light_vp;
uniform int u_shadows_enabled;
uniform int u_soft_shadows;
uniform float u_shadow_texel_size;

out vec4 finalColor;

float SampleSunShadow(vec3 worldPos, vec3 N, vec3 L)
{
    if (u_shadows_enabled == 0) return 1.0;

    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    if (NdotL <= 0.001) return 0.0;

    float normalBias = mix(0.095, 0.020, NdotL);
    vec4 lightSpacePos = u_light_vp * vec4(worldPos + N * normalBias, 1.0);
    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;
    projCoords = projCoords * 0.5 + 0.5;

    if (projCoords.z >= 1.0 || projCoords.x <= 0.0 || projCoords.x >= 1.0 || projCoords.y <= 0.0 || projCoords.y >= 1.0)
        return 1.0;

    vec2 edgeDist = abs(projCoords.xy - vec2(0.5)) * 2.0;
    float edgeFade = smoothstep(0.84, 0.99, max(edgeDist.x, edgeDist.y));
    float grazing = 1.0 - NdotL;
    float depthBias = (u_soft_shadows != 0)
        ? max(0.0050 * grazing * sqrt(grazing), 0.00055)
        : max(0.0020 * grazing, 0.00045);

    float shadow = 0.0;
    if (u_soft_shadows != 0)
    {
        float angle = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
        float s = sin(angle);
        float c = cos(angle);
        mat2 rot = mat2(c, -s, s, c);
        float spread = u_shadow_texel_size * mix(0.65, 1.35, smoothstep(0.06, 0.45, NdotL));

        const vec2 poisson4[4] = vec2[4](
            vec2(-0.62,  0.35),
            vec2( 0.54,  0.58),
            vec2(-0.38, -0.71),
            vec2( 0.72, -0.30)
        );
        for (int i = 0; i < 4; i++)
        {
            vec2 off = (rot * poisson4[i]) * spread;
            float d = texture(u_shadow_map, projCoords.xy + off).r;
            shadow += (projCoords.z - depthBias > d) ? 0.0 : 1.0;
        }
        shadow *= 0.25;
    }
    else
    {
        float d = texture(u_shadow_map, projCoords.xy).r;
        shadow = (projCoords.z - depthBias > d) ? 0.0 : 1.0;
    }

    return mix(shadow, 1.0, edgeFade);
}

void main()
{
    vec4 texelColor = texture(texture0, fragTexCoord);
    vec4 baseColor = texelColor * colDiffuse * fragColor;

    if (baseColor.a < 0.1) discard;

    vec3 N = normalize(fragNormal);
    if (u_rim_power <= 0.01)
    {
        vec3 dX = dFdx(fragPosition);
        vec3 dY = dFdy(fragPosition);
        vec3 crossVal = cross(dX, dY);
        float len = length(crossVal);
        if (len > 1e-7)
        {
            N = crossVal / len;
            if (dot(N, fragNormal) < 0.0) N = -N;
        }
    }

    vec3 L = normalize(u_light_dir);
    vec3 toView = u_view_pos - fragPosition;
    float distV = length(toView);
    vec3 V = (distV > 1e-4) ? (toView / distV) : vec3(0.0, 1.0, 0.0);
    vec3 toH = L + V;
    float distH = length(toH);
    vec3 H = (distH > 1e-4) ? (toH / distH) : L;

    float NdotL = dot(N, L);
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float lightCutoff = 0.0;
    float falloff = 0.06;
    float sunShadow = SampleSunShadow(fragPosition, N, L);
    float lightMask = smoothstep(lightCutoff, lightCutoff + falloff, NdotL) * sunShadow;

    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 hemiAmb = mix(u_ground_ambient, u_ambient_color, hemi);
    vec3 shadowColor = baseColor.rgb * hemiAmb;
    vec3 litColor = baseColor.rgb * u_light_color;
    vec3 diffuse = mix(shadowColor, litColor, lightMask);

    float maxC = max(max(baseColor.r, baseColor.g), baseColor.b);
    float minC = min(min(baseColor.r, baseColor.g), baseColor.b);
    float sat = maxC - minC;
    float metalMask = (u_metal_gloss > 1.0)
        ? clamp(u_metal_gloss - 1.0, 0.0, 1.0)
        : (clamp(u_metal_gloss, 0.0, 1.0) * (1.0 - smoothstep(0.08, 0.22, sat)));

    vec3 specular = vec3(0.0);
    if (u_rim_power > 0.01)
    {
        float NdotH = clamp(dot(N, H), 0.0, 1.0);
        float spec = pow(NdotH, 64.0);
        float specMask = smoothstep(0.20, 0.20 + falloff, spec) * lightMask;
        specular = u_light_color * specMask * mix(0.45, 0.85, metalMask);

        if (metalMask > 0.01)
        {
            float metalSpec = pow(NdotH, 96.0) * max(NdotL, 0.0) * sunShadow;
            vec3 R = reflect(-V, N);
            vec3 envRefl = mix(u_ground_ambient * 0.90, u_ambient_color * 1.45, smoothstep(-0.25, 0.65, R.y));
            float sunRefl = pow(max(dot(R, L), 0.0), 28.0) * 0.45 * sunShadow;
            envRefl += u_light_color * sunRefl;
            float fresnelM = 0.14 + 0.86 * pow(1.0 - NdotV, 3.2);
            specular += mix(vec3(1.0), baseColor.rgb + vec3(0.18), 0.45) * (metalSpec * 0.55 + envRefl * fresnelM * 0.42) * metalMask;
        }
    }

    vec3 rimLight = vec3(0.0);
    if (u_rim_power > 0.01)
    {
        float rimExp = 1.0 / max(u_rim_power, 0.05);
        float fresnel = pow(1.0 - NdotV, rimExp);
        float fresnelLit = fresnel * (max(NdotL, 0.0) * 0.5 + 0.5);
        float rimMask = smoothstep(0.15, 0.15 + falloff, fresnelLit);
        rimLight = u_rim_color * rimMask * 0.40;
    }

    vec3 dynamicExtra = vec3(0.0);
    if (u_flashlight_active != 0)
    {
        vec3 toLight = u_flashlight_pos - fragPosition;
        float dist = length(toLight);
        if (dist > 1e-4)
        {
            vec3 L_spot = toLight / dist;
            float cosTheta = dot(-L_spot, normalize(u_flashlight_dir));
            float spotIntensity = clamp((cosTheta - 0.898) / (0.970 - 0.898), 0.0, 1.0);
            spotIntensity = spotIntensity * spotIntensity * (3.0 - 2.0 * spotIntensity);

            float nearFill = smoothstep(1.2, 0.25, distV) * 0.16;
            float effSpot = max(spotIntensity, nearFill);

            if (effSpot > 0.001)
            {
                float atten = 1.0 / (1.0 + 0.10 * dist + 0.025 * dist * dist);
                float nlSpot = max(dot(N, L_spot) * 0.70 + 0.30, 0.0);
                vec3 H_spot = normalize(L_spot + V);
                float spSpot = pow(max(dot(N, H_spot), 0.0), mix(32.0, 72.0, metalMask)) * max(dot(N, L_spot), 0.0) * mix(0.25, 0.75, metalMask);
                dynamicExtra += (baseColor.rgb * nlSpot * 0.85 + vec3(spSpot)) * u_flashlight_color * atten * effSpot;
            }
        }
    }

    if (u_muzzle_flash_intensity > 0.001)
    {
        vec3 toMuzzle = u_muzzle_flash_pos - fragPosition;
        float distM = length(toMuzzle);
        if (distM < 12.0)
        {
            vec3 L_muz = toMuzzle / max(distM, 1e-4);
            float nlMuz = max(dot(N, L_muz) * 0.65 + 0.35, 0.0);
            float attenM = 1.0 / (1.0 + 1.65 * distM + 1.80 * distM * distM);
            vec3 H_muz = normalize(L_muz + V);
            float spMuz = pow(max(dot(N, H_muz), 0.0), mix(36.0, 80.0, metalMask)) * max(dot(N, L_muz), 0.0) * mix(0.35, 1.15, metalMask);
            dynamicExtra += (baseColor.rgb * nlMuz * 0.95 + vec3(spMuz)) * u_muzzle_flash_color * attenM * u_muzzle_flash_intensity;
        }
    }

    vec3 result = clamp(diffuse + specular + rimLight + dynamicExtra, 0.0, 2.5);

    if (u_fog_density > 0.0001 && distV > 16.0)
    {
        float fogDist = distV - 16.0;
        float fogAmt = 1.0 - exp(-pow(fogDist * u_fog_density, 1.25));
        fogAmt = clamp(fogAmt, 0.0, 0.88);
        float sunScatter = pow(max(dot(-V, L), 0.0), 6.0);
        vec3 fogCol = mix(u_fog_color, u_fog_sun_color, sunScatter * 0.50);
        result = mix(result, fogCol, fogAmt);
    }

    finalColor = vec4(result, baseColor.a);
}
