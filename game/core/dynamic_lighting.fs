#version 330

in vec3 fragPosition;
in vec2 fragTexCoord;
in vec4 fragColor;
in vec3 fragNormal;

uniform sampler2D texture0;
uniform vec4 colDiffuse;

uniform vec3 u_view_pos;

uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;
uniform vec3 u_ambient_color;
uniform vec3 u_ground_ambient;

uniform int u_use_flat_normals;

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
uniform float u_rain_intensity;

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

    float normalBias = mix(0.115, 0.022, NdotL);
    vec4 lightSpacePos = u_light_vp * vec4(worldPos + N * normalBias, 1.0);
    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;
    projCoords = projCoords * 0.5 + 0.5;

    if (projCoords.z >= 1.0 || projCoords.x <= 0.0 || projCoords.x >= 1.0 || projCoords.y <= 0.0 || projCoords.y >= 1.0)
        return 1.0;

    vec2 edgeDist = abs(projCoords.xy - vec2(0.5)) * 2.0;
    float edgeFade = smoothstep(0.84, 0.99, max(edgeDist.x, edgeDist.y));
    float grazing = 1.0 - NdotL;
    float depthBias = (u_soft_shadows != 0)
        ? max(0.0055 * grazing * sqrt(grazing), 0.0006)
        : max(0.0022 * grazing, 0.00045);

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

    vec3 N;
    if (u_use_flat_normals != 0)
    {
        vec3 dX = dFdx(fragPosition);
        vec3 dY = dFdy(fragPosition);
        vec3 crossVal = cross(dX, dY);
        float cLen = length(crossVal);
        N = (cLen > 1e-7) ? (crossVal / cLen) : normalize(fragNormal);
        if (dot(N, fragNormal) < 0.0) N = -N;
    }
    else
    {
        N = normalize(fragNormal);
    }

    vec3 toView = u_view_pos - fragPosition;
    float distV = length(toView);
    vec3 V = (distV > 1e-4) ? (toView / distV) : vec3(0.0, 1.0, 0.0);

    float wetMask = smoothstep(0.55, 0.90, N.y) * clamp(u_rain_intensity, 0.0, 1.0);
    vec3 albedo = baseColor.rgb * mix(1.0, 0.74, wetMask);

    vec3 L_sun = normalize(u_sun_dir);
    float NdotL_sun = max(dot(N, L_sun), 0.0);

    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 hemiAmbient = mix(u_ground_ambient, u_ambient_color, hemi);
    float backBounce = max(dot(N, -L_sun), 0.0) * 0.06;

    float spec_sun = 0.0;
    float specStr = max((u_use_flat_normals == 0) ? 0.25 : 0.0, wetMask * 0.55);
    if (specStr > 0.001 && NdotL_sun > 0.0)
    {
        vec3 H_sun = normalize(L_sun + V);
        float specPow = mix(32.0, 96.0, wetMask);
        spec_sun = pow(max(dot(N, H_sun), 0.0), specPow) * NdotL_sun * specStr;
    }

    float sunShadow = SampleSunShadow(fragPosition, N, L_sun);

    vec3 totalDiffuse = hemiAmbient + u_sun_color * (NdotL_sun * sunShadow + backBounce);
    vec3 totalSpec = u_sun_color * (spec_sun * sunShadow);

    if (wetMask > 0.01)
    {
        float NdotV = clamp(dot(N, V), 0.0, 1.0);
        float wetFresnel = pow(1.0 - NdotV, 4.0) * wetMask;
        totalSpec += mix(u_ambient_color, u_fog_color, 0.5) * wetFresnel * 0.45;
    }

    if (u_flashlight_active != 0)
    {
        vec3 toLight = u_flashlight_pos - fragPosition;
        float dist = length(toLight);
        if (dist > 1e-4)
        {
            vec3 L_spot = toLight / dist;
            float cosTheta = dot(-L_spot, normalize(u_flashlight_dir));

            float innerCos = 0.970;
            float outerCos = 0.898;
            float spotIntensity = clamp((cosTheta - outerCos) / (innerCos - outerCos), 0.0, 1.0);
            spotIntensity = spotIntensity * spotIntensity * (3.0 - 2.0 * spotIntensity);

            if (spotIntensity > 0.0)
            {
                float attenuation = 1.0 / (1.0 + 0.075 * dist + 0.022 * dist * dist);
                float NdotL_spot = max(dot(N, L_spot), 0.0);

                float spotSpecStr = max((u_use_flat_normals == 0) ? 0.40 : 0.0, wetMask * 0.70);
                float spec_spot = 0.0;
                if (spotSpecStr > 0.001 && NdotL_spot > 0.0)
                {
                    vec3 H_spot = normalize(L_spot + V);
                    spec_spot = pow(max(dot(N, H_spot), 0.0), mix(24.0, 72.0, wetMask)) * NdotL_spot * spotSpecStr;
                }

                float spotFactor = attenuation * spotIntensity;
                totalDiffuse += u_flashlight_color * NdotL_spot * spotFactor;
                totalSpec += u_flashlight_color * spec_spot * spotFactor;
            }
        }
    }

    if (u_muzzle_flash_intensity > 0.001)
    {
        vec3 toMuzzle = u_muzzle_flash_pos - fragPosition;
        float distM = length(toMuzzle);
        if (distM < 18.0)
        {
            vec3 L_muzzle = toMuzzle / max(distM, 1e-4);
            float NdotL_muzzle = max(dot(N, L_muzzle), 0.0);
            float attenMuzzle = 1.0 / (1.0 + 0.50 * distM + 0.16 * distM * distM);

            float muzSpecStr = max((u_use_flat_normals == 0) ? 0.85 : 0.0, wetMask * 0.90);
            float spec_muzzle = 0.0;
            if (muzSpecStr > 0.001 && NdotL_muzzle > 0.0)
            {
                vec3 H_muzzle = normalize(L_muzzle + V);
                spec_muzzle = pow(max(dot(N, H_muzzle), 0.0), 48.0) * NdotL_muzzle * muzSpecStr;
            }

            float muzFactor = attenMuzzle * u_muzzle_flash_intensity;
            totalDiffuse += u_muzzle_flash_color * (NdotL_muzzle * 1.45) * muzFactor;
            totalSpec += u_muzzle_flash_color * spec_muzzle * muzFactor;
        }
    }

    vec3 finalRgb = albedo * totalDiffuse + totalSpec;

    if (u_fog_density > 0.0001)
    {
        float fogStart = mix(16.0, 9.0, clamp(u_rain_intensity, 0.0, 1.0));
        float fogDist = max(distV - fogStart, 0.0);
        if (fogDist > 0.0)
        {
            float effDensity = u_fog_density * (1.0 + clamp(u_rain_intensity, 0.0, 1.0) * 0.65);
            float heightFactor = exp(-max(fragPosition.y - u_view_pos.y + 4.0, 0.0) * 0.018);
            float fogAmt = 1.0 - exp(-pow(fogDist * effDensity, 1.25) * mix(0.65, 1.0, heightFactor));
            fogAmt = clamp(fogAmt, 0.0, 0.88);
            float sunScatter = pow(max(dot(-V, L_sun), 0.0), 6.0);
            vec3 fogCol = mix(u_fog_color, u_fog_sun_color, sunScatter * 0.50);
            finalRgb = mix(finalRgb, fogCol, fogAmt);
        }
    }

    finalColor = vec4(finalRgb, baseColor.a);
}
