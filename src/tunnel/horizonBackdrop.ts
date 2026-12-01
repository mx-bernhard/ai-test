import * as THREE from 'three';

const VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldDir;

  void main() {
    // Sphere is centered on the camera with identity rotation, so local position
    // is the exact world-space view direction (+Y = true up, -Y = true down).
    vWorldDir = normalize(position);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform float uTime;
  uniform float uIntensity;

  varying vec3 vWorldDir;

  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  // Stylized 80s jagged vector mountain ridge profile around the 360-degree horizon
  float ridgeHeight(float az) {
    float h = 0.0;
    h += abs(sin(az * 3.0 + 0.4)) * 0.024;
    h += abs(sin(az * 7.0 - 1.1)) * 0.015;
    h += abs(cos(az * 13.0 + 2.3)) * 0.008;
    h += abs(sin(az * 23.0 - 0.7)) * 0.004;
    // Scenic valley directly beneath the retro sun at -Z (az ~ 0)
    float sunValley = 1.0 - 0.58 * exp(-az * az * 3.2);
    return h * sunValley;
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    float y = dir.y; // +1 = zenith (UP), 0 = horizon, -1 = nadir (DOWN)
    float az = atan(dir.x, -dir.z); // 0 along forward -Z

    // --- 1. UPPER HEMISPHERE: 80s Twilight Synthwave Sky (UP) ---
    vec3 zenithCol = vec3(0.007, 0.009, 0.028);
    vec3 midSkyCol = vec3(0.036, 0.014, 0.092);
    vec3 horizonSkyCol = vec3(0.165, 0.032, 0.145);

    float skyT = clamp(y, 0.0, 1.0);
    vec3 skyCol = mix(horizonSkyCol, midSkyCol, smoothstep(0.0, 0.22, skyT));
    skyCol = mix(skyCol, zenithCol, smoothstep(0.14, 0.68, skyT));

    // Crisp retro starfield strictly in the upper sky hemisphere (seamless 360° wrap)
    if (y > 0.03) {
      vec2 starUv = vec2((az / 6.2831853 + 0.5) * 144.0, asin(clamp(y, 0.0, 1.0)) * 28.0);
      vec2 cell = floor(starUv);
      vec2 f = fract(starUv) - 0.5;
      float rnd = hash21(cell);
      if (rnd > 0.965) {
        vec2 jitter = (vec2(hash21(cell + 17.3), hash21(cell + 41.7)) - 0.5) * 0.55;
        float d = length(f - jitter);
        float twinkle = 0.7 + 0.3 * sin(uTime * (1.8 + rnd * 4.0) + rnd * 50.0);
        float star = smoothstep(0.16, 0.01, d) * smoothstep(0.03, 0.22, y) * twinkle;
        vec3 starTint = mix(vec3(0.65, 0.85, 1.0), vec3(1.0, 0.75, 0.92), fract(rnd * 19.7));
        skyCol += starTint * star * 0.34;
      }
    }

    // --- 2. ICONIC SLICED 80s OUTRUN SUN (anchored above horizon at world -Z) ---
    vec3 sunDir = normalize(vec3(0.0, 0.135, -1.0));
    float sunAngle = acos(clamp(dot(dir, sunDir), -1.0, 1.0));
    float sunRadius = 0.145;

    // Soft atmospheric halo around the retro sun
    float sunHalo = exp(-sunAngle * 5.0) * smoothstep(-0.04, 0.06, y);
    skyCol += vec3(0.28, 0.07, 0.16) * sunHalo * (0.75 + uIntensity * 0.25);

    if (sunAngle < sunRadius && y > 0.0) {
      float sunV = clamp(y / (sunRadius * 1.85), 0.0, 1.0);
      // Classic horizontal scanline cutouts across the lower 62% of the sun
      float sliceFreq = 34.0;
      float sliceWave = fract(sunV * sliceFreq * 0.5 - uTime * 0.04);
      float cutThickness = smoothstep(0.68, 0.02, sunV) * 0.58;
      float sliceMask = smoothstep(cutThickness - 0.04, cutThickness + 0.04, sliceWave);
      float discEdge = smoothstep(sunRadius, sunRadius - 0.005, sunAngle);

      vec3 sunTop = vec3(0.95, 0.68, 0.24);
      vec3 sunMid = vec3(0.92, 0.24, 0.42);
      vec3 sunBot = vec3(0.62, 0.08, 0.46);
      vec3 sunCol = mix(sunBot, sunMid, smoothstep(0.0, 0.48, sunV));
      sunCol = mix(sunCol, sunTop, smoothstep(0.45, 0.95, sunV));

      skyCol = mix(skyCol, sunCol * 0.56, discEdge * sliceMask);
    }

    // --- 3. DISTANT 80s VECTOR RIDGE SILHOUETTE ON THE HORIZON ---
    float ridge = ridgeHeight(az);
    float inMountain = step(0.0, y) * (1.0 - smoothstep(ridge - 0.002, ridge + 0.002, y));
    float ridgeRim = step(0.0, y) * exp(-abs(y - ridge) * 340.0) * smoothstep(0.002, 0.012, ridge);

    vec3 mountainCol = vec3(0.020, 0.006, 0.042);
    vec3 rimCol = vec3(0.76, 0.17, 0.58) * 0.46;
    skyCol = mix(skyCol, mountainCol, inMountain);
    skyCol += rimCol * ridgeRim;

    // --- 4. LOWER HEMISPHERE: Vast, Smooth, Far-Away 80s Reflective Sea / Abyss (DOWN) ---
    // Smooth airbrushed atmospheric depth with zero near-field grid parallax,
    // evoking an immense calm dark ocean / chrome horizon kilometers below.
    float downT = clamp(-y, 0.0, 1.0);

    // Distant twilight haze near the horizon -> deep velvety 80s midnight teal-indigo -> obsidian nadir
    vec3 hazeFloorCol = vec3(0.115, 0.022, 0.115);
    vec3 deepSeaCol = vec3(0.016, 0.014, 0.046);
    vec3 abyssCol = vec3(0.003, 0.004, 0.012);

    vec3 groundCol = mix(hazeFloorCol, deepSeaCol, smoothstep(0.0, 0.16, downT));
    groundCol = mix(groundCol, abyssCol, smoothstep(0.12, 0.65, downT));

    // Subtle cool-cyan atmospheric band far below the horizon (classic 80s airbrush gradient)
    float distantSheen = exp(-abs(downT - 0.10) * 13.0) * 0.065;
    groundCol += vec3(0.08, 0.36, 0.52) * distantSheen;

    // Smooth, distant shimmering reflection column of the retro sun on the calm surface below
    if (y < 0.0) {
      // Widens gently with elevation angle below horizon like specular reflection on distant water
      float specWidth = 0.075 + downT * 0.28;
      float sunGlintAz = exp(-(az * az) / (2.0 * specWidth * specWidth));
      // Soft atmospheric attenuation as gaze drops straight down
      float glintFade = smoothstep(0.0, 0.018, downT) * exp(-downT * 4.2);
      // Ultra-soft slow atmospheric shimmer (no discrete near-field lines)
      float softWave = 0.86 + 0.14 * sin(downT * 58.0 - uTime * 1.1 + sin(az * 6.0) * 0.5);
      vec3 glintCol = mix(
        vec3(0.95, 0.42, 0.40), // warm sunset rose-amber near horizon
        vec3(0.55, 0.12, 0.48), // cooling to magenta farther down
        smoothstep(0.0, 0.35, downT)
      );
      groundCol += glintCol * sunGlintAz * glintFade * softWave * 0.28;

      // Subtle mirrored ridge silhouette reflection right under the horizon line
      float mirrorRidge = ridgeHeight(az) * 0.85;
      float mirrorMask = 1.0 - smoothstep(mirrorRidge * 0.6, mirrorRidge * 1.15 + 0.004, downT);
      groundCol = mix(groundCol, vec3(0.014, 0.005, 0.030), mirrorMask * 0.45);
    }

    // Combine upper sky (y >= 0) and smooth distant lower surface (y < 0)
    vec3 col = mix(groundCol, skyCol, smoothstep(-0.002, 0.002, y));

    // --- 5. CRISP 360-DEGREE NEON HORIZON LINE (unmistakable UP / DOWN divider) ---
    float horizonCore = exp(-abs(y) * 210.0);
    float horizonGlow = exp(-abs(y) * 24.0);
    vec3 horizonLineCol = mix(
      vec3(0.95, 0.24, 0.64), // hot retro magenta
      vec3(0.98, 0.58, 0.28), // warm sunset amber toward the sun
      exp(-az * az * 1.4)
    );
    col += horizonLineCol * (horizonCore * 0.48 + horizonGlow * 0.11);

    // Subtle 80s retro CRT micro-scanline texture on the distant horizon only
    float scanline = 0.965 + 0.035 * sin(gl_FragCoord.y * 1.6);
    col *= scanline;

    gl_FragColor = vec4(col, 1.0);
  }
`;

/**
 * World-locked 3D 1980s synthwave horizon dome rendered behind the glowing
 * particle tunnel. Uses a smooth, far-away reflective surface below the
 * horizon (no near-field grid) so vertical tunnel plunges feel completely
 * natural while true world UP (+Y) and DOWN (-Y) stay unmistakable.
 */
export class HorizonBackdrop {
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.ShaderMaterial;
  private readonly geometry: THREE.SphereGeometry;

  constructor() {
    this.geometry = new THREE.SphereGeometry(900, 48, 32);
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 0.45 },
      },
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -10;
  }

  public update(
    cameraPosition: THREE.Vector3,
    elapsedTime: number,
    visualIntensity: number
  ): void {
    // Center on camera with identity rotation so world UP/DOWN is exact at infinity
    this.mesh.position.copy(cameraPosition);
    this.material.uniforms.uTime.value = elapsedTime;
    this.material.uniforms.uIntensity.value = visualIntensity;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
