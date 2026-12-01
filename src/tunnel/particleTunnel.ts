import * as THREE from 'three';
import {
  CURVE_BEHIND_MARGIN,
  CURVE_TEX_WIDTH,
  DEFAULT_DRAW_DISTANCE,
} from './tunnelPath';

// Deterministic PRNG for cohesive organic particle layout
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const MAX_PARTICLE_POOL = 42000;
const BASE_DENSITY_PER_UNIT = 54; // lush wall density per unit arc-length at 1.0x

const VERTEX_SHADER = /* glsl */ `
  precision highp float;

  attribute vec4 aParticleMeta;  // x: normalized sPhase [0,1), y: theta, z: radialScale, w: seed
  attribute vec4 aParticleStyle; // x: baseSize, y: layerType, z: hueOffset, w: brightness

  uniform sampler2D uCurveTex;
  uniform float uTexWidth;
  uniform float uCameraS;
  uniform float uWindowLen;
  uniform float uBehindMargin;
  uniform float uTime;
  uniform float uSpeed;
  uniform float uNormSpeed;
  uniform float uAspect;
  uniform float uPixelHeight;
  uniform float uMotionBlurScale;
  uniform mat4 uPrevViewProj;

  varying vec2 vQuadPos;
  varying float vHalfL;
  varying vec3 vColor;
  varying float vAlpha;
  varying float vLayerType;
  varying float vGlowBoost;

  // Cosine palette tuned for deep cosmic & aurora luminescence
  vec3 cosmicPalette(float t) {
    vec3 a = vec3(0.46, 0.44, 0.58);
    vec3 b = vec3(0.42, 0.36, 0.40);
    vec3 c = vec3(1.00, 0.90, 0.80);
    vec3 d = vec3(0.05, 0.28, 0.56);
    return clamp(a + b * cos(6.2831853 * (c * t + d)), 0.04, 1.0);
  }

  // Manual linear sampling along U so WebGL2 FloatTexture is smooth on all GPUs
  vec4 sampleCurveRow(float uNorm, float rowV) {
    float x = clamp(uNorm, 0.0, 1.0) * (uTexWidth - 1.0);
    float x0 = floor(x);
    float x1 = min(x0 + 1.0, uTexWidth - 1.0);
    float f = x - x0;
    vec4 c0 = texture2D(uCurveTex, vec2((x0 + 0.5) / uTexWidth, rowV));
    vec4 c1 = texture2D(uCurveTex, vec2((x1 + 0.5) / uTexWidth, rowV));
    return mix(c0, c1, f);
  }

  void main() {
    float sMin = uCameraS - uBehindMargin;
    // Normalized phase wrapping guarantees 100% uniform spatial distribution at ANY draw distance,
    // while keeping each particle completely stationary in 3D world space until it exits behind camera.
    float relPhase = fract(aParticleMeta.x - (sMin / uWindowLen));
    float relS = relPhase * uWindowLen;
    float sWorld = sMin + relS;
    float uNorm = relPhase;

    // Sample tunnel frame at particle's exact arc length
    vec4 row0 = sampleCurveRow(uNorm, 0.125); // pos.xyz, radius
    vec4 row1 = sampleCurveRow(uNorm, 0.375); // right.xyz, intensityZone
    vec4 row2 = sampleCurveRow(uNorm, 0.625); // up.xyz, palettePhase
    vec4 row3 = sampleCurveRow(uNorm, 0.875); // tangent.xyz, slopeDown

    vec3 centerPos = row0.xyz;
    float radius = row0.w;
    vec3 rightVec = normalize(row1.xyz);
    float intensityZone = row1.w;
    vec3 upVec = normalize(row2.xyz);
    float palettePhase = row2.w;
    vec3 tangentVec = normalize(row3.xyz);
    float slopeDown = row3.w;

    float theta = aParticleMeta.y;
    float radialScale = aParticleMeta.z;
    float seed = aParticleMeta.w;
    float layerType = aParticleStyle.y;

    // Gentle spiral ribbon twist and organic wall undulation
    float spiralTwist = sWorld * 0.018 * (layerType < 0.7 ? 1.0 : -0.6);
    float angle = theta + spiralTwist;

    float wallRipple =
      1.0 +
      0.085 * sin(angle * 3.0 + sWorld * 0.042) +
      0.055 * cos(angle * 5.0 - sWorld * 0.028) +
      0.03 * sin(sWorld * 0.09 + seed * 6.2831);

    float finalRadius = radius * radialScale * wallRipple;
    vec3 radialDir = cos(angle) * rightVec + sin(angle) * upVec;

    // Subtle slow cosmic drift perpendicular to wall so particles feel alive
    float driftAmp = layerType > 0.75 ? 0.38 : 0.14;
    vec3 drift =
      radialDir * (sin(uTime * 0.9 + seed * 42.0) * driftAmp) +
      tangentVec * (cos(uTime * 0.65 + seed * 29.0) * 0.15);

    vec3 worldPos = centerPos + radialDir * finalRadius + drift;

    // Current & previous clip-space positions for exact per-particle screen-space motion blur
    vec4 viewPos = viewMatrix * vec4(worldPos, 1.0);
    vec4 clipCurr = projectionMatrix * viewPos;

    if (clipCurr.w <= 0.25) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      vQuadPos = vec2(0.0);
      vHalfL = 0.0;
      vColor = vec3(0.0);
      vAlpha = 0.0;
      vLayerType = 0.0;
      vGlowBoost = 0.0;
      return;
    }

    vec4 clipPrev = uPrevViewProj * vec4(worldPos, 1.0);

    vec2 ndcCurr = clipCurr.xy / clipCurr.w;
    vec2 ndcPrev;
    if (clipPrev.w > 0.25) {
      ndcPrev = clipPrev.xy / clipPrev.w;
    } else {
      vec3 fallbackPrevWorld = worldPos + tangentVec * (uSpeed * 0.022);
      vec4 clipFb = projectionMatrix * viewMatrix * vec4(fallbackPrevWorld, 1.0);
      ndcPrev = clipFb.xy / max(clipFb.w, 0.25);
    }

    // Aspect-corrected screen velocity vector
    vec2 velAspect = (ndcCurr - ndcPrev) * vec2(uAspect, 1.0);
    float speedSmearMult = uMotionBlurScale * (1.15 + uNormSpeed * 1.45);
    velAspect *= speedSmearMult;

    float velLen = length(velAspect);
    float maxStreak = layerType > 0.75 ? 0.38 : 0.62;
    float clampedVelLen = min(velLen, maxStreak);
    vec2 blurDir = velLen > 0.00025 ? (velAspect / velLen) : vec2(1.0, 0.0);
    vec2 blurPerp = vec2(-blurDir.y, blurDir.x);

    // Perspective screen-space particle radius (in NDC Y units)
    float dist = max(-viewPos.z, 0.5);
    float baseWorldSize = aParticleStyle.x * (0.85 + intensityZone * 0.45);
    float ndcRadius = (baseWorldSize * projectionMatrix[1][1]) / dist;

    // Scale minimum subpixel radius softly to zero at the far horizon so distant dots never pop in
    float horizonEmergence = 1.0 - smoothstep(0.42, 0.96, relPhase);
    float farFade = horizonEmergence * horizonEmergence; // C1-smooth zero-slope arrival

    float minNdcRadius = (layerType > 0.75 ? 8.0 : 2.3) / max(uPixelHeight, 300.0);
    minNdcRadius *= mix(0.45, 1.0, horizonEmergence);
    float maxNdcRadius = layerType > 0.75 ? 0.145 : 0.064;
    ndcRadius = clamp(ndcRadius, minNdcRadius, maxNdcRadius);

    // Half-length of capsule spine in units of ndcRadius
    float halfStreakNdc = clampedVelLen * 0.5;
    float halfL = halfStreakNdc / max(ndcRadius, 0.0001);

    // Expand billboard quad along motion vector (X) and perpendicular (Y)
    vec2 localCorner = position.xy * 2.0; // [-1, 1]
    vec2 quadCapsule = vec2(localCorner.x * (1.0 + halfL), localCorner.y);

    vec2 offsetAspect =
      blurDir * (quadCapsule.x * ndcRadius) +
      blurPerp * (quadCapsule.y * ndcRadius);

    vec2 finalNdc = ndcCurr + vec2(offsetAspect.x / uAspect, offsetAspect.y);
    gl_Position = vec4(finalNdc * clipCurr.w, clipCurr.z, clipCurr.w);

    float behindFade = smoothstep(0.0, uBehindMargin * 0.75, relS);
    float nearCameraFade = smoothstep(1.1, 3.8, dist);

    // Organic ribbon modulation & scintillation
    float ribbonBand = 0.58 + 0.42 * sin(angle * 4.0 - sWorld * 0.032 + seed * 2.0);
    float twinkle = 0.82 + 0.18 * sin(uTime * (2.2 + seed * 3.8) + seed * 57.0);

    // Concave intensity response: keeps quiet passages luminous while preventing peak whiteout
    float izSoft = intensityZone / (0.62 + intensityZone * 0.58);

    float colorT =
      palettePhase +
      aParticleStyle.z * 0.22 +
      sin(angle * 2.0 + sWorld * 0.015) * 0.07 +
      max(slopeDown, 0.0) * 0.06;
    vec3 baseColor = cosmicPalette(colorT);

    float verticalCue = 0.90 + 0.14 * abs(sin(angle));

    float intensityBoost =
      (0.62 + izSoft * 0.62) *
      (0.88 + uNormSpeed * 0.26) *
      aParticleStyle.w *
      ribbonBand *
      twinkle *
      verticalCue;

    vec3 finalColor = mix(
      baseColor,
      vec3(1.0, 0.97, 0.94),
      clamp((intensityBoost - 1.15) * 0.24, 0.0, 0.36)
    );

    float streakEnergy = 1.0 / (1.0 + halfL * 0.28);
    float baseAlpha = layerType > 0.75 ? 0.056 : 0.72;
    float alphaZone = layerType > 0.75 ? (0.72 + izSoft * 0.22) : (0.56 + izSoft * 0.32);

    vQuadPos = quadCapsule;
    vHalfL = halfL;
    vColor = finalColor * (layerType > 0.75 ? (0.68 + izSoft * 0.34) : (0.94 + min(intensityBoost, 1.55) * 0.38));
    vAlpha = baseAlpha * farFade * behindFade * nearCameraFade * streakEnergy * alphaZone;
    vLayerType = layerType;
    vGlowBoost = min(intensityBoost, 1.6);
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  varying vec2 vQuadPos;
  varying float vHalfL;
  varying vec3 vColor;
  varying float vAlpha;
  varying float vLayerType;
  varying float vGlowBoost;

  void main() {
    if (vAlpha <= 0.002) discard;

    // Exact analytical distance to the motion-blur line segment [-vHalfL, +vHalfL]
    float clampedX = clamp(vQuadPos.x, -vHalfL, vHalfL);
    float d = length(vec2(vQuadPos.x - clampedX, vQuadPos.y));

    if (d >= 1.0) discard;

    float denom = max(vHalfL + 1.0, 1.0);
    float headTaper = 0.68 + 0.32 * smoothstep(-denom, denom, vQuadPos.x);

    float edgeFade = smoothstep(1.0, 0.0, d);
    float glowProfile;

    if (vLayerType > 0.75) {
      glowProfile = exp(-d * d * 3.1) * edgeFade * headTaper;
    } else {
      float core = exp(-d * d * 12.5);
      float midHalo = exp(-d * d * 3.4) * 0.58;
      glowProfile = (core * 1.15 + midHalo) * edgeFade * headTaper;
    }

    vec3 col = vColor + vec3(0.35, 0.34, 0.40) * exp(-d * d * 16.0) * (1.0 - step(0.75, vLayerType)) * clamp(vGlowBoost * 0.45, 0.0, 0.9);

    float outAlpha = glowProfile * vAlpha;
    gl_FragColor = vec4(col * outAlpha, outAlpha);
  }
`;

export interface ParticleTunnelUniforms {
  [uniform: string]: THREE.IUniform<unknown>;
  uCurveTex: THREE.IUniform<THREE.DataTexture>;
  uTexWidth: THREE.IUniform<number>;
  uCameraS: THREE.IUniform<number>;
  uWindowLen: THREE.IUniform<number>;
  uBehindMargin: THREE.IUniform<number>;
  uTime: THREE.IUniform<number>;
  uSpeed: THREE.IUniform<number>;
  uNormSpeed: THREE.IUniform<number>;
  uAspect: THREE.IUniform<number>;
  uPixelHeight: THREE.IUniform<number>;
  uMotionBlurScale: THREE.IUniform<number>;
  uPrevViewProj: THREE.IUniform<THREE.Matrix4>;
}

/**
 * GPU-driven glowing particle tunnel walls using an interleaved instanced pool
 * so particle density and draw distance can be adjusted smoothly in real time
 * with zero buffer reallocation and zero distant pop-in.
 */
export class ParticleTunnel {
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.ShaderMaterial;
  public readonly uniforms: ParticleTunnelUniforms;
  private readonly geometry: THREE.InstancedBufferGeometry;

  constructor(curveTexture: THREE.DataTexture) {
    const baseQuad = new THREE.PlaneGeometry(1, 1);
    this.geometry = new THREE.InstancedBufferGeometry();
    this.geometry.index = baseQuad.index;
    this.geometry.attributes.position = baseQuad.attributes.position;
    baseQuad.dispose();

    const meta = new Float32Array(MAX_PARTICLE_POOL * 4);
    const style = new Float32Array(MAX_PARTICLE_POOL * 4);
    const rand = mulberry32(42197);

    // Interleave particle types in every 16-instance stratum so changing instanceCount
    // preserves the exact proportion of crisp wall stars, helical streams, and soft aura clouds:
    //   0..9  (62.5%): crisp glowing wall particles
    //  10..14 (31.25%): helical luminous stream particles
    //  15     (6.25%): soft volumetric wall aura clouds
    const ribbonCount = 7;

    for (let i = 0; i < MAX_PARTICLE_POOL; i++) {
      const slot = i & 15;
      const sPhase = rand(); // uniform [0, 1) across any active draw distance
      const seed = rand();
      const i4 = i * 4;

      if (slot < 10) {
        // 1. Primary organic glowing wall particle
        const theta = rand() * Math.PI * 2;
        const radialScale = 0.93 + (rand() + rand() - 1.0) * 0.14;
        const spark = Math.pow(rand(), 3.2);
        const baseSize = 0.16 + spark * 0.42;
        const hueOffset = (rand() - 0.5) * 1.0;
        const brightness = 0.48 + spark * 1.65;

        meta[i4] = sPhase;
        meta[i4 + 1] = theta;
        meta[i4 + 2] = radialScale;
        meta[i4 + 3] = seed;

        style[i4] = baseSize;
        style[i4 + 1] = 0.0;
        style[i4 + 2] = hueOffset;
        style[i4 + 3] = brightness;
      } else if (slot < 15) {
        // 2. Helical ribbon stream particle
        const ribbonIdx = i % ribbonCount;
        const baseAngle =
          (ribbonIdx / ribbonCount) * Math.PI * 2 +
          sPhase * 12.0 +
          (rand() - 0.5) * 0.34;
        const radialScale = 0.96 + (rand() - 0.5) * 0.09;
        const spark = Math.pow(rand(), 2.2);
        const baseSize = 0.22 + spark * 0.48;
        const hueOffset =
          (ribbonIdx / ribbonCount - 0.5) * 0.75 + (rand() - 0.5) * 0.25;
        const brightness = 0.78 + spark * 1.45;

        meta[i4] = sPhase;
        meta[i4 + 1] = baseAngle;
        meta[i4 + 2] = radialScale;
        meta[i4 + 3] = seed;

        style[i4] = baseSize;
        style[i4 + 1] = 0.45;
        style[i4 + 2] = hueOffset;
        style[i4 + 3] = brightness;
      } else {
        // 3. Soft volumetric wall aura cloud
        const theta = rand() * Math.PI * 2;
        const radialScale = 1.01 + (rand() - 0.5) * 0.22;
        const baseSize = 1.45 + rand() * 2.15;
        const hueOffset = (rand() - 0.5) * 0.7;
        const brightness = 0.55 + rand() * 0.65;

        meta[i4] = sPhase;
        meta[i4 + 1] = theta;
        meta[i4 + 2] = radialScale;
        meta[i4 + 3] = seed;

        style[i4] = baseSize;
        style[i4 + 1] = 1.0;
        style[i4 + 2] = hueOffset;
        style[i4 + 3] = brightness;
      }
    }

    this.geometry.setAttribute(
      'aParticleMeta',
      new THREE.InstancedBufferAttribute(meta, 4)
    );
    this.geometry.setAttribute(
      'aParticleStyle',
      new THREE.InstancedBufferAttribute(style, 4)
    );

    const initialWindowLen = DEFAULT_DRAW_DISTANCE + CURVE_BEHIND_MARGIN;

    this.uniforms = {
      uCurveTex: { value: curveTexture },
      uTexWidth: { value: CURVE_TEX_WIDTH },
      uCameraS: { value: 0 },
      uWindowLen: { value: initialWindowLen },
      uBehindMargin: { value: CURVE_BEHIND_MARGIN },
      uTime: { value: 0 },
      uSpeed: { value: 22 },
      uNormSpeed: { value: 0.25 },
      uAspect: { value: 16 / 9 },
      uPixelHeight: { value: 900 },
      uMotionBlurScale: { value: 1.0 },
      uPrevViewProj: { value: new THREE.Matrix4() },
    };

    this.setActiveCount(1.0, initialWindowLen);

    this.material = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
  }

  /**
   * Scales active instance count cleanly from user particle density and active
   * draw window length so extending draw distance never thins out near walls.
   */
  public setActiveCount(densityMultiplier: number, windowLen: number): void {
    const desired = Math.round(windowLen * BASE_DENSITY_PER_UNIT * densityMultiplier);
    this.geometry.instanceCount = THREE.MathUtils.clamp(
      desired,
      1200,
      MAX_PARTICLE_POOL
    );
    this.uniforms.uWindowLen.value = windowLen;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
