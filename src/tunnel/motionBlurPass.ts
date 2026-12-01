import * as THREE from 'three';
import { FullScreenQuad, Pass } from 'three/addons/postprocessing/Pass.js';

const SMEAR_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/**
 * Temporal glow-smear accumulation shader:
 * Blends the previous HDR frame (gently advected radially outward along motion)
 * into the current frame with speed-reactive persistence and a clean obsidian
 * floor decay so glowing trails smear smoothly without ever leaving gray haze.
 */
const SMEAR_FRAGMENT = /* glsl */ `
  precision highp float;

  uniform sampler2D tNew;
  uniform sampler2D tOld;
  uniform float uDamp;
  uniform float uZoomSmear;
  uniform vec2 uVelocityShift;

  varying vec2 vUv;

  // Luminance-preserving soft knee: leaves quiet & mid sections (<= 0.85) untouched
  // while smoothly taming extreme additive overlap so intense corridors keep rich color.
  vec3 softCompressHDR(vec3 col) {
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float knee = 0.85;
    if (lum <= knee) return col;
    float excess = lum - knee;
    float targetLum = knee + (excess / (1.0 + excess * 0.9)) * 1.05;
    return col * (targetLum / max(lum, 0.0001));
  }

  void main() {
    vec3 currentCol = softCompressHDR(texture2D(tNew, vUv).rgb);

    // Advect previous trail slightly radially outward and with camera rotation
    vec2 centered = vUv - 0.5;
    vec2 prevUv = 0.5 + centered * (1.0 - uZoomSmear) + uVelocityShift;

    vec3 oldCol = vec3(0.0);
    if (prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0) {
      // 2-tap micro-smear along the advection line for velvet-smooth trails
      vec2 tapDir = (prevUv - vUv) * 0.5;
      vec3 s0 = texture2D(tOld, prevUv).rgb;
      vec3 s1 = texture2D(tOld, clamp(vUv + tapDir, 0.0, 1.0)).rgb;
      oldCol = s0 * 0.72 + s1 * 0.28;
    }

    // Subtle cool-shift & clean threshold decay toward deep obsidian space
    oldCol *= uDamp * vec3(0.985, 0.992, 1.005);
    oldCol = max(oldCol - vec3(0.0028), vec3(0.0));

    // Strictly bounded energy compositing (never amplifies steady bright regions > 1x)
    vec3 combined = max(currentCol, oldCol);

    gl_FragColor = vec4(combined, 1.0);
  }
`;

const COPY_FRAGMENT = /* glsl */ `
  precision highp float;
  uniform sampler2D tDiffuse;
  varying vec2 vUv;
  void main() {
    gl_FragColor = texture2D(tDiffuse, vUv);
  }
`;

/**
 * Ping-pong HDR Temporal Glow-Smear Pass for EffectComposer.
 */
export class TemporalSmearPass extends Pass {
  public damp = 0.72;
  public zoomSmear = 0.012;
  public readonly velocityShift = new THREE.Vector2(0, 0);

  private targetOld: THREE.WebGLRenderTarget;
  private targetComp: THREE.WebGLRenderTarget;
  private smearMaterial: THREE.ShaderMaterial;
  private copyMaterial: THREE.ShaderMaterial;
  private smearQuad: FullScreenQuad;
  private copyQuad: FullScreenQuad;
  private initialized = false;

  constructor(width: number, height: number) {
    super();

    const params: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    };

    this.targetOld = new THREE.WebGLRenderTarget(
      Math.max(1, width),
      Math.max(1, height),
      params
    );
    this.targetComp = new THREE.WebGLRenderTarget(
      Math.max(1, width),
      Math.max(1, height),
      params
    );

    this.smearMaterial = new THREE.ShaderMaterial({
      uniforms: {
        tNew: { value: null },
        tOld: { value: this.targetOld.texture },
        uDamp: { value: this.damp },
        uZoomSmear: { value: this.zoomSmear },
        uVelocityShift: { value: this.velocityShift },
      },
      vertexShader: SMEAR_VERTEX,
      fragmentShader: SMEAR_FRAGMENT,
      depthTest: false,
      depthWrite: false,
    });

    this.copyMaterial = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
      },
      vertexShader: SMEAR_VERTEX,
      fragmentShader: COPY_FRAGMENT,
      depthTest: false,
      depthWrite: false,
    });

    this.smearQuad = new FullScreenQuad(this.smearMaterial);
    this.copyQuad = new FullScreenQuad(this.copyMaterial);
  }

  public override render(
    renderer: THREE.WebGLRenderer,
    writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget
  ): void {
    if (!this.initialized) {
      this.copyMaterial.uniforms.tDiffuse.value = readBuffer.texture;
      renderer.setRenderTarget(this.targetOld);
      this.copyQuad.render(renderer);
      this.initialized = true;
    }

    this.smearMaterial.uniforms.tNew.value = readBuffer.texture;
    this.smearMaterial.uniforms.tOld.value = this.targetOld.texture;
    this.smearMaterial.uniforms.uDamp.value = this.damp;
    this.smearMaterial.uniforms.uZoomSmear.value = this.zoomSmear;
    this.smearMaterial.uniforms.uVelocityShift.value.copy(this.velocityShift);

    // 1. Composite current + smeared history into targetComp
    renderer.setRenderTarget(this.targetComp);
    this.smearQuad.render(renderer);

    // 2. Output targetComp to composer pipeline
    this.copyMaterial.uniforms.tDiffuse.value = this.targetComp.texture;
    if (this.renderToScreen) {
      renderer.setRenderTarget(null);
      this.copyQuad.render(renderer);
    } else {
      renderer.setRenderTarget(writeBuffer);
      if (this.clear) renderer.clear();
      this.copyQuad.render(renderer);
    }

    // 3. Swap ping-pong buffers
    const tmp = this.targetOld;
    this.targetOld = this.targetComp;
    this.targetComp = tmp;
  }

  public override setSize(width: number, height: number): void {
    this.targetOld.setSize(Math.max(1, width), Math.max(1, height));
    this.targetComp.setSize(Math.max(1, width), Math.max(1, height));
    this.initialized = false;
  }

  public override dispose(): void {
    this.targetOld.dispose();
    this.targetComp.dispose();
    this.smearMaterial.dispose();
    this.copyMaterial.dispose();
    this.smearQuad.dispose();
    this.copyQuad.dispose();
  }
}

/**
 * Optical radial velocity blur + subtle lens chromatic dispersion & vignette
 * applied in linear HDR space right before OutputPass.
 */
export const OpticalMotionShader = {
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uRadialBlur: { value: 0.012 },
    uChromatic: { value: 0.0022 },
    uVignette: { value: 0.38 },
  },
  vertexShader: SMEAR_VERTEX,
  fragmentShader: /* glsl */ `
    precision highp float;

    uniform sampler2D tDiffuse;
    uniform float uRadialBlur;
    uniform float uChromatic;
    uniform float uVignette;

    varying vec2 vUv;

    void main() {
      vec2 toEdge = vUv - 0.5;
      float r = length(toEdge);

      // 5-sample weighted radial motion blur strongest toward peripheral walls
      vec2 stepVec = toEdge * uRadialBlur * (0.35 + r * 1.15);
      vec3 accum = texture2D(tDiffuse, vUv).rgb * 0.34;
      accum += texture2D(tDiffuse, clamp(vUv - stepVec * 0.5, 0.0, 1.0)).rgb * 0.24;
      accum += texture2D(tDiffuse, clamp(vUv - stepVec * 1.0, 0.0, 1.0)).rgb * 0.18;
      accum += texture2D(tDiffuse, clamp(vUv - stepVec * 1.6, 0.0, 1.0)).rgb * 0.14;
      accum += texture2D(tDiffuse, clamp(vUv - stepVec * 2.3, 0.0, 1.0)).rgb * 0.10;

      // Subtle optical prism fringe on peripheral smeared glow
      vec2 caOffset = toEdge * uChromatic * r;
      float rChan = texture2D(tDiffuse, clamp(vUv + caOffset, 0.0, 1.0)).r;
      float bChan = texture2D(tDiffuse, clamp(vUv - caOffset, 0.0, 1.0)).b;
      vec3 col = vec3(
        mix(accum.r, rChan, 0.28),
        accum.g,
        mix(accum.b, bChan, 0.28)
      );

      // Gentle optical vignette preserving deep cosmic edges
      float vig = smoothstep(1.18, 0.28, r * (0.95 + uVignette * 0.35));
      col *= mix(1.0, vig, uVignette);

      gl_FragColor = vec4(col, 1.0);
    }
  `,
};
