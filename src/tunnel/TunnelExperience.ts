import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { AmbientTelemetry } from '../audio/AmbientEngine';
import { HorizonBackdrop } from './horizonBackdrop';
import { OpticalMotionShader, TemporalSmearPass } from './motionBlurPass';
import { ParticleTunnel } from './particleTunnel';
import {
  DEFAULT_DRAW_DISTANCE,
  TunnelPath,
} from './tunnelPath';

export interface TunnelSettings {
  particleDensity: number;
  drawDistance: number;
  slopeAcceleration: number;
  moveSpeed: number;
}

export const DEFAULT_TUNNEL_SETTINGS: TunnelSettings = {
  particleDensity: 1.0,
  drawDistance: DEFAULT_DRAW_DISTANCE,
  slopeAcceleration: 1.0,
  moveSpeed: 1.0,
};

export interface TunnelExperienceCallbacks {
  onFrame?: (telemetry: AmbientTelemetry) => void;
  onUserInteract?: () => void;
  onContextLost?: (lost: boolean) => void;
}

function detectSoftwareWebGL(): boolean {
  try {
    const probe = document.createElement('canvas');
    const gl = probe.getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

/**
 * Full-viewport Three.js endless gravity-driven particle tunnel.
 * User interaction is strictly limited to camera orientation (pointer drag,
 * touch drag, arrow/WASD look keys, and double-click to gently re-center).
 */
export class TunnelExperience {
  private readonly container: HTMLElement;
  private readonly callbacks: TunnelExperienceCallbacks;
  private readonly isSoftwareGl: boolean;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly tunnelPath: TunnelPath;
  private readonly horizonBackdrop: HorizonBackdrop;
  private readonly particleTunnel: ParticleTunnel;

  // Post-processing (hardware GPU only)
  private composer: EffectComposer | null = null;
  private smearPass: TemporalSmearPass | null = null;
  private bloomPass: UnrealBloomPass | null = null;
  private opticalPass: ShaderPass | null = null;

  // Camera orientation state (relative to tunnel travel frame)
  private targetYawOffset = 0;
  private targetPitchOffset = 0;
  private currentYawOffset = 0;
  private currentPitchOffset = 0;
  private isDragging = false;
  private activePointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private readonly pressedKeys = new Set<string>();
  private hasNotifiedInteraction = false;

  // Timing & loop control
  private frameId = 0;
  private disposed = false;
  private contextLost = false;
  private lastTimeMs = 0;
  private elapsedTime = 0;
  private hasPrevViewProj = false;
  private currentFov = 68;
  private readonly prefersReducedMotion: boolean;

  // Pre-allocated math helpers (zero GC in render loop)
  private readonly _baseMatrix = new THREE.Matrix4();
  private readonly _baseQuat = new THREE.Quaternion();
  private readonly _yawQuat = new THREE.Quaternion();
  private readonly _pitchQuat = new THREE.Quaternion();
  private readonly _offsetQuat = new THREE.Quaternion();
  private readonly _finalQuat = new THREE.Quaternion();
  private readonly _prevViewProj = new THREE.Matrix4();
  private readonly _shiftMat = new THREE.Matrix4();
  private readonly _currViewProj = new THREE.Matrix4();
  private readonly _upAxis = new THREE.Vector3(0, 1, 0);
  private readonly _rightAxis = new THREE.Vector3(1, 0, 0);
  private readonly _negTan = new THREE.Vector3();
  private readonly _telemetry: AmbientTelemetry = {
    visualIntensity: 0.45,
    normalizedSpeed: 0.25,
    slopeDown: 0.3,
    palettePhase: 0,
  };

  constructor(container: HTMLElement, callbacks: TunnelExperienceCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;
    this.isSoftwareGl = detectSoftwareWebGL();
    this.prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const width = Math.max(1, container.clientWidth || window.innerWidth);
    const height = Math.max(1, container.clientHeight || window.innerHeight);

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.setPixelRatio(
      this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2)
    );
    this.renderer.setSize(width, height);
    this.renderer.setClearColor(0x020308, 1);

    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x020308);

    this.camera = new THREE.PerspectiveCamera(this.currentFov, width / height, 0.2, 1200);

    this.tunnelPath = new TunnelPath();
    this.horizonBackdrop = new HorizonBackdrop();
    this.particleTunnel = new ParticleTunnel(this.tunnelPath.curveTexture);
    this.scene.add(this.horizonBackdrop.mesh);
    this.scene.add(this.particleTunnel.mesh);

    // Initialize post-processing composer on hardware GPUs
    if (!this.isSoftwareGl) {
      const pixelRatio = this.renderer.getPixelRatio();
      const rtWidth = Math.max(1, Math.floor(width * pixelRatio));
      const rtHeight = Math.max(1, Math.floor(height * pixelRatio));

      const hdrTarget = new THREE.WebGLRenderTarget(rtWidth, rtHeight, {
        type: THREE.HalfFloatType,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
        stencilBuffer: false,
      });

      this.composer = new EffectComposer(this.renderer, hdrTarget);
      this.composer.setPixelRatio(pixelRatio);
      this.composer.setSize(width, height);

      const renderPass = new RenderPass(this.scene, this.camera);
      this.composer.addPass(renderPass);

      this.smearPass = new TemporalSmearPass(rtWidth, rtHeight);
      this.composer.addPass(this.smearPass);

      this.bloomPass = new UnrealBloomPass(
        new THREE.Vector2(Math.floor(width * 0.75), Math.floor(height * 0.75)),
        0.54, // strength
        0.48, // radius
        0.34  // threshold — lets glowing particles bloom without washing out faint haze
      );
      this.composer.addPass(this.bloomPass);

      this.opticalPass = new ShaderPass(OpticalMotionShader);
      this.composer.addPass(this.opticalPass);

      const outputPass = new OutputPass();
      this.composer.addPass(outputPass);
    }

    this.updateResolutionUniforms(width, height);

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    this.bindEvents();
    this.lastTimeMs = performance.now();
    this.startLoop();
  }

  private bindEvents(): void {
    const dom = this.renderer.domElement;
    dom.style.cursor = 'grab';
    dom.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    window.addEventListener('pointercancel', this.onPointerUp);
    dom.addEventListener('dblclick', this.onDoubleClick);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('resize', this.onResize);
    dom.addEventListener('webglcontextlost', this.onContextLost);
    dom.addEventListener('webglcontextrestored', this.onContextRestored);
  }

  private unbindEvents(): void {
    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    window.removeEventListener('pointercancel', this.onPointerUp);
    dom.removeEventListener('dblclick', this.onDoubleClick);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('resize', this.onResize);
    dom.removeEventListener('webglcontextlost', this.onContextLost);
    dom.removeEventListener('webglcontextrestored', this.onContextRestored);
  }

  private notifyInteraction(): void {
    if (!this.hasNotifiedInteraction) {
      this.hasNotifiedInteraction = true;
    }
    this.callbacks.onUserInteract?.();
  }

  private readonly onPointerDown = (e: PointerEvent): void => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    this.isDragging = true;
    this.activePointerId = e.pointerId;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
    this.renderer.domElement.style.cursor = 'grabbing';
    this.notifyInteraction();
  };

  private readonly onPointerMove = (e: PointerEvent): void => {
    if (!this.isDragging) return;
    if (this.activePointerId !== null && e.pointerId !== this.activePointerId) {
      return;
    }

    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;

    const sensitivity = 0.0044;
    this.targetYawOffset -= dx * sensitivity;
    this.targetPitchOffset = THREE.MathUtils.clamp(
      this.targetPitchOffset - dy * sensitivity,
      -1.38,
      1.38
    );
  };

  private readonly onPointerUp = (e: PointerEvent): void => {
    if (this.activePointerId !== null && e.pointerId !== this.activePointerId) {
      return;
    }
    this.isDragging = false;
    this.activePointerId = null;
    this.renderer.domElement.style.cursor = 'grab';
  };

  private readonly onDoubleClick = (): void => {
    // Gently re-center camera orientation straight ahead down the tunnel
    this.targetYawOffset = 0;
    this.targetPitchOffset = 0;
    this.notifyInteraction();
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    const target = e.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT')
    ) {
      return;
    }
    if (
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowRight' ||
      e.key === 'ArrowUp' ||
      e.key === 'ArrowDown' ||
      e.key === 'a' ||
      e.key === 'd' ||
      e.key === 'w' ||
      e.key === 's' ||
      e.key === 'A' ||
      e.key === 'D' ||
      e.key === 'W' ||
      e.key === 'S'
    ) {
      this.pressedKeys.add(e.key.toLowerCase());
      this.notifyInteraction();
    }
  };

  private readonly onKeyUp = (e: KeyboardEvent): void => {
    this.pressedKeys.delete(e.key.toLowerCase());
  };

  private readonly onResize = (): void => {
    if (this.disposed) return;
    const width = Math.max(1, this.container.clientWidth || window.innerWidth);
    const height = Math.max(1, this.container.clientHeight || window.innerHeight);

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();

    const pixelRatio = this.isSoftwareGl
      ? 1
      : Math.min(window.devicePixelRatio, 2);
    this.renderer.setPixelRatio(pixelRatio);
    this.renderer.setSize(width, height);

    if (this.composer) {
      this.composer.setPixelRatio(pixelRatio);
      this.composer.setSize(width, height);
    }
    if (this.smearPass) {
      this.smearPass.setSize(
        Math.floor(width * pixelRatio),
        Math.floor(height * pixelRatio)
      );
    }
    if (this.bloomPass) {
      this.bloomPass.resolution.set(
        Math.floor(width * 0.75),
        Math.floor(height * 0.75)
      );
    }

    this.updateResolutionUniforms(width, height);
  };

  private readonly onContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    this.callbacks.onContextLost?.(true);
  };

  private readonly onContextRestored = (): void => {
    this.contextLost = false;
    this.hasPrevViewProj = false;
    this.callbacks.onContextLost?.(false);
    this.lastTimeMs = performance.now();
  };

  public updateSettings(settings: TunnelSettings): void {
    if (this.disposed) return;
    this.tunnelPath.setParameters(
      settings.drawDistance,
      settings.slopeAcceleration,
      settings.moveSpeed
    );
    this.particleTunnel.setActiveCount(
      settings.particleDensity,
      this.tunnelPath.windowLength
    );
  }

  private updateResolutionUniforms(width: number, height: number): void {
    const pixelRatio = this.renderer.getPixelRatio();
    this.particleTunnel.uniforms.uAspect.value = width / Math.max(1, height);
    this.particleTunnel.uniforms.uPixelHeight.value = height * pixelRatio;
  }

  private startLoop(): void {
    if (this.isSoftwareGl) {
      this.tick();
    } else {
      this.frameId = requestAnimationFrame(this.tick);
    }
  }

  /**
   * Software-WebGL GPU-sync pacing helper (prevents main-thread starvation on
   * CPU rasterizers like SwiftShader/llvmpipe).
   */
  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (typeof gl.fenceSync !== 'function') {
      this.frameId = window.setTimeout(cb, 80);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) {
        if (sync) gl.deleteSync(sync);
        return;
      }
      const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
      if (state === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 80);
      }
    };
    this.frameId = window.setTimeout(poll, 5);
  }

  private readonly tick = (): void => {
    if (this.disposed) return;

    const nowMs = performance.now();
    const rawDt = Math.max(0.001, (nowMs - this.lastTimeMs) / 1000);
    this.lastTimeMs = nowMs;

    const motionScale = this.prefersReducedMotion ? 0.35 : 1.0;
    const dt = Math.min(rawDt, 0.05) * motionScale;

    if (!this.contextLost) {
      this.stepSimulation(dt);
      this.renderFrame();
    }

    if (this.isSoftwareGl) {
      this.afterDraw(this.tick);
    } else {
      this.frameId = requestAnimationFrame(this.tick);
    }
  };

  private stepSimulation(dt: number): void {
    this.elapsedTime += dt;

    // Keyboard camera-orientation look
    const keySpeed = 1.65;
    if (this.pressedKeys.has('arrowleft') || this.pressedKeys.has('a')) {
      this.targetYawOffset += keySpeed * dt;
    }
    if (this.pressedKeys.has('arrowright') || this.pressedKeys.has('d')) {
      this.targetYawOffset -= keySpeed * dt;
    }
    if (this.pressedKeys.has('arrowup') || this.pressedKeys.has('w')) {
      this.targetPitchOffset = THREE.MathUtils.clamp(
        this.targetPitchOffset + keySpeed * dt,
        -1.38,
        1.38
      );
    }
    if (this.pressedKeys.has('arrowdown') || this.pressedKeys.has('s')) {
      this.targetPitchOffset = THREE.MathUtils.clamp(
        this.targetPitchOffset - keySpeed * dt,
        -1.38,
        1.38
      );
    }

    // Silky exponential damping on user camera orientation
    const prevYaw = this.currentYawOffset;
    const prevPitch = this.currentPitchOffset;
    this.currentYawOffset = THREE.MathUtils.damp(
      this.currentYawOffset,
      this.targetYawOffset,
      8.5,
      dt
    );
    this.currentPitchOffset = THREE.MathUtils.damp(
      this.currentPitchOffset,
      this.targetPitchOffset,
      8.5,
      dt
    );

    const dYaw = this.currentYawOffset - prevYaw;
    const dPitch = this.currentPitchOffset - prevPitch;
    const cameraAngularSpeed = Math.hypot(dYaw, dPitch) / Math.max(dt, 0.004);

    // Advance gravity-driven winding tunnel state
    const frame = this.tunnelPath.step(dt, cameraAngularSpeed);

    // Subtle speed-coupled FOV widening on steep gravitational plunges
    const targetFov = 64 + frame.normalizedSpeed * 20;
    this.currentFov = THREE.MathUtils.damp(this.currentFov, targetFov, 3.2, dt);
    if (Math.abs(this.camera.fov - this.currentFov) > 0.02) {
      this.camera.fov = this.currentFov;
      this.camera.updateProjectionMatrix();
    }

    // Position camera along the inner tunnel wall driven by centrifugal curve inertia
    this.camera.position.copy(frame.cameraPosition);

    // Keep 80s horizon dome centered on camera, strictly locked to world +Y (up) / -Y (down)
    // so rolling the camera along the tunnel wall rotates the horizon identically
    this.horizonBackdrop.update(
      this.camera.position,
      this.elapsedTime,
      frame.visualIntensity
    );

    // Build surface-aligned banked tunnel basis (X = rightBanked, Y = upBanked, Z = -tangent)
    this._negTan.copy(frame.tangent).negate();
    this._baseMatrix.makeBasis(frame.rightBanked, frame.upBanked, this._negTan);
    this._baseQuat.setFromRotationMatrix(this._baseMatrix);

    // Apply user camera orientation offset (yaw around local up, pitch around local right)
    this._yawQuat.setFromAxisAngle(this._upAxis, this.currentYawOffset);
    this._pitchQuat.setFromAxisAngle(this._rightAxis, this.currentPitchOffset);
    this._offsetQuat.multiplyQuaternions(this._yawQuat, this._pitchQuat);
    this._finalQuat.multiplyQuaternions(this._baseQuat, this._offsetQuat);
    this.camera.quaternion.copy(this._finalQuat);
    this.camera.updateMatrixWorld(true);

    // Compute current ViewProjection matrix
    this._currViewProj.multiplyMatrices(
      this.camera.projectionMatrix,
      this.camera.matrixWorldInverse
    );

    // If floating origin shifted this frame, compensate previous ViewProj seamlessly
    if (this.hasPrevViewProj && frame.originShift.lengthSq() > 0) {
      this._shiftMat.makeTranslation(
        frame.originShift.x,
        frame.originShift.y,
        frame.originShift.z
      );
      this._prevViewProj.multiply(this._shiftMat);
    }

    if (!this.hasPrevViewProj) {
      // Seed slightly offset previous matrix on frame 0 so streaks appear immediately
      this._shiftMat.makeTranslation(
        frame.tangent.x * frame.speed * 0.02,
        frame.tangent.y * frame.speed * 0.02,
        frame.tangent.z * frame.speed * 0.02
      );
      this._prevViewProj.copy(this._currViewProj).multiply(this._shiftMat);
      this.hasPrevViewProj = true;
    }

    // Update particle shader uniforms
    const uniforms = this.particleTunnel.uniforms;
    uniforms.uCameraS.value = frame.s;
    uniforms.uTime.value = this.elapsedTime;
    uniforms.uSpeed.value = frame.speed;
    uniforms.uNormSpeed.value = frame.normalizedSpeed;
    // Normalize streak shutter exposure across varying frame rates (target ~60fps shutter)
    const shutterScale = THREE.MathUtils.clamp(0.018 / Math.max(dt, 0.006), 0.75, 2.1);
    uniforms.uMotionBlurScale.value =
      (this.isSoftwareGl ? 1.45 : 1.15) * shutterScale * (this.prefersReducedMotion ? 0.55 : 1.0);
    uniforms.uPrevViewProj.value.copy(this._prevViewProj);

    // Update GPU post-processing uniforms dynamically from visual intensity & speed
    if (this.smearPass) {
      // Trail persistence lengthens naturally during fast gravitational dives
      this.smearPass.damp = THREE.MathUtils.clamp(
        0.56 + frame.normalizedSpeed * 0.21 + frame.visualIntensity * 0.04,
        0.54,
        0.81
      );
      this.smearPass.zoomSmear =
        (0.005 + frame.normalizedSpeed * 0.015) *
        Math.cos(this.currentYawOffset) *
        Math.cos(this.currentPitchOffset);
      this.smearPass.velocityShift.set(
        THREE.MathUtils.clamp(dYaw * 0.36, -0.05, 0.05),
        THREE.MathUtils.clamp(-dPitch * 0.36, -0.05, 0.05)
      );
    }

    if (this.bloomPass) {
      // Gentle ceiling on peak bloom so quiet passages stay luminous while peak dives never wash out
      this.bloomPass.strength = 0.48 + frame.visualIntensity * 0.28;
      this.bloomPass.radius = 0.42 + frame.normalizedSpeed * 0.14;
    }

    if (this.opticalPass) {
      this.opticalPass.uniforms.uRadialBlur.value =
        0.005 + frame.normalizedSpeed * 0.016;
      this.opticalPass.uniforms.uChromatic.value =
        0.0012 + frame.normalizedSpeed * 0.0032;
    }

    // Store current ViewProj for next frame's exact screen-space motion vectors
    this._prevViewProj.copy(this._currViewProj);

    // Feed ambient music synthesizer
    this._telemetry.visualIntensity = frame.visualIntensity;
    this._telemetry.normalizedSpeed = frame.normalizedSpeed;
    this._telemetry.slopeDown = frame.slopeDown;
    this._telemetry.palettePhase = frame.palettePhase;
    this.callbacks.onFrame?.(this._telemetry);
  }

  private renderFrame(): void {
    if (this.isSoftwareGl || !this.composer) {
      this.renderer.render(this.scene, this.camera);
    } else {
      this.composer.render();
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);
    this.unbindEvents();

    this.horizonBackdrop.dispose();
    this.particleTunnel.dispose();
    this.tunnelPath.dispose();
    this.smearPass?.dispose();
    this.bloomPass?.dispose();
    this.composer?.dispose();
    this.renderer.dispose();

    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
