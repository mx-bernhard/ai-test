import * as THREE from 'three';

export interface TunnelSample {
  s: number;
  position: THREE.Vector3;
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  up: THREE.Vector3;
  radius: number;
  pitch: number;
  yaw: number;
  slopeDown: number; // -sin(pitch), positive when descending
  intensityZone: number; // 0..1 local luminous intensity of walls
  palettePhase: number; // continuous phase for color harmony
}

export interface TunnelFrameState {
  s: number;
  speed: number;
  normalizedSpeed: number; // 0..1
  slopeDown: number; // -0.25..0.90 (positive = downhill)
  visualIntensity: number; // 0..1 composite luminance & motion energy
  palettePhase: number;
  windowLength: number;
  bankAngle: number; // radians: >0 climbed up right wall (left curve), <0 climbed up left wall (right curve)
  position: THREE.Vector3; // centerline position
  cameraPosition: THREE.Vector3; // inertia-offset position riding along the tunnel wall
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  up: THREE.Vector3;
  rightBanked: THREE.Vector3;
  upBanked: THREE.Vector3;
  originShift: THREE.Vector3; // non-zero on frames when floating origin recentered
}

export const CURVE_TEX_WIDTH = 512;
export const CURVE_BEHIND_MARGIN = 30;
export const DEFAULT_DRAW_DISTANCE = 440;
export const MIN_DRAW_DISTANCE = 180;
export const MAX_DRAW_DISTANCE = 680;

const WORLD_UP = new THREE.Vector3(0, 1, 0);

/**
 * Smooth multi-harmonic pitch angle in radians.
 * Negative values slope downward through space; occasional mild crests allow
 * gravity to decelerate the viewer before tipping into the next steep dive.
 */
export function evaluatePitch(s: number): number {
  const macro = -0.42 + 0.34 * Math.sin(s * 0.0078 + 0.35);
  const medium =
    0.25 * Math.sin(s * 0.0195 - 1.05) + 0.13 * Math.cos(s * 0.034 + 0.7);
  const ripple = 0.055 * Math.sin(s * 0.061);
  return THREE.MathUtils.clamp(macro + medium + ripple, -1.06, 0.23);
}

/**
 * Continuous organic heading angle winding smoothly through space.
 */
export function evaluateYaw(s: number): number {
  return (
    1.75 * Math.sin(s * 0.0058) +
    0.92 * Math.cos(s * 0.0138 + 0.85) +
    0.46 * Math.sin(s * 0.0265 - 0.45) +
    0.16 * Math.cos(s * 0.049)
  );
}

/**
 * Organic breathing tunnel radius: widens into luminous caverns and narrows
 * into high-speed plunging chutes.
 */
export function evaluateRadius(s: number, slopeDown: number): number {
  const base =
    10.4 +
    2.3 * Math.sin(s * 0.0105 + 1.1) +
    1.05 * Math.cos(s * 0.0245 - 0.4);
  const chuteTighten = THREE.MathUtils.clamp(slopeDown, 0, 1) * 1.4;
  return THREE.MathUtils.clamp(base - chuteTighten, 6.8, 13.8);
}

/**
 * Spatial luminous intensity wave (0..1). Creates organic ebb and flow between
 * quiet deep-indigo passages and radiant glowing plasma corridors.
 */
export function evaluateIntensityZone(s: number, slopeDown: number): number {
  const slowWave = 0.5 + 0.5 * Math.sin(s * 0.0092 - 0.6);
  const medWave = 0.5 + 0.5 * Math.cos(s * 0.023 + 1.4);
  const shimmerWave = 0.5 + 0.5 * Math.sin(s * 0.047);
  const slopeBoost = THREE.MathUtils.clamp((slopeDown - 0.15) * 0.55, 0, 0.35);
  const raw = slowWave * 0.52 + medWave * 0.3 + shimmerWave * 0.18 + slopeBoost;
  return THREE.MathUtils.clamp(raw, 0.12, 1.0);
}

/**
 * Slowly evolving astronomical color harmony phase along the tunnel.
 */
export function evaluatePalettePhase(s: number): number {
  return s * 0.0038 + 0.25 * Math.sin(s * 0.0065);
}

function computeFrameAt(
  s: number,
  tangentOut: THREE.Vector3,
  rightOut: THREE.Vector3,
  upOut: THREE.Vector3
): { pitch: number; yaw: number; slopeDown: number } {
  const pitch = evaluatePitch(s);
  const yaw = evaluateYaw(s);
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);

  tangentOut.set(Math.sin(yaw) * cosP, sinP, -Math.cos(yaw) * cosP).normalize();
  rightOut.crossVectors(tangentOut, WORLD_UP).normalize();
  upOut.crossVectors(rightOut, tangentOut).normalize();

  return { pitch, yaw, slopeDown: -sinP };
}

/**
 * Maintains an infinite, floating-origin-stabilized 3D tunnel centerline and
 * gravity-driven speed physics, packed directly into a GPU DataTexture for
 * zero-CPU-per-particle shader evaluation across long draw distances.
 */
export class TunnelPath {
  public readonly curveTexture: THREE.DataTexture;
  private readonly texData: Float32Array;

  // Ring buffer large enough to hold MAX_DRAW_DISTANCE + behind margin + safety buffer
  private readonly sampleCount = MAX_DRAW_DISTANCE + CURVE_BEHIND_MARGIN + 32;
  private readonly samples: TunnelSample[] = [];
  private baseIndex = 0;

  // Configurable parameters
  public drawDistance = DEFAULT_DRAW_DISTANCE;
  public slopeAcceleration = 1.0; // multiplier 0..2.5
  public moveSpeed = 1.0; // multiplier 0.25..2.5

  // Dynamic motion state
  public s = 0;
  public speed = 22;
  private smoothedIntensity = 0.45;

  // Wall-climb centrifugal inertia state (pendulum angle phi around tunnel cross-section)
  // phi = 0: bottom of tunnel (-U)
  // phi > 0: forced to the right (+R) and climbing up the right wall (during a left curve)
  // phi < 0: forced to the left (-R) and climbing up the left wall (during a right curve)
  private bankAngle = 0;
  private bankVelocity = 0;

  // Scratch vectors (zero GC in loop)
  private readonly _tanA = new THREE.Vector3();
  private readonly _tanMid = new THREE.Vector3();
  private readonly _tanB = new THREE.Vector3();
  private readonly _rTmp = new THREE.Vector3();
  private readonly _uTmp = new THREE.Vector3();
  private readonly _shift = new THREE.Vector3();
  private readonly _interpPos = new THREE.Vector3();
  private readonly _interpTan = new THREE.Vector3();
  private readonly _interpRight = new THREE.Vector3();
  private readonly _interpUp = new THREE.Vector3();

  private readonly state: TunnelFrameState;

  constructor() {
    // 512 x 4 RGBA Float texture:
    // Row 0: pos.xyz, radius
    // Row 1: right.xyz, intensityZone
    // Row 2: up.xyz, palettePhase
    // Row 3: tangent.xyz, slopeDown
    this.texData = new Float32Array(CURVE_TEX_WIDTH * 4 * 4);
    this.curveTexture = new THREE.DataTexture(
      this.texData,
      CURVE_TEX_WIDTH,
      4,
      THREE.RGBAFormat,
      THREE.FloatType
    );
    this.curveTexture.minFilter = THREE.NearestFilter;
    this.curveTexture.magFilter = THREE.NearestFilter;
    this.curveTexture.wrapS = THREE.ClampToEdgeWrapping;
    this.curveTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.curveTexture.generateMipmaps = false;

    for (let i = 0; i < this.sampleCount; i++) {
      this.samples.push({
        s: 0,
        position: new THREE.Vector3(),
        tangent: new THREE.Vector3(0, 0, -1),
        right: new THREE.Vector3(1, 0, 0),
        up: new THREE.Vector3(0, 1, 0),
        radius: 10,
        pitch: 0,
        yaw: 0,
        slopeDown: 0,
        intensityZone: 0.5,
        palettePhase: 0,
      });
    }

    this.state = {
      s: 0,
      speed: this.speed,
      normalizedSpeed: 0.25,
      slopeDown: 0.3,
      visualIntensity: 0.45,
      palettePhase: 0,
      windowLength: this.windowLength,
      bankAngle: 0,
      position: new THREE.Vector3(),
      cameraPosition: new THREE.Vector3(),
      tangent: new THREE.Vector3(0, 0, -1),
      right: new THREE.Vector3(1, 0, 0),
      up: new THREE.Vector3(0, 1, 0),
      rightBanked: new THREE.Vector3(1, 0, 0),
      upBanked: new THREE.Vector3(0, 1, 0),
      originShift: new THREE.Vector3(),
    };

    this.s = CURVE_BEHIND_MARGIN + 2;
    this.baseIndex = 0;
    this.initializeSamples();
    this.packCurveTexture();
  }

  public get windowLength(): number {
    return this.drawDistance + CURVE_BEHIND_MARGIN;
  }

  public setParameters(
    drawDistance: number,
    slopeAcceleration: number,
    moveSpeed: number
  ): void {
    this.drawDistance = THREE.MathUtils.clamp(
      drawDistance,
      MIN_DRAW_DISTANCE,
      MAX_DRAW_DISTANCE
    );
    this.slopeAcceleration = THREE.MathUtils.clamp(slopeAcceleration, 0, 2.5);
    this.moveSpeed = THREE.MathUtils.clamp(moveSpeed, 0.25, 2.5);
  }

  private getSlot(worldIndex: number): TunnelSample {
    const slot =
      ((worldIndex % this.sampleCount) + this.sampleCount) % this.sampleCount;
    return this.samples[slot];
  }

  private writeSample(idx: number, pos: THREE.Vector3): void {
    const sample = this.getSlot(idx);
    sample.s = idx;
    sample.position.copy(pos);
    const { pitch, yaw, slopeDown } = computeFrameAt(
      idx,
      sample.tangent,
      sample.right,
      sample.up
    );
    sample.pitch = pitch;
    sample.yaw = yaw;
    sample.slopeDown = slopeDown;
    sample.radius = evaluateRadius(idx, slopeDown);
    sample.intensityZone = evaluateIntensityZone(idx, slopeDown);
    sample.palettePhase = evaluatePalettePhase(idx);
  }

  private integrateStep(fromIdx: number): void {
    const prev = this.getSlot(fromIdx);
    // Simpson RK-midpoint integration along unit arc-length ds = 1.0
    computeFrameAt(fromIdx, this._tanA, this._rTmp, this._uTmp);
    computeFrameAt(fromIdx + 0.5, this._tanMid, this._rTmp, this._uTmp);
    computeFrameAt(fromIdx + 1.0, this._tanB, this._rTmp, this._uTmp);

    const nextPos = this._interpPos
      .copy(prev.position)
      .addScaledVector(this._tanA, 1 / 6)
      .addScaledVector(this._tanMid, 4 / 6)
      .addScaledVector(this._tanB, 1 / 6);

    this.writeSample(fromIdx + 1, nextPos);
  }

  private initializeSamples(): void {
    this._interpPos.set(0, 0, 0);
    this.writeSample(0, this._interpPos);
    for (let i = 0; i < this.sampleCount - 1; i++) {
      this.integrateStep(i);
    }
  }

  private advanceWindowTo(targetBaseIndex: number): void {
    const prevHead = this.baseIndex + this.sampleCount - 1;
    const newHead = targetBaseIndex + this.sampleCount - 1;
    for (let idx = prevHead; idx < newHead; idx++) {
      this.integrateStep(idx);
    }
    this.baseIndex = targetBaseIndex;
  }

  private sampleAtArcLength(s: number): {
    slopeDown: number;
    intensityZone: number;
    palettePhase: number;
    radius: number;
  } {
    const clampedS = THREE.MathUtils.clamp(
      s,
      this.baseIndex,
      this.baseIndex + this.sampleCount - 2
    );
    const i0 = Math.floor(clampedS);
    const frac = clampedS - i0;
    const a = this.getSlot(i0);
    const b = this.getSlot(i0 + 1);

    this._interpPos.lerpVectors(a.position, b.position, frac);
    this._interpTan.lerpVectors(a.tangent, b.tangent, frac).normalize();
    this._interpRight.crossVectors(this._interpTan, WORLD_UP).normalize();
    this._interpUp.crossVectors(this._interpRight, this._interpTan).normalize();

    return {
      slopeDown: THREE.MathUtils.lerp(a.slopeDown, b.slopeDown, frac),
      intensityZone: THREE.MathUtils.lerp(a.intensityZone, b.intensityZone, frac),
      palettePhase: THREE.MathUtils.lerp(a.palettePhase, b.palettePhase, frac),
      radius: THREE.MathUtils.lerp(a.radius, b.radius, frac),
    };
  }

  /**
   * Advances gravity-driven motion by `dt` seconds, updates the sliding curve
   * window, stabilizes floating origin if needed, and packs the GPU texture.
   */
  public step(dt: number, cameraAngularSpeed: number): TunnelFrameState {
    const clampedDt = Math.min(dt, 0.05);

    // 1. Evaluate current local slope for gravity acceleration
    const curMetrics = this.sampleAtArcLength(this.s);
    const slopeDown = curMetrics.slopeDown;

    // Scale baseline speed envelope cleanly by user moveSpeed setting
    const speedScale = this.moveSpeed;
    const minSpeed = 9.5 * speedScale;
    const cruiseSpeed = 20.0 * speedScale;
    const maxSpeed = 68.0 * speedScale;

    // Gravity along slope + quadratic aerodynamic drag + smooth cruise equilibrium
    const gravityStrength = 34.0 * this.slopeAcceleration * speedScale;
    const gravityAccel = gravityStrength * slopeDown;

    // Normalize speed into baseline units for consistent drag behavior at any moveSpeed
    const speedNorm = this.speed / Math.max(speedScale, 0.05);
    const dragAccel =
      -0.0155 * speedNorm * Math.max(0, speedNorm - 7.5) * speedScale;

    // Gentle cruise pull (stronger when slopeAcceleration is low so zero-slope mode cruises cleanly)
    const cruisePullStrength =
      0.22 + (1.0 - Math.min(this.slopeAcceleration, 1.0)) * 1.65;
    const cruiseAccel = (cruiseSpeed - this.speed) * cruisePullStrength;

    // Soft floor buoyancy near minSpeed so crests feel weightless without stalling
    const floorThreshold = 13.5 * speedScale;
    const floorAssist =
      this.speed < floorThreshold ? (floorThreshold - this.speed) * 1.45 : 0.0;

    this.speed = THREE.MathUtils.clamp(
      this.speed +
        (gravityAccel + dragAccel + cruiseAccel + floorAssist) * clampedDt,
      minSpeed,
      maxSpeed
    );

    // 2. Advance arc length
    this.s += this.speed * clampedDt;

    // 3. Stream new tunnel segments ahead
    const desiredBase = Math.floor(this.s - CURVE_BEHIND_MARGIN);
    if (desiredBase > this.baseIndex) {
      this.advanceWindowTo(desiredBase);
    }

    // 4. Evaluate exact camera position & frame
    const finalMetrics = this.sampleAtArcLength(this.s);

    // 5. Floating-origin recentering to keep float32 coordinates crisp forever
    this._shift.set(0, 0, 0);
    if (this._interpPos.lengthSq() > 450 * 450) {
      this._shift.copy(this._interpPos);
      for (let i = 0; i < this.sampleCount; i++) {
        this.samples[i].position.sub(this._shift);
      }
      this._interpPos.set(0, 0, 0);
    }

    // 6. Compute perceived visual intensity ahead of camera
    let lookaheadLum = 0;
    let weightSum = 0;
    let curvatureEnergy = 0;
    const baseTanX = this._interpTan.x;
    const baseTanY = this._interpTan.y;
    const baseTanZ = this._interpTan.z;

    for (let stepIdx = 1; stepIdx <= 8; stepIdx++) {
      const aheadS = this.s + stepIdx * 10;
      const idx = Math.min(
        Math.floor(aheadS),
        this.baseIndex + this.sampleCount - 2
      );
      const sample = this.getSlot(idx);
      const w = 1.0 / (0.65 + stepIdx * 0.45);
      lookaheadLum += sample.intensityZone * w;
      weightSum += w;

      const dot =
        baseTanX * sample.tangent.x +
        baseTanY * sample.tangent.y +
        baseTanZ * sample.tangent.z;
      curvatureEnergy += (1.0 - THREE.MathUtils.clamp(dot, -1, 1)) * w;
    }

    const avgLum = lookaheadLum / weightSum;
    const normSpeed = THREE.MathUtils.clamp((this.speed - 9.0) / 56.0, 0, 1);
    const curveFactor = THREE.MathUtils.clamp(curvatureEnergy * 1.1, 0, 0.35);
    const angularEnergy = THREE.MathUtils.clamp(cameraAngularSpeed * 0.14, 0, 0.2);

    const rawVisualIntensity = THREE.MathUtils.clamp(
      avgLum * 0.5 + normSpeed * 0.42 + curveFactor * 0.22 + angularEnergy,
      0.05,
      1.0
    );

    this.smoothedIntensity = THREE.MathUtils.damp(
      this.smoothedIntensity,
      rawVisualIntensity,
      2.6,
      clampedDt
    );

    // 7. Integrate centrifugal wall-climb inertia (bobsled / curved-tube pendulum physics)
    // Exact horizontal curvature kappa_R = (dT/ds) · R:
    //   Left curve  => kappa_R < 0 => centrifugal accel (-v^2 * kappa_R) > 0 => climbs UP RIGHT wall (phi > 0)
    //   Right curve => kappa_R > 0 => centrifugal accel (-v^2 * kappa_R) < 0 => climbs UP LEFT wall (phi < 0)
    computeFrameAt(this.s - 0.5, this._tanA, this._rTmp, this._uTmp);
    computeFrameAt(this.s + 0.5, this._tanB, this._rTmp, this._uTmp);
    const curvatureRight =
      (this._tanB.x - this._tanA.x) * this._interpRight.x +
      (this._tanB.y - this._tanA.y) * this._interpRight.y +
      (this._tanB.z - this._tanA.z) * this._interpRight.z;

    const rawCentrifugal = -this.speed * this.speed * curvatureRight;
    // Soft asymptotic ceiling keeps extreme 2.5x speed settings smooth and physically responsive
    const centrifugalAccel =
      rawCentrifugal / (1.0 + Math.abs(rawCentrifugal) * 0.0055);

    const cosPitch = Math.sqrt(
      Math.max(0.15, 1.0 - finalMetrics.slopeDown * finalMetrics.slopeDown)
    );
    const gravityPerp = 24.0 * cosPitch;
    const effectiveRadius = 6.2;
    const angularDamping = 2.65;

    // Second-order ODE with inertia: d²phi/dt² = (a_c * cos(phi) - g_perp * sin(phi)) / r_eff - c * dphi/dt
    const angularAccel =
      (centrifugalAccel * Math.cos(this.bankAngle) -
        gravityPerp * Math.sin(this.bankAngle)) /
        effectiveRadius -
      angularDamping * this.bankVelocity;

    this.bankVelocity += angularAccel * clampedDt;
    this.bankAngle += this.bankVelocity * clampedDt;

    // Softly bound climb angle (~±78°) so camera stays thrillingly banked without inverting
    const maxBank = 1.36;
    if (this.bankAngle > maxBank) {
      this.bankAngle = maxBank;
      if (this.bankVelocity > 0) this.bankVelocity *= -0.15;
    } else if (this.bankAngle < -maxBank) {
      this.bankAngle = -maxBank;
      if (this.bankVelocity < 0) this.bankVelocity *= -0.15;
    }

    const sinPhi = Math.sin(this.bankAngle);
    const cosPhi = Math.cos(this.bankAngle);

    // Camera rides along the inner wall surface (46% of tunnel radius out from centerline)
    const rideRadius = finalMetrics.radius * 0.46;
    this.state.cameraPosition
      .copy(this._interpPos)
      .addScaledVector(this._interpRight, sinPhi * rideRadius)
      .addScaledVector(this._interpUp, -cosPhi * rideRadius);

    // Surface-aligned banked basis: camera "up" points inward from the wall toward tunnel center
    this.state.rightBanked
      .copy(this._interpRight)
      .multiplyScalar(cosPhi)
      .addScaledVector(this._interpUp, sinPhi)
      .normalize();

    this.state.upBanked
      .copy(this._interpRight)
      .multiplyScalar(-sinPhi)
      .addScaledVector(this._interpUp, cosPhi)
      .normalize();

    // 8. Pack GPU curve DataTexture across active drawDistance
    this.packCurveTexture();

    // 9. Populate state snapshot
    this.state.s = this.s;
    this.state.speed = this.speed;
    this.state.normalizedSpeed = normSpeed;
    this.state.slopeDown = finalMetrics.slopeDown;
    this.state.visualIntensity = this.smoothedIntensity;
    this.state.palettePhase = finalMetrics.palettePhase;
    this.state.windowLength = this.windowLength;
    this.state.bankAngle = this.bankAngle;
    this.state.position.copy(this._interpPos);
    this.state.tangent.copy(this._interpTan);
    this.state.right.copy(this._interpRight);
    this.state.up.copy(this._interpUp);
    this.state.originShift.copy(this._shift);

    return this.state;
  }

  private packCurveTexture(): void {
    const sStart = this.s - CURVE_BEHIND_MARGIN;
    const winLen = this.windowLength;
    const rowStride = CURVE_TEX_WIDTH * 4;
    const data = this.texData;

    for (let x = 0; x < CURVE_TEX_WIDTH; x++) {
      const targetS = sStart + (x / (CURVE_TEX_WIDTH - 1)) * winLen;
      const clampedS = THREE.MathUtils.clamp(
        targetS,
        this.baseIndex,
        this.baseIndex + this.sampleCount - 2
      );
      const i0 = Math.floor(clampedS);
      const frac = clampedS - i0;
      const a = this.getSlot(i0);
      const b = this.getSlot(i0 + 1);

      const off0 = x * 4;
      const off1 = rowStride + off0;
      const off2 = rowStride * 2 + off0;
      const off3 = rowStride * 3 + off0;

      // Row 0: position.xyz, radius
      data[off0] = a.position.x + (b.position.x - a.position.x) * frac;
      data[off0 + 1] = a.position.y + (b.position.y - a.position.y) * frac;
      data[off0 + 2] = a.position.z + (b.position.z - a.position.z) * frac;
      data[off0 + 3] = a.radius + (b.radius - a.radius) * frac;

      // Row 1: right.xyz, intensityZone
      data[off1] = a.right.x + (b.right.x - a.right.x) * frac;
      data[off1 + 1] = a.right.y + (b.right.y - a.right.y) * frac;
      data[off1 + 2] = a.right.z + (b.right.z - a.right.z) * frac;
      data[off1 + 3] =
        a.intensityZone + (b.intensityZone - a.intensityZone) * frac;

      // Row 2: up.xyz, palettePhase
      data[off2] = a.up.x + (b.up.x - a.up.x) * frac;
      data[off2 + 1] = a.up.y + (b.up.y - a.up.y) * frac;
      data[off2 + 2] = a.up.z + (b.up.z - a.up.z) * frac;
      data[off2 + 3] =
        a.palettePhase + (b.palettePhase - a.palettePhase) * frac;

      // Row 3: tangent.xyz, slopeDown
      data[off3] = a.tangent.x + (b.tangent.x - a.tangent.x) * frac;
      data[off3 + 1] = a.tangent.y + (b.tangent.y - a.tangent.y) * frac;
      data[off3 + 2] = a.tangent.z + (b.tangent.z - a.tangent.z) * frac;
      data[off3 + 3] = a.slopeDown + (b.slopeDown - a.slopeDown) * frac;
    }

    this.curveTexture.needsUpdate = true;
  }

  public dispose(): void {
    this.curveTexture.dispose();
  }
}
