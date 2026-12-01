/**
 * Real-time procedural Web Audio ambient music synthesizer that reacts
 * organically to the tunnel's visual intensity, gravitational descent speed,
 * and downward slope. Zero external audio assets.
 */

export interface AmbientTelemetry {
  visualIntensity: number; // 0..1
  normalizedSpeed: number; // 0..1
  slopeDown: number; // ~ -0.25..0.90
  palettePhase: number;
}

// Spacious D Lydian / Dmaj9 chord voicings (Hz) for cinematic space-ambient drift
const CHORD_VOICINGS: number[][] = [
  [73.42, 146.83, 220.0, 277.18, 329.63], // Dmaj9 (D2, D3, A3, C#4, E4)
  [69.3, 138.59, 220.0, 246.94, 329.63],  // Aadd9/C# (C#2, C#3, A3, B3, E4)
  [61.74, 146.83, 220.0, 293.66, 369.99], // Bm11 (B1, D3, A3, D4, F#4)
  [98.0, 146.83, 207.65, 246.94, 369.99], // Gmaj9#11 (G2, D3, G#3/Ab, B3, F#4) -> luminous Lydian color
  [82.41, 164.81, 246.94, 293.66, 369.99], // Em9 (E2, E3, B3, D4, F#4)
  [73.42, 146.83, 220.0, 329.63, 440.0],  // Dsus2 wide (D2, D3, A3, E4, A4)
];

// Pentatonic / Lydian crystalline chime frequencies
const CHIME_SCALE: number[] = [
  293.66, // D4
  329.63, // E4
  369.99, // F#4
  440.0,  // A4
  493.88, // B4
  554.37, // C#5
  587.33, // D5
  659.25, // E5
  739.99, // F#5
  880.0,  // A5
  987.77, // B5
  1174.66, // D6
];

function createHallImpulseResponse(
  ctx: AudioContext,
  durationSec = 4.6,
  decay = 2.8
): AudioBuffer {
  const sampleRate = ctx.sampleRate;
  const length = Math.floor(sampleRate * durationSec);
  const impulse = ctx.createBuffer(2, length, sampleRate);

  for (let ch = 0; ch < 2; ch++) {
    const channelData = impulse.getChannelData(ch);
    let lp = 0;
    for (let i = 0; i < length; i++) {
      const t = i / length;
      const env = Math.pow(1 - t, decay);
      // Softly filtered white noise -> lush velvety cathedral tail
      const white = Math.random() * 2 - 1;
      lp = lp * 0.78 + white * 0.22;
      // Gentle stereo early reflection shimmer
      const early = i < sampleRate * 0.09 ? Math.sin(i * 0.015 + ch * 1.4) * 0.08 : 0;
      channelData[i] = (lp * 0.85 + early) * env;
    }
  }
  return impulse;
}

function createPinkNoiseBuffer(ctx: AudioContext, durationSec = 4.0): AudioBuffer {
  const sampleRate = ctx.sampleRate;
  const length = Math.floor(sampleRate * durationSec);
  const buffer = ctx.createBuffer(2, length, sampleRate);

  for (let ch = 0; ch < 2; ch++) {
    const out = buffer.getChannelData(ch);
    let b0 = 0,
      b1 = 0,
      b2 = 0,
      b3 = 0,
      b4 = 0,
      b5 = 0,
      b6 = 0;
    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.045;
      b6 = white * 0.115926;
    }
  }
  return buffer;
}

interface PadVoice {
  oscA: OscillatorNode;
  oscB: OscillatorNode;
  panner: StereoPannerNode;
  gain: GainNode;
}

export class AmbientEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private padFilter: BiquadFilterNode | null = null;
  private padGain: GainNode | null = null;
  private shimmerGain: GainNode | null = null;
  private shimmerFilter: BiquadFilterNode | null = null;
  private subOsc: OscillatorNode | null = null;
  private subFifthOsc: OscillatorNode | null = null;
  private subGain: GainNode | null = null;
  private windFilter: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;
  private reverbSend: GainNode | null = null;
  private delaySend: GainNode | null = null;

  private padVoices: PadVoice[] = [];
  private shimmerOscs: OscillatorNode[] = [];

  private isInitialized = false;
  private isMuted = false;
  private chordIndex = 0;
  private chordTimer = 0;
  private chimeTimer = 0.8;
  private lastChimeNoteIdx = 3;

  public get active(): boolean {
    return this.isInitialized && !this.isMuted && this.ctx?.state === 'running';
  }

  public get muted(): boolean {
    return this.isMuted;
  }

  public async unlockAndStart(): Promise<boolean> {
    if (!this.isInitialized) {
      this.setupGraph();
    }
    if (!this.ctx || !this.masterGain) return false;

    if (this.ctx.state === 'suspended') {
      try {
        await this.ctx.resume();
      } catch {
        return false;
      }
    }

    if (!this.isMuted) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(0.72, now, 0.85);
    }

    return this.ctx.state === 'running';
  }

  public async toggleMute(): Promise<boolean> {
    if (!this.isInitialized) {
      this.isMuted = false;
      await this.unlockAndStart();
      return !this.isMuted;
    }

    if (!this.ctx || !this.masterGain) return false;

    this.isMuted = !this.isMuted;
    if (!this.isMuted && this.ctx.state === 'suspended') {
      try {
        await this.ctx.resume();
      } catch {
        // ignore
      }
    }

    const now = this.ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(this.isMuted ? 0.0001 : 0.72, now, 0.25);

    return !this.isMuted;
  }

  private setupGraph(): void {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    // Master limiter + output gain
    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -14;
    compressor.knee.value = 18;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.015;
    compressor.release.value = 0.25;

    const masterGain = ctx.createGain();
    masterGain.gain.value = 0.0001;
    compressor.connect(masterGain);
    masterGain.connect(ctx.destination);
    this.masterGain = masterGain;

    // Lush 4.6-second stereo hall convolution reverb
    const convolver = ctx.createConvolver();
    convolver.buffer = createHallImpulseResponse(ctx, 4.6, 2.75);
    const reverbReturn = ctx.createGain();
    reverbReturn.gain.value = 0.82;
    const reverbSend = ctx.createGain();
    reverbSend.gain.value = 1.0;
    reverbSend.connect(convolver);
    convolver.connect(reverbReturn);
    reverbReturn.connect(compressor);
    this.reverbSend = reverbSend;

    // Ping-pong dotted stereo echo for shimmering chimes
    const delayL = ctx.createDelay(1.5);
    const delayR = ctx.createDelay(1.5);
    delayL.delayTime.value = 0.42;
    delayR.delayTime.value = 0.63;
    const fbL = ctx.createGain();
    const fbR = ctx.createGain();
    fbL.gain.value = 0.42;
    fbR.gain.value = 0.38;
    const delayFilter = ctx.createBiquadFilter();
    delayFilter.type = 'lowpass';
    delayFilter.frequency.value = 2200;
    const panL = ctx.createStereoPanner();
    const panR = ctx.createStereoPanner();
    panL.pan.value = -0.65;
    panR.pan.value = 0.65;

    const delaySend = ctx.createGain();
    delaySend.gain.value = 0.5;
    delaySend.connect(delayL);
    delayL.connect(delayFilter);
    delayFilter.connect(panL);
    panL.connect(reverbSend);
    panL.connect(compressor);

    delayFilter.connect(fbL);
    fbL.connect(delayR);
    delayR.connect(panR);
    panR.connect(reverbSend);
    panR.connect(compressor);
    delayR.connect(fbR);
    fbR.connect(delayL);
    this.delaySend = delaySend;

    // 1. Evolving polyphonic pad choir (5 detuned stereo voices)
    const padFilter = ctx.createBiquadFilter();
    padFilter.type = 'lowpass';
    padFilter.frequency.value = 480;
    padFilter.Q.value = 1.1;

    const padGain = ctx.createGain();
    padGain.gain.value = 0.16;

    padFilter.connect(padGain);
    padGain.connect(compressor);
    padGain.connect(reverbSend);
    this.padFilter = padFilter;
    this.padGain = padGain;

    // Slow organic breath LFO on pad filter
    const breathLfo = ctx.createOscillator();
    breathLfo.type = 'sine';
    breathLfo.frequency.value = 0.085;
    const breathDepth = ctx.createGain();
    breathDepth.gain.value = 95;
    breathLfo.connect(breathDepth);
    breathDepth.connect(padFilter.frequency);
    breathLfo.start();

    const initialChord = CHORD_VOICINGS[0];
    const pans = [-0.55, -0.25, 0.0, 0.28, 0.58];
    for (let i = 0; i < initialChord.length; i++) {
      const freq = initialChord[i];
      const oscA = ctx.createOscillator();
      const oscB = ctx.createOscillator();
      oscA.type = i === 0 ? 'triangle' : 'sawtooth';
      oscB.type = 'sine';
      oscA.frequency.value = freq;
      oscB.frequency.value = freq * 1.0038; // silky chorus detune

      const vGain = ctx.createGain();
      vGain.gain.value = i === 0 ? 0.26 : 0.14;

      const panner = ctx.createStereoPanner();
      panner.pan.value = pans[i];

      oscA.connect(vGain);
      oscB.connect(vGain);
      vGain.connect(panner);
      panner.connect(padFilter);

      oscA.start();
      oscB.start();
      this.padVoices.push({ oscA, oscB, panner, gain: vGain });
    }

    // 2. High-register luminous shimmer choir (blooms with visual intensity)
    const shimmerFilter = ctx.createBiquadFilter();
    shimmerFilter.type = 'bandpass';
    shimmerFilter.frequency.value = 1350;
    shimmerFilter.Q.value = 0.7;

    const shimmerGain = ctx.createGain();
    shimmerGain.gain.value = 0.005;

    shimmerFilter.connect(shimmerGain);
    shimmerGain.connect(reverbSend);
    this.shimmerFilter = shimmerFilter;
    this.shimmerGain = shimmerGain;

    const shimmerFreqs = [587.33, 880.0, 1108.73]; // D5, A5, C#6
    shimmerFreqs.forEach((f, idx) => {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = f;
      const p = ctx.createStereoPanner();
      p.pan.value = (idx - 1) * 0.6;
      const g = ctx.createGain();
      g.gain.value = 0.16;
      osc.connect(g);
      g.connect(p);
      p.connect(shimmerFilter);
      osc.start();
      this.shimmerOscs.push(osc);
    });

    // 3. Deep gravity sub-harmonic drone
    const subFilter = ctx.createBiquadFilter();
    subFilter.type = 'lowpass';
    subFilter.frequency.value = 125;

    const subGain = ctx.createGain();
    subGain.gain.value = 0.14;

    const subOsc = ctx.createOscillator();
    subOsc.type = 'sine';
    subOsc.frequency.value = 36.71; // D1

    const subFifthOsc = ctx.createOscillator();
    subFifthOsc.type = 'triangle';
    subFifthOsc.frequency.value = 55.0; // A1

    const fifthMix = ctx.createGain();
    fifthMix.gain.value = 0.32;

    subOsc.connect(subFilter);
    subFifthOsc.connect(fifthMix);
    fifthMix.connect(subFilter);
    subFilter.connect(subGain);
    subGain.connect(compressor);

    subOsc.start();
    subFifthOsc.start();
    this.subOsc = subOsc;
    this.subFifthOsc = subFifthOsc;
    this.subGain = subGain;

    // 4. Stereo cosmic velocity rush (soft filtered pink noise)
    const noiseSource = ctx.createBufferSource();
    noiseSource.buffer = createPinkNoiseBuffer(ctx, 4.0);
    noiseSource.loop = true;

    const windFilter = ctx.createBiquadFilter();
    windFilter.type = 'bandpass';
    windFilter.frequency.value = 260;
    windFilter.Q.value = 0.85;

    const windGain = ctx.createGain();
    windGain.gain.value = 0.025;

    noiseSource.connect(windFilter);
    windFilter.connect(windGain);
    windGain.connect(reverbSend);
    windGain.connect(compressor);
    noiseSource.start();

    this.windFilter = windFilter;
    this.windGain = windGain;
    this.isInitialized = true;
  }

  /**
   * Called each render frame to smoothly modulate synthesis parameters from
   * the tunnel's real-time visual intensity and gravitational descent.
   */
  public update(dt: number, telemetry: AmbientTelemetry): void {
    if (!this.isInitialized || !this.ctx || this.ctx.state !== 'running') {
      return;
    }

    const now = this.ctx.currentTime;
    const clampedDt = Math.min(dt, 0.1);
    const intensity = Math.max(0, Math.min(1, telemetry.visualIntensity));
    const speed = Math.max(0, Math.min(1, telemetry.normalizedSpeed));
    const dive = Math.max(0, Math.min(1, telemetry.slopeDown));

    // 1. Modulate harmonic pad brilliance & warmth with visual intensity
    if (this.padFilter && this.padGain) {
      const targetCutoff = 230 + Math.pow(intensity, 1.55) * 2350 + speed * 380;
      this.padFilter.frequency.setTargetAtTime(targetCutoff, now, 0.22);
      const targetPadVol = 0.12 + intensity * 0.14;
      this.padGain.gain.setTargetAtTime(targetPadVol, now, 0.25);
    }

    // 2. Luminous high shimmer swells dramatically in radiant tunnel corridors
    if (this.shimmerGain && this.shimmerFilter) {
      const shimmerAmount = Math.max(0, (intensity - 0.22) / 0.78);
      const targetShimmerGain = Math.pow(shimmerAmount, 1.8) * 0.13;
      this.shimmerGain.gain.setTargetAtTime(targetShimmerGain, now, 0.35);
      this.shimmerFilter.frequency.setTargetAtTime(
        950 + intensity * 1450,
        now,
        0.3
      );
    }

    // 3. Gravity sub-drone deepens during steep downward plunges
    if (this.subGain) {
      const targetSub = 0.11 + dive * 0.11 + speed * 0.06;
      this.subGain.gain.setTargetAtTime(targetSub, now, 0.3);
    }

    // 4. Velocity rush air sweeps subtly with speed & motion smear
    if (this.windFilter && this.windGain) {
      const targetWindFreq = 190 + speed * 620 + intensity * 260;
      const targetWindGain = 0.014 + speed * 0.068 + intensity * 0.025;
      this.windFilter.frequency.setTargetAtTime(targetWindFreq, now, 0.2);
      this.windGain.gain.setTargetAtTime(targetWindGain, now, 0.24);
    }

    // 5. Evolve chord voicing smoothly every ~15 seconds
    this.chordTimer += clampedDt * (0.85 + intensity * 0.45);
    if (this.chordTimer >= 15.0) {
      this.chordTimer = 0;
      this.chordIndex = (this.chordIndex + 1) % CHORD_VOICINGS.length;
      this.transitionChord(CHORD_VOICINGS[this.chordIndex], now);
    }

    // 6. Generative crystalline glass chimes triggered by visual intensity
    this.chimeTimer -= clampedDt * (0.45 + intensity * 1.9 + speed * 0.7);
    if (this.chimeTimer <= 0 && !this.isMuted) {
      this.triggerGlassChime(intensity, speed, now);
      // Sparse in quiet dark tunnels, sparkling clusters in intense luminous zones
      const baseInterval = 3.2 - intensity * 2.25;
      this.chimeTimer = Math.max(0.38, baseInterval * (0.65 + Math.random() * 0.75));
    }
  }

  private transitionChord(voicing: number[], now: number): void {
    for (let i = 0; i < this.padVoices.length; i++) {
      const voice = this.padVoices[i];
      const freq = voicing[i % voicing.length];
      voice.oscA.frequency.setTargetAtTime(freq, now, 1.45);
      voice.oscB.frequency.setTargetAtTime(freq * 1.0038, now, 1.45);
    }
    if (this.subOsc && this.subFifthOsc) {
      const rootSub = voicing[0] * 0.5;
      this.subOsc.frequency.setTargetAtTime(rootSub, now, 1.6);
      this.subFifthOsc.frequency.setTargetAtTime(rootSub * 1.5, now, 1.6);
    }
    if (this.shimmerOscs.length >= 3) {
      this.shimmerOscs[0].frequency.setTargetAtTime(voicing[1] * 4, now, 1.8);
      this.shimmerOscs[1].frequency.setTargetAtTime(voicing[2] * 4, now, 1.8);
      this.shimmerOscs[2].frequency.setTargetAtTime(voicing[3] * 4, now, 1.8);
    }
  }

  private triggerGlassChime(intensity: number, speed: number, now: number): void {
    if (!this.ctx || !this.reverbSend || !this.delaySend) return;
    const ctx = this.ctx;

    // Pick harmonic scale degree biased higher as visual intensity rises
    const maxIdx = Math.min(
      CHIME_SCALE.length - 1,
      Math.floor(4 + intensity * (CHIME_SCALE.length - 4))
    );
    const minIdx = intensity > 0.65 ? 3 : 0;
    let noteIdx = minIdx + Math.floor(Math.random() * (maxIdx - minIdx + 1));
    if (noteIdx === this.lastChimeNoteIdx) {
      noteIdx = (noteIdx + 2) % (maxIdx + 1);
    }
    this.lastChimeNoteIdx = noteIdx;
    const freq = CHIME_SCALE[noteIdx];

    // Gentle bell-like harmonic pair (fundamental + quiet 2x overtone)
    const osc = ctx.createOscillator();
    const overtone = ctx.createOscillator();
    osc.type = 'sine';
    overtone.type = 'sine';
    osc.frequency.value = freq;
    overtone.frequency.value = freq * 2.002;

    const env = ctx.createGain();
    const overtoneGain = ctx.createGain();
    overtoneGain.gain.value = 0.12 + intensity * 0.22;

    const peakGain = (0.028 + intensity * 0.055) * (0.75 + Math.random() * 0.45);
    const attack = 0.045 + (1 - speed) * 0.09;
    const release = 2.4 + (1 - intensity) * 1.8;

    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peakGain, now + attack);
    env.gain.exponentialRampToValueAtTime(0.0001, now + attack + release);

    const panner = ctx.createStereoPanner();
    panner.pan.value = (Math.random() * 2 - 1) * 0.75;

    osc.connect(env);
    overtone.connect(overtoneGain);
    overtoneGain.connect(env);
    env.connect(panner);
    panner.connect(this.reverbSend);
    panner.connect(this.delaySend);

    osc.start(now);
    overtone.start(now);
    const stopAt = now + attack + release + 0.15;
    osc.stop(stopAt);
    overtone.stop(stopAt);
  }

  public dispose(): void {
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    this.padVoices = [];
    this.shimmerOscs = [];
    this.isInitialized = false;
  }
}
