import { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  RotateCcw,
  SlidersHorizontal,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { AmbientEngine } from './audio/AmbientEngine';
import {
  DEFAULT_TUNNEL_SETTINGS,
  TunnelExperience,
  TunnelSettings,
} from './tunnel/TunnelExperience';
import {
  MAX_DRAW_DISTANCE,
  MIN_DRAW_DISTANCE,
} from './tunnel/tunnelPath';

export default function App() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const experienceRef = useRef<TunnelExperience | null>(null);
  const audioRef = useRef<AmbientEngine | null>(null);

  const [audioEnabled, setAudioEnabled] = useState(false);
  const [hintVisible, setHintVisible] = useState(true);
  const [contextLost, setContextLost] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(true);
  const [settings, setSettings] = useState<TunnelSettings>(
    DEFAULT_TUNNEL_SETTINGS
  );

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const ambient = new AmbientEngine();
    audioRef.current = ambient;

    let lastFrameTime = performance.now();

    const experience = new TunnelExperience(container, {
      onFrame: (telemetry) => {
        const now = performance.now();
        const dt = Math.max(0.001, (now - lastFrameTime) / 1000);
        lastFrameTime = now;
        ambient.update(dt, telemetry);
      },
      onUserInteract: () => {
        setHintVisible(false);
        if (!ambient.muted) {
          ambient.unlockAndStart().then((running) => {
            if (running) setAudioEnabled(true);
          });
        }
      },
      onContextLost: (lost) => {
        setContextLost(lost);
      },
    });
    experienceRef.current = experience;

    const fadeTimer = window.setTimeout(() => {
      setHintVisible(false);
    }, 9000);

    const onKeyToggle = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && target.tagName === 'INPUT') return;
      if (e.key === 'h' || e.key === 'H') {
        setSettingsOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyToggle);

    return () => {
      window.clearTimeout(fadeTimer);
      window.removeEventListener('keydown', onKeyToggle);
      experience.dispose();
      experienceRef.current = null;
      ambient.dispose();
      audioRef.current = null;
    };
  }, []);

  // Push live settings changes directly to the Three.js simulation without recreating WebGL
  useEffect(() => {
    experienceRef.current?.updateSettings(settings);
  }, [settings]);

  const handleToggleAudio = async () => {
    const ambient = audioRef.current;
    if (!ambient) return;
    setHintVisible(false);
    const active = await ambient.toggleMute();
    setAudioEnabled(active);
  };

  const updateSetting = <K extends keyof TunnelSettings>(
    key: K,
    value: TunnelSettings[K]
  ) => {
    setSettings((prev) => ({ ...prev, [key]: value }));
  };

  const handleResetSettings = () => {
    setSettings(DEFAULT_TUNNEL_SETTINGS);
  };

  const isDefault =
    settings.particleDensity === DEFAULT_TUNNEL_SETTINGS.particleDensity &&
    settings.drawDistance === DEFAULT_TUNNEL_SETTINGS.drawDistance &&
    settings.slopeAcceleration === DEFAULT_TUNNEL_SETTINGS.slopeAcceleration &&
    settings.moveSpeed === DEFAULT_TUNNEL_SETTINGS.moveSpeed;

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-[#020308]">
      {/* Isolated WebGL canvas mount — never recreated on React UI updates */}
      <div
        ref={mountRef}
        className="h-full w-full"
        aria-label="Endless glowing particle tunnel. Drag or use arrow keys to orient the camera."
      />

      {/* Graceful WebGL context-loss fallback */}
      {contextLost && (
        <div className="pointer-events-none fixed inset-0 z-20 flex items-center justify-center bg-[#020308]/95 px-6 text-center">
          <p className="font-display text-sm tracking-wide text-slate-300">
            Restoring graphics context...
          </p>
        </div>
      )}

      {/* Whisper-quiet orientation & sound cue that fades away after interaction */}
      <div
        className={`pointer-events-none fixed top-6 left-1/2 z-10 -translate-x-1/2 transition-opacity duration-1000 ${
          hintVisible ? 'opacity-80' : 'opacity-0'
        }`}
        aria-hidden={!hintVisible}
      >
        <p className="whitespace-nowrap font-display text-xs tracking-[0.12em] text-slate-300/85">
          Drag to look around · Click for ambient sound
        </p>
      </div>

      {/* Collapsible bottom-center settings dock (solid dark surface, zero backdrop-blur over WebGL) */}
      <section
        aria-label="Tunnel settings"
        onPointerDown={(e) => e.stopPropagation()}
        className="fixed bottom-4 left-1/2 z-10 flex w-[min(680px,calc(100vw-6rem))] -translate-x-1/2 flex-col items-center"
      >
        <button
          type="button"
          onClick={() => setSettingsOpen((prev) => !prev)}
          aria-expanded={settingsOpen}
          className={`flex items-center gap-2 border border-white/12 bg-[#070a14]/92 px-3.5 py-1.5 text-xs font-medium text-slate-200 transition-colors duration-150 hover:border-white/25 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-pink-400 whitespace-nowrap shrink-0 ${
            settingsOpen ? 'rounded-t-lg border-b-0' : 'rounded-lg'
          }`}
        >
          <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" strokeWidth={1.75} />
          <span>{settingsOpen ? 'Hide settings' : 'Settings'}</span>
          {settingsOpen ? (
            <ChevronDown className="h-3.5 w-3.5 text-slate-400" strokeWidth={1.75} />
          ) : (
            <ChevronUp className="h-3.5 w-3.5 text-slate-400" strokeWidth={1.75} />
          )}
        </button>

        {settingsOpen && (
          <div className="w-full rounded-xl border border-white/12 bg-[#070a14]/92 px-5 py-4 shadow-2xl">
            <div className="grid grid-cols-1 gap-x-7 gap-y-3.5 sm:grid-cols-2">
              {/* 1. Amount of particles */}
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="setting-particles" className="text-slate-300">
                    Particles
                  </label>
                  <span className="font-mono tabular-nums text-slate-400">
                    {Math.round(settings.particleDensity * 100)}%
                  </span>
                </div>
                <input
                  id="setting-particles"
                  type="range"
                  min={0.25}
                  max={2.0}
                  step={0.05}
                  value={settings.particleDensity}
                  onChange={(e) =>
                    updateSetting('particleDensity', parseFloat(e.target.value))
                  }
                  className="tunnel-slider"
                />
              </div>

              {/* 2. Draw distance */}
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="setting-distance" className="text-slate-300">
                    Draw distance
                  </label>
                  <span className="font-mono tabular-nums text-slate-400">
                    {Math.round(settings.drawDistance)} m
                  </span>
                </div>
                <input
                  id="setting-distance"
                  type="range"
                  min={MIN_DRAW_DISTANCE}
                  max={MAX_DRAW_DISTANCE}
                  step={10}
                  value={settings.drawDistance}
                  onChange={(e) =>
                    updateSetting('drawDistance', parseFloat(e.target.value))
                  }
                  className="tunnel-slider"
                />
              </div>

              {/* 3. Amount of acceleration by slope */}
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="setting-slope" className="text-slate-300">
                    Slope acceleration
                  </label>
                  <span className="font-mono tabular-nums text-slate-400">
                    {settings.slopeAcceleration.toFixed(2)}×
                  </span>
                </div>
                <input
                  id="setting-slope"
                  type="range"
                  min={0}
                  max={2.5}
                  step={0.05}
                  value={settings.slopeAcceleration}
                  onChange={(e) =>
                    updateSetting(
                      'slopeAcceleration',
                      parseFloat(e.target.value)
                    )
                  }
                  className="tunnel-slider"
                />
              </div>

              {/* 4. General moving speed */}
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="setting-speed" className="text-slate-300">
                    Moving speed
                  </label>
                  <span className="font-mono tabular-nums text-slate-400">
                    {settings.moveSpeed.toFixed(2)}×
                  </span>
                </div>
                <input
                  id="setting-speed"
                  type="range"
                  min={0.25}
                  max={2.5}
                  step={0.05}
                  value={settings.moveSpeed}
                  onChange={(e) =>
                    updateSetting('moveSpeed', parseFloat(e.target.value))
                  }
                  className="tunnel-slider"
                />
              </div>
            </div>

            {!isDefault && (
              <div className="mt-3 flex justify-end border-t border-white/8 pt-2.5">
                <button
                  type="button"
                  onClick={handleResetSettings}
                  className="flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs text-slate-300 transition-colors hover:bg-white/8 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-pink-400 whitespace-nowrap shrink-0"
                >
                  <RotateCcw className="h-3 w-3" strokeWidth={1.75} />
                  <span>Reset defaults</span>
                </button>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Discreet sound unlock / mute button */}
      <button
        type="button"
        onClick={handleToggleAudio}
        onPointerDown={(e) => e.stopPropagation()}
        aria-label={audioEnabled ? 'Mute ambient music' : 'Enable ambient music'}
        title={audioEnabled ? 'Mute ambient music' : 'Enable ambient music'}
        className="fixed right-4 bottom-4 z-10 flex h-10 w-10 items-center justify-center rounded-lg border border-white/12 bg-[#070a14]/92 text-slate-300 transition-colors duration-200 hover:border-white/25 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-pink-400"
      >
        {audioEnabled ? (
          <Volume2 className="h-4 w-4" strokeWidth={1.75} />
        ) : (
          <VolumeX className="h-4 w-4" strokeWidth={1.75} />
        )}
      </button>
    </main>
  );
}
