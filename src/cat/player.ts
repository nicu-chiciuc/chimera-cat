/**
 * The video's sound and the song's clock. While the sound plays, the song's time is the audio
 * element's own `currentTime`, so the throat can't drift from it: paused from outside (the
 * system's media controls) the throat holds, and it goes on when the sound does. Until the sound
 * starts the time holds at 0. When there is no sound, or it can't play (blocked, unsupported,
 * missing), the time runs on a timer from the press instead.
 */
export type SongClock = "off" | "wait" | "audio" | "timer";

export interface SongPlayer {
  readonly clock: SongClock;
  readonly audio: HTMLAudioElement | null;
  /** from the beginning */
  start(): void;
  stop(): void;
  /** the song's time now (s); ends the song once past `duration` */
  time(): number;
  dispose(): void;
}

export function songPlayer(src: string | null, duration: number, onEnd: () => void): SongPlayer {
  const audio = src ? new Audio(src) : null;
  if (audio) audio.preload = "auto";
  let clock: SongClock = "off", t0 = 0, run = 0;
  const toTimer = (from: number) => {
    clock = "timer";
    t0 = performance.now() - 1000 * from;
  };
  function stop() {
    clock = "off";
    run++;
    audio?.pause();
  }
  const end = () => {
    if (clock === "off") return;
    stop();
    onEnd();
  };
  const playing = () => {
    if (clock === "wait" || clock === "timer") clock = "audio";
  };
  // started from outside while the song is off: the throat isn't singing, so neither is the sound
  const play = () => {
    if (clock === "off") audio?.pause();
  };
  const ended = () => end();
  const failed = () => {
    if (clock === "wait" || clock === "audio") toTimer(clock === "audio" && audio ? audio.currentTime : 0);
  };
  audio?.addEventListener("playing", playing);
  audio?.addEventListener("play", play);
  audio?.addEventListener("ended", ended);
  audio?.addEventListener("error", failed);
  return {
    get clock() {
      return clock;
    },
    audio,
    start() {
      stop();
      const me = run;
      if (!audio || audio.error) return toTimer(0);
      clock = "wait";
      audio.currentTime = 0;
      audio.play().catch(() => {
        if (run === me) failed();
      });
    },
    stop,
    time() {
      const t = clock === "audio" && audio ? audio.currentTime : clock === "timer" ? (performance.now() - t0) / 1000 : 0;
      if (t >= duration) end();
      return Math.min(t, duration);
    },
    dispose() {
      stop();
      audio?.removeEventListener("playing", playing);
      audio?.removeEventListener("play", play);
      audio?.removeEventListener("ended", ended);
      audio?.removeEventListener("error", failed);
      audio?.removeAttribute("src");
      audio?.load();
    },
  };
}
