import { useEffect, useRef, useState } from "react";

const GRID_W = 32;
const GRID_H = 36;
const TOTAL_FRAMES = 24;

const BASE_SPRITE = [
  "................................",
  "................................",
  "........##............##........",
  ".......#..#..........#..#.......",
  "......#....#........#....#......",
  "......#.....########.....#......",
  ".....#....................#.....",
  "....#......................#....",
  "...#........................#...",
  "...#........................#...",
  "..#..........................#..",
  "..#..........................#..",
  "..#..........................#..",
  "..#......####......####......#..",
  "###.......##........##.......###",
  "..#..........................#..",
  ".##...........####...........##.",
  "#..#...........##...........#..#",
  "...#..........####..........#...",
  "....#......................#....",
  ".....######..........######.....",
  "...........##########...........",
  "........###..........###........",
  "......##................##......",
  ".....#..#..............#..#.....",
  ".....#..#..............#..#.....",
  ".....####..............####.....",
  "......#..................#......",
  "......####################......",
  ".........#####....#####.........",
  ".........#...#....#...#.........",
  ".........#####....#####.........",
  "................................",
  "................................",
  "................................",
  "................................",
];

const TORSO_BOB = [
  0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
  0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
];
const HEAD_BOB = [
  0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

function generateAnimationFrames(): string[][][] {
  const frames: string[][][] = [];
  for (let f = 0; f < TOTAL_FRAMES; f++) {
    const grid = BASE_SPRITE.map((row) => row.split(""));
    const tBob = TORSO_BOB[f];
    const hBob = HEAD_BOB[f];

    const clearRect = (x0: number, y0: number, x1: number, y1: number) => {
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          if (y >= 0 && y < GRID_H && x >= 0 && x < GRID_W) grid[y][x] = ".";
        }
      }
    };
    const setPx = (x: number, y: number, val = "#") => {
      if (y >= 0 && y < GRID_H && x >= 0 && x < GRID_W) grid[y][x] = val;
    };

    if (tBob === 1) {
      const lowerBodyRows = BASE_SPRITE.slice(22, 28).map((r) => r.split(""));
      clearRect(4, 22, 27, 27);
      for (let r = 0; r < lowerBodyRows.length; r++) {
        const targetY = 23 + r;
        if (targetY <= 27) {
          for (let c = 4; c <= 27; c++) {
            grid[targetY][c] = lowerBodyRows[r][c];
          }
        }
      }
    }

    if (hBob === 1) {
      const headRows = BASE_SPRITE.slice(2, 22).map((r) => r.split(""));
      clearRect(0, 2, 31, 22);
      for (let r = 0; r < headRows.length; r++) {
        for (let c = 0; c < GRID_W; c++) {
          grid[3 + r][c] = headRows[r][c];
        }
      }
      setPx(8, 23, "#");
      setPx(9, 23, "#");
      setPx(10, 23, "#");
      setPx(21, 23, "#");
      setPx(22, 23, "#");
      setPx(23, 23, "#");
    }

    if (f >= 4 && f <= 7) {
      setPx(4, 24 + tBob, "#");
      setPx(5, 24 + tBob, ".");
    } else if (f >= 16 && f <= 19) {
      setPx(27, 24 + tBob, "#");
      setPx(26, 24 + tBob, ".");
    }

    if (f === 11 || f === 12) {
      setPx(23, 2 + hBob, ".");
      setPx(22, 3 + hBob, "#");
    }
    if (f === 21 || f === 22) {
      setPx(8, 2 + hBob, ".");
      setPx(9, 3 + hBob, "#");
    }

    if (f === 13 || f === 14) {
      setPx(0, 14 + hBob, ".");
      setPx(0, 13 + hBob, "#");
      setPx(31, 14 + hBob, ".");
      setPx(31, 13 + hBob, "#");
    }

    const eyeY = 13 + hBob;
    if (f >= 2 && f <= 5) {
      clearRect(9, eyeY, 22, eyeY + 1);
      for (let x = 9; x <= 12; x++) setPx(x, eyeY, "#");
      for (let x = 19; x <= 22; x++) setPx(x, eyeY, "#");
      setPx(11, eyeY + 1, "#");
      setPx(12, eyeY + 1, "#");
      setPx(21, eyeY + 1, "#");
      setPx(22, eyeY + 1, "#");
    } else if (f === 15 || f === 17) {
      clearRect(9, eyeY, 22, eyeY + 1);
      for (let x = 9; x <= 12; x++) setPx(x, eyeY + 1, "#");
      for (let x = 19; x <= 22; x++) setPx(x, eyeY + 1, "#");
    } else if (f === 16) {
      clearRect(9, eyeY, 22, eyeY + 1);
      for (let x = 10; x <= 12; x++) setPx(x, eyeY + 1, "#");
      for (let x = 19; x <= 21; x++) setPx(x, eyeY + 1, "#");
    }

    if (f === 18) {
      setPx(20, 18 + hBob, "#");
    } else if (f === 19) {
      setPx(21, 18 + hBob, "#");
      setPx(22, 17 + hBob, "#");
    } else if (f === 20) {
      setPx(23, 17 + hBob, "#");
    }

    frames.push(grid);
  }
  return frames;
}

const FRAMES = generateAnimationFrames();

const QUIPS = {
  idle: [
    "...processing thoughts.",
    "01001101 // standing by.",
    "minimalist cognition.",
    "...quietly observing.",
    "efficiency: optimal.",
  ],
  typing: [
    "...typing a reply.",
    "composing words...",
    "01001101 // thinking.",
  ],
  pet: [
    "purr.exe initiated ♥",
    "...acceptable head scratches.",
    "serotonin levels rising.",
    "mrrp. continue.",
  ],
  boop: [
    "! personal space protocol.",
    "boop detected. rude.",
    "01000010 01001111 01001111 01010000.",
  ],
  dance: [
    "♪ 8-bit rhythm engaged.",
    "vibe.sys running smoothly.",
    "minimalist groove.",
  ],
  spin: [
    "@ 3am zoomies protocol!",
    "gyroscope calibrating...",
    "wheeeee. (deadpan)",
  ],
  sip: [
    "☕ sipping dark roast 01.",
    "caffeine buffer: 100%.",
    "...warm pixels.",
  ],
  yawn: [
    "*yaaaawn*... low power mode.",
    "stretching whiskers...",
  ],
  sleep: [
    "zZz... dreaming in binary.",
    "sleep_mode: active.",
  ],
  wake: [
    "...oh, you returned.",
    "ears online. hello.",
  ],
} as const;

type QuipCategory = keyof typeof QUIPS;

function pickQuip(category: QuipCategory): string {
  const list = QUIPS[category];
  return list[Math.floor(Math.random() * list.length)];
}

export function MicroMascot({
  busy,
  ended = false,
  compactedCount = 0,
}: {
  busy: boolean;
  ended?: boolean;
  compactedCount?: number;
}) {
  const widgetRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const thoughtRef = useRef<HTMLDivElement>(null);
  const [minimized, setMinimized] = useState(false);
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null);
  const busyRef = useRef(busy);
  const prevBusyRef = useRef(busy);
  const endedRef = useRef(ended);

  const animState = useRef({
    frameIndex: 0,
    lastFrameTime: 0,
    baseDelay: 105,
    eyeOffsetX: 0,
    eyeOffsetY: 0,
    targetEyeX: 0,
    targetEyeY: 0,
    purrTimer: 0,
    boopTimer: 0,
    danceTimer: 0,
    spinTimer: 0,
    sipTimer: 0,
    yawnTimer: 0,
    nodTimer: 0,
    peekTimer: 0,
    isAsleep: false,
    manualSleep: false,
    lastActivityTime: performance.now(),
    petStreak: 0,
    lastPetTime: 0,
    hearts: [] as { x: number; y: number; vy: number; life: number }[],
    particles: [] as { x: number; y: number; vx: number; vy: number; char: string; life: number }[],
  });

  function setThought(text: string) {
    if (thoughtRef.current) thoughtRef.current.textContent = text;
  }

  function spawnHeart(gx: number, gy: number) {
    animState.current.hearts.push({
      x: gx + (Math.random() * 4 - 2),
      y: gy,
      vy: -0.012 - Math.random() * 0.008,
      life: 1.0,
    });
  }

  function spawnParticle(gx: number, gy: number, char: string) {
    animState.current.particles.push({
      x: gx + (Math.random() * 6 - 3),
      y: gy,
      vx: (Math.random() - 0.5) * 0.008,
      vy: -0.014 - Math.random() * 0.008,
      char,
      life: 1.0,
    });
  }

  function registerActivity(shouldWake = true) {
    const s = animState.current;
    s.lastActivityTime = performance.now();
    if (shouldWake && s.isAsleep && !s.manualSleep) {
      s.isAsleep = false;
      s.peekTimer = 1400;
      setThought(pickQuip("wake"));
    }
  }

  function triggerPet(gx = 16, gy = 6) {
    const s = animState.current;
    registerActivity(false);
    s.isAsleep = false;
    s.manualSleep = false;
    s.purrTimer = 1700;
    s.boopTimer = 0;
    const now = performance.now();
    s.petStreak = now - s.lastPetTime < 2200 ? s.petStreak + 1 : 1;
    s.lastPetTime = now;
    spawnHeart(gx, gy);
    if (s.petStreak >= 3) {
      s.danceTimer = 1500;
      spawnHeart(gx - 4, gy + 1);
      spawnHeart(gx + 4, gy + 1);
    }
    setThought(pickQuip("pet"));
  }

  function triggerBoop() {
    const s = animState.current;
    registerActivity(false);
    s.isAsleep = false;
    s.manualSleep = false;
    s.boopTimer = 750;
    s.purrTimer = 0;
    spawnParticle(16, 12, "!");
    setThought(pickQuip("boop"));
  }

  function triggerDance() {
    const s = animState.current;
    registerActivity(false);
    s.isAsleep = false;
    s.manualSleep = false;
    s.danceTimer = 2600;
    spawnParticle(6, 14, "♪");
    spawnParticle(25, 13, "♪");
    setThought(pickQuip("dance"));
  }

  function triggerSpin() {
    const s = animState.current;
    registerActivity(false);
    s.isAsleep = false;
    s.manualSleep = false;
    s.spinTimer = 1600;
    setThought(pickQuip("spin"));
  }

  function triggerSip() {
    const s = animState.current;
    registerActivity(false);
    s.isAsleep = false;
    s.manualSleep = false;
    s.sipTimer = 2800;
    spawnParticle(22, 16, "~");
    setThought(pickQuip("sip"));
  }

  function toggleNap() {
    const s = animState.current;
    registerActivity(false);
    s.isAsleep = !s.isAsleep;
    s.manualSleep = s.isAsleep;
    if (s.isAsleep) {
      s.purrTimer = 0;
      s.danceTimer = 0;
      s.spinTimer = 0;
      s.sipTimer = 0;
      spawnParticle(23, 6, "Z");
      setThought(pickQuip("sleep"));
    } else {
      s.peekTimer = 1400;
      setThought(pickQuip("wake"));
    }
  }

  useEffect(() => {
    endedRef.current = ended;
    const s = animState.current;
    if (ended) {
      s.purrTimer = 0;
      s.boopTimer = 0;
      s.danceTimer = 0;
      s.spinTimer = 0;
      s.sipTimer = 0;
      s.yawnTimer = 0;
      s.nodTimer = 0;
      s.peekTimer = 0;
      s.isAsleep = true;
      s.manualSleep = true;
      setThought("...conversation ended.");
    } else if (s.manualSleep && s.isAsleep) {
      s.isAsleep = false;
      s.manualSleep = false;
      setThought(pickQuip("idle"));
    }
  }, [ended]);

  useEffect(() => {
    if (compactedCount > 0 && !endedRef.current) {
      animState.current.peekTimer = 1500;
      setThought("memory compacted.");
    }
  }, [compactedCount]);

  useEffect(() => {
    busyRef.current = busy;
    if (endedRef.current) return;
    const s = animState.current;
    if (busy) {
      s.isAsleep = false;
      s.manualSleep = false;
      s.lastActivityTime = performance.now();
      s.peekTimer = 1200;
      setThought(pickQuip("typing"));
    } else if (prevBusyRef.current) {
      s.peekTimer = 900;
      setThought(pickQuip("idle"));
    }
    prevBusyRef.current = busy;
  }, [busy]);

  useEffect(() => {
    if (minimized) return;
    let raf = 0;
    let lastTick = performance.now();
    let nextIdleEvent = performance.now() + 7000;
    let lastRubTime = 0;

    const onPointerMove = (e: PointerEvent) => {
      const s = animState.current;
      registerActivity(true);
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height * 0.4;
      s.targetEyeX = Math.max(-1, Math.min(1, (e.clientX - cx) / 220));
      s.targetEyeY = Math.max(-1, Math.min(1, (e.clientY - cy) / 220));

      if (
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.top + rect.height * 0.52
      ) {
        const now = performance.now();
        if (now - lastRubTime > 420 && s.purrTimer <= 400) {
          lastRubTime = now;
          const gx = ((e.clientX - rect.left) / rect.width) * GRID_W;
          triggerPet(gx, 5);
        }
      }
    };

    window.addEventListener("pointermove", onPointerMove);

    const composeGrid = (now: number) => {
      const s = animState.current;
      const frameIndex = s.frameIndex;
      const grid = FRAMES[frameIndex].map((row) => row.slice());
      const tBob = TORSO_BOB[frameIndex];
      const hBob = HEAD_BOB[frameIndex];

      const clearRect = (x0: number, y0: number, x1: number, y1: number) => {
        for (let y = y0; y <= y1; y++) {
          for (let x = x0; x <= x1; x++) {
            if (y >= 0 && y < GRID_H && x >= 0 && x < GRID_W) grid[y][x] = ".";
          }
        }
      };
      const setPx = (x: number, y: number, val = "#") => {
        if (y >= 0 && y < GRID_H && x >= 0 && x < GRID_W) grid[y][x] = val;
      };

      if (s.isAsleep) {
        const eyeY = 14 + hBob;
        clearRect(8, eyeY - 2, 23, eyeY + 1);
        for (let x = 9; x <= 12; x++) setPx(x, eyeY, "#");
        for (let x = 19; x <= 22; x++) setPx(x, eyeY, "#");
        if (Math.random() < 0.03) {
          spawnParticle(24, 6, Math.random() > 0.5 ? "z" : "Z");
        }
        return grid;
      }

      if (s.spinTimer > 0) {
        const phase = Math.floor(now / 70) % 4;
        const shift = phase === 1 ? -1 : phase === 3 ? 1 : 0;
        if (shift !== 0) {
          const shifted = Array.from({ length: GRID_H }, () => Array(GRID_W).fill("."));
          for (let y = 0; y < GRID_H; y++) {
            for (let x = 0; x < GRID_W; x++) {
              const nx = x + shift;
              if (nx >= 0 && nx < GRID_W) shifted[y][nx] = grid[y][x];
            }
          }
          for (let y = 0; y < GRID_H; y++) grid[y] = shifted[y];
        }
        const eyeY = 13 + hBob;
        clearRect(8, eyeY - 1, 23, eyeY + 2);
        setPx(10, eyeY, "#"); setPx(11, eyeY, "#");
        setPx(9, eyeY + 1, "#"); setPx(12, eyeY + 1, "#");
        setPx(10, eyeY + 2, "#"); setPx(11, eyeY + 2, "#");
        setPx(20, eyeY, "#"); setPx(21, eyeY, "#");
        setPx(19, eyeY + 1, "#"); setPx(22, eyeY + 1, "#");
        setPx(20, eyeY + 2, "#"); setPx(21, eyeY + 2, "#");
        setPx(1, 10 + (phase % 2) * 4, "#");
        setPx(2, 10 + (phase % 2) * 4, "#");
        setPx(29, 12 + ((phase + 1) % 2) * 4, "#");
        setPx(30, 12 + ((phase + 1) % 2) * 4, "#");
        return grid;
      }

      if (s.sipTimer > 0) {
        const eyeY = 13 + hBob;
        clearRect(8, eyeY - 1, 23, eyeY + 2);
        setPx(10, eyeY, "#"); setPx(11, eyeY, "#");
        setPx(9, eyeY + 1, "#"); setPx(12, eyeY + 1, "#");
        setPx(20, eyeY, "#"); setPx(21, eyeY, "#");
        setPx(19, eyeY + 1, "#"); setPx(22, eyeY + 1, "#");
        clearRect(21, 22, 27, 27);
        setPx(21, 22, "#"); setPx(22, 22, "#"); setPx(23, 22, "#");
        setPx(21, 19, "#"); setPx(22, 19, "#"); setPx(23, 19, "#");
        setPx(21, 20, "#"); setPx(23, 20, "#"); setPx(24, 20, "#");
        setPx(21, 21, "#"); setPx(23, 21, "#"); setPx(24, 21, "#");
        if (Math.random() < 0.05) spawnParticle(22, 17, "~");
        return grid;
      }

      if (s.yawnTimer > 0) {
        const eyeY = 13 + hBob;
        clearRect(8, eyeY - 1, 23, eyeY + 2);
        setPx(9, eyeY, "#"); setPx(10, eyeY + 1, "#"); setPx(9, eyeY + 2, "#");
        setPx(22, eyeY, "#"); setPx(21, eyeY + 1, "#"); setPx(22, eyeY + 2, "#");
        clearRect(14, 16 + hBob, 17, 19 + hBob);
        setPx(15, 16 + hBob, "#"); setPx(16, 16 + hBob, "#");
        setPx(14, 17 + hBob, "#"); setPx(17, 17 + hBob, "#");
        setPx(15, 18 + hBob, "#"); setPx(16, 18 + hBob, "#");
        clearRect(4, 22, 8, 27);
        clearRect(23, 22, 27, 27);
        setPx(6, 20, "#"); setPx(5, 19, "#"); setPx(5, 18, "#");
        setPx(25, 20, "#"); setPx(26, 19, "#"); setPx(26, 18, "#");
        return grid;
      }

      if (s.danceTimer > 0) {
        const beat = Math.floor(now / 150) % 2;
        const eyeY = 13 + hBob;
        clearRect(8, eyeY - 1, 23, eyeY + 2);
        setPx(10, eyeY, "#"); setPx(11, eyeY, "#");
        setPx(9, eyeY + 1, "#"); setPx(12, eyeY + 1, "#");
        setPx(20, eyeY, "#"); setPx(21, eyeY, "#");
        setPx(19, eyeY + 1, "#"); setPx(22, eyeY + 1, "#");
        setPx(14, 18 + hBob, "#"); setPx(17, 18 + hBob, "#");
        if (beat === 0) {
          clearRect(4, 22, 7, 26);
          setPx(6, 21, "#"); setPx(5, 20, "#"); setPx(4, 19, "#");
        } else {
          clearRect(24, 22, 27, 26);
          setPx(25, 21, "#"); setPx(26, 20, "#"); setPx(27, 19, "#");
        }
        if (Math.random() < 0.04) spawnParticle(beat === 0 ? 5 : 26, 15, "♪");
        return grid;
      }

      if (s.purrTimer > 0) {
        const eyeY = 13 + hBob;
        clearRect(8, eyeY - 1, 23, eyeY + 2);
        setPx(10, eyeY, "#"); setPx(11, eyeY, "#");
        setPx(9, eyeY + 1, "#"); setPx(12, eyeY + 1, "#");
        setPx(20, eyeY, "#"); setPx(21, eyeY, "#");
        setPx(19, eyeY + 1, "#"); setPx(22, eyeY + 1, "#");
        setPx(14, 18 + hBob, "#"); setPx(17, 18 + hBob, "#");
        const knead = Math.floor(now / 140) % 2;
        setPx(knead === 0 ? 5 : 26, 25 + tBob, ".");
        return grid;
      }

      if (s.boopTimer > 0) {
        const eyeY = 13 + hBob;
        clearRect(8, eyeY - 1, 23, eyeY + 2);
        setPx(9, eyeY, "#"); setPx(10, eyeY + 1, "#"); setPx(9, eyeY + 2, "#");
        setPx(22, eyeY, "#"); setPx(21, eyeY + 1, "#"); setPx(22, eyeY + 2, "#");
        clearRect(14, 17 + hBob, 17, 19 + hBob);
        setPx(15, 17 + hBob, "#"); setPx(16, 17 + hBob, "#");
        setPx(15, 18 + hBob, "#"); setPx(16, 18 + hBob, "#");
        setPx(15, 3 + hBob, "#"); setPx(16, 4 + hBob, "#");
        return grid;
      }

      if (s.nodTimer > 0) {
        const headSlice: string[][] = [];
        for (let y = 2 + hBob; y <= 21 + hBob; y++) {
          headSlice.push(grid[y].slice());
        }
        clearRect(0, 2 + hBob, 31, 22 + hBob);
        for (let r = 0; r < headSlice.length; r++) {
          for (let c = 0; c < GRID_W; c++) {
            setPx(c, 3 + hBob + r, headSlice[r][c]);
          }
        }
        const eyeY = 14 + hBob;
        clearRect(9, eyeY - 1, 22, eyeY + 1);
        for (let x = 9; x <= 12; x++) setPx(x, eyeY, "#");
        for (let x = 19; x <= 22; x++) setPx(x, eyeY, "#");
        return grid;
      }

      if (s.peekTimer > 0 || busyRef.current) {
        setPx(8, 1 + hBob, "#");
        setPx(23, 1 + hBob, "#");
      }

      const isBlinking = frameIndex >= 15 && frameIndex <= 17;
      if (!isBlinking) {
        const dx = Math.round(s.eyeOffsetX);
        const dy = Math.round(s.eyeOffsetY);
        if (dx !== 0 || dy !== 0) {
          const eyeY = 13 + hBob;
          clearRect(8, eyeY - 1, 23, eyeY + 2);
          const lx = 9 + dx;
          const rx = 19 + dx;
          const ty = eyeY + dy;
          for (let x = lx; x <= lx + 3; x++) setPx(x, ty, "#");
          for (let x = rx; x <= rx + 3; x++) setPx(x, ty, "#");
          setPx(lx + 1, ty + 1, "#");
          setPx(lx + 2, ty + 1, "#");
          setPx(rx + 1, ty + 1, "#");
          setPx(rx + 2, ty + 1, "#");
        }
      }

      return grid;
    };

    const draw = (now: number) => {
      const s = animState.current;
      const dt = Math.min(100, now - lastTick);
      lastTick = now;

      if (now - s.lastFrameTime >= s.baseDelay) {
        s.frameIndex = (s.frameIndex + 1) % TOTAL_FRAMES;
        s.lastFrameTime = now;
      }

      s.eyeOffsetX += (s.targetEyeX - s.eyeOffsetX) * 0.18;
      s.eyeOffsetY += (s.targetEyeY - s.eyeOffsetY) * 0.18;

      const wasReacting =
        s.purrTimer > 0 ||
        s.boopTimer > 0 ||
        s.danceTimer > 0 ||
        s.spinTimer > 0 ||
        s.sipTimer > 0 ||
        s.yawnTimer > 0 ||
        s.nodTimer > 0 ||
        s.peekTimer > 0;

      s.purrTimer = Math.max(0, s.purrTimer - dt);
      s.boopTimer = Math.max(0, s.boopTimer - dt);
      s.danceTimer = Math.max(0, s.danceTimer - dt);
      s.spinTimer = Math.max(0, s.spinTimer - dt);
      s.sipTimer = Math.max(0, s.sipTimer - dt);
      s.yawnTimer = Math.max(0, s.yawnTimer - dt);
      s.nodTimer = Math.max(0, s.nodTimer - dt);
      s.peekTimer = Math.max(0, s.peekTimer - dt);

      const isReacting =
        s.purrTimer > 0 ||
        s.boopTimer > 0 ||
        s.danceTimer > 0 ||
        s.spinTimer > 0 ||
        s.sipTimer > 0 ||
        s.yawnTimer > 0 ||
        s.nodTimer > 0 ||
        s.peekTimer > 0;

      if (wasReacting && !isReacting && !s.isAsleep) {
        setThought(pickQuip(busyRef.current ? "typing" : "idle"));
      }

      if (
        !busyRef.current &&
        !s.isAsleep &&
        !isReacting &&
        now - s.lastActivityTime > 25000
      ) {
        s.isAsleep = true;
        s.manualSleep = false;
        spawnParticle(23, 6, "Z");
        setThought(pickQuip("sleep"));
      }

      if (!busyRef.current && !s.isAsleep && !isReacting && now >= nextIdleEvent) {
        nextIdleEvent = now + 7500 + Math.random() * 5500;
        const roll = Math.random();
        if (roll < 0.35) {
          s.nodTimer = 1600;
          setThought("...heavy eyelids.");
        } else if (roll < 0.65) {
          s.peekTimer = 1200;
          setThought(pickQuip("idle"));
        } else if (roll < 0.85) {
          s.yawnTimer = 1600;
          setThought(pickQuip("yawn"));
        } else {
          s.sipTimer = 2200;
          setThought(pickQuip("sip"));
        }
      }

      for (let i = s.hearts.length - 1; i >= 0; i--) {
        const ht = s.hearts[i];
        ht.y += ht.vy * dt;
        ht.life -= dt * 0.00085;
        if (ht.life <= 0) s.hearts.splice(i, 1);
      }

      for (let i = s.particles.length - 1; i >= 0; i--) {
        const pt = s.particles[i];
        pt.x += pt.vx * dt;
        pt.y += pt.vy * dt;
        pt.life -= dt * 0.00075;
        if (pt.life <= 0) s.particles.splice(i, 1);
      }

      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      if (canvas && ctx) {
        const w = canvas.width;
        const h = canvas.height;
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);

        const grid = composeGrid(now);
        const cellW = w / GRID_W;
        const cellH = h / GRID_H;
        const hopOffset =
          s.boopTimer > 350
            ? -cellH * 0.65
            : s.danceTimer > 0 && Math.floor(now / 150) % 2 === 1
              ? -cellH * 0.35
              : 0;

        ctx.fillStyle = "#0f172a";
        for (let y = 0; y < GRID_H; y++) {
          const row = grid[y];
          for (let x = 0; x < GRID_W; x++) {
            if (row[x] === "#") {
              const py = y >= 29 ? y * cellH : y * cellH + hopOffset;
              ctx.fillRect(
                Math.floor(x * cellW),
                Math.floor(py),
                Math.ceil(cellW),
                Math.ceil(cellH),
              );
            }
          }
        }

        for (let i = 0; i < s.hearts.length; i++) {
          const ht = s.hearts[i];
          const hx = Math.floor(ht.x * cellW);
          const hy = Math.floor(ht.y * cellH);
          const p = Math.max(2, Math.floor(cellW * 0.55));
          ctx.fillStyle = `rgba(15, 23, 42, ${ht.life.toFixed(2)})`;
          const pts = [
            [0, 0], [2, 0],
            [0, 1], [1, 1], [2, 1],
            [1, 2],
          ];
          for (let k = 0; k < pts.length; k++) {
            ctx.fillRect(hx + pts[k][0] * p, hy + pts[k][1] * p, p, p);
          }
        }

        ctx.font = `800 ${Math.max(9, Math.floor(cellH * 1.15))}px monospace`;
        for (let i = 0; i < s.particles.length; i++) {
          const pt = s.particles[i];
          ctx.fillStyle = `rgba(15, 23, 42, ${pt.life.toFixed(2)})`;
          ctx.fillText(pt.char, pt.x * cellW, pt.y * cellH);
        }
      }

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pointermove", onPointerMove);
    };
  }, [minimized]);

  function onWidgetPointerDown(e: React.PointerEvent<HTMLDivElement>) {
    const target = e.target as HTMLElement;
    if (target.closest("button") || target === canvasRef.current) return;
    const el = widgetRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const offsetX = e.clientX - r.left;
    const offsetY = e.clientY - r.top;
    el.setPointerCapture(e.pointerId);

    const onMove = (ev: PointerEvent) => {
      const x = Math.max(8, Math.min(window.innerWidth - el.offsetWidth - 8, ev.clientX - offsetX));
      const y = Math.max(8, Math.min(window.innerHeight - el.offsetHeight - 8, ev.clientY - offsetY));
      setPos({ x, y });
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }

  return (
    <aside
      id="mc-cat-widget"
      ref={widgetRef}
      aria-label="Micro companion"
      className={minimized ? "mc-cat-widget is-minimized" : "mc-cat-widget"}
      style={
        pos
          ? { left: pos.x, top: pos.y, right: "auto", bottom: "auto" }
          : undefined
      }
      onPointerDown={onWidgetPointerDown}
    >
      <div className="mc-cat-header">
        <span>MICRO.CAT</span>
        <button
          type="button"
          className="mc-cat-toggle"
          aria-label={minimized ? "Show Micro companion" : "Minimize Micro companion"}
          onClick={() => setMinimized((m) => !m)}
        >
          {minimized ? "[+]" : "[–]"}
        </button>
      </div>
      {!minimized && (
        <>
          <div id="mc-cat-thought" ref={thoughtRef} className="mc-cat-thought">
            {ended ? "...conversation ended." : busy ? "...typing a reply." : "...processing thoughts."}
          </div>
          <canvas
            id="mc-cat-canvas"
            ref={canvasRef}
            width={112}
            height={126}
            title="Move cursor to track • Click head to pet • Click belly to boop"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const gx = ((e.clientX - rect.left) / rect.width) * GRID_W;
              const gy = ((e.clientY - rect.top) / rect.height) * GRID_H;
              if (gy <= 20) {
                triggerPet(Math.max(4, Math.min(26, gx)), Math.max(3, gy - 2));
              } else {
                triggerBoop();
              }
            }}
            onDoubleClick={() => triggerDance()}
          />
          <div className="mc-cat-actions" aria-label="Micro actions">
            <button type="button" title="Pet Micro" aria-label="Pet Micro" onClick={() => triggerPet(16, 6)}>♥</button>
            <button type="button" title="Boop Micro" aria-label="Boop Micro" onClick={triggerBoop}>!</button>
            <button type="button" title="Vibe" aria-label="Vibe Micro" onClick={triggerDance}>♪</button>
            <button type="button" title="Zoomies" aria-label="Micro zoomies" onClick={triggerSpin}>@</button>
            <button type="button" title="Sip coffee" aria-label="Micro sip coffee" onClick={triggerSip}>☕</button>
            <button type="button" title="Nap or wake" aria-label="Toggle Micro nap" onClick={toggleNap}>zZ</button>
          </div>
        </>
      )}
    </aside>
  );
}

