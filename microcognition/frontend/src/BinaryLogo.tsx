import { useEffect, useRef } from "react";

type Cell = {
  x: number;
  y: number;
  coverage: number;
  threshold: number;
  energy: number;
  bit: string;
  flip: number;
};

export function BinaryLogo() {
  const wrapper = useRef<HTMLHeadingElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const wrap = wrapper.current;
    const surface = canvas.current;
    if (!wrap || !surface) return;
    const ctx = surface.getContext("2d", { alpha: false });
    const off = document.createElement("canvas");
    const mask = off.getContext("2d", { willReadFrequently: true });
    if (!ctx || !mask) return;

    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    const cfg = { word: "MicroCognition", radius: 115, recovery: 1, baseStep: 5.5, fontScale: 1.18 };
    let width = 0;
    let height = 0;
    let step = cfg.baseStep;
    let cells: Cell[] = [];
    let previous: { x: number; y: number } | null = null;
    let frame = 0;
    let last = performance.now();
    let disposed = false;

    function schedule() {
      if (disposed || frame || document.hidden) return;
      last = performance.now();
      frame = requestAnimationFrame(draw);
    }

    function draw(now: number) {
      if (!ctx) return;
      frame = 0;
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, width, height);
      ctx.font = `700 ${(step * cfg.fontScale).toFixed(1)}px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      let active = false;
      for (const cell of cells) {
        cell.energy = motion.matches ? 0 : Math.max(0, cell.energy - cfg.recovery * 0.55 * dt);
        active ||= cell.energy > 0;
        if (cell.energy > 0.06 && cell.energy >= cell.threshold * 0.88) {
          if (now >= cell.flip) {
            cell.bit = cell.bit === "1" ? "0" : "1";
            cell.flip = now + 90 + Math.random() * 140;
          }
          ctx.fillStyle = `rgba(15, 23, 42, ${(0.68 + cell.energy * 0.32) * cell.coverage})`;
          ctx.fillText(cell.bit, cell.x, cell.y);
        } else {
          ctx.fillStyle = `rgba(15, 23, 42, ${cell.coverage})`;
          const size = step + 0.45;
          ctx.fillRect(cell.x - size / 2, cell.y - size / 2, size, size);
        }
      }
      if (active && !document.hidden) frame = requestAnimationFrame(draw);
    }

    function build() {
      if (!wrap || !surface || !ctx || !mask || disposed) return;
      const rect = wrap.getBoundingClientRect();
      width = Math.max(1, Math.floor(rect.width));
      const fontSize = Math.max(1, Math.min(128, (width - 32) / (cfg.word.length * 0.605)));
      height = Math.ceil(fontSize * 1.6);
      off.width = width;
      off.height = height;
      mask.font = `800 ${fontSize}px "JetBrains Mono", monospace`;
      mask.textAlign = "center";
      mask.textBaseline = "middle";
      mask.fillText(cfg.word, width / 2, height / 2);
      step = Math.max(4.2, cfg.baseStep * Math.max(0.68, Math.min(1.2, fontSize / 98)));
      const data = mask.getImageData(0, 0, width, height).data;
      cells = [];
      let left = width, right = 0, top = height, bottom = 0;
      for (let y = step / 2; y < height; y += step) {
        for (let x = step / 2; x < width; x += step) {
          const sampleX = Math.min(width - 1, Math.round(x));
          const sampleY = Math.min(height - 1, Math.round(y));
          const alpha = data[(sampleY * width + sampleX) * 4 + 3];
          if (alpha <= 95) continue;
          left = Math.min(left, x);
          right = Math.max(right, x);
          top = Math.min(top, y);
          bottom = Math.max(bottom, y);
          const hash = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
          cells.push({
            x, y, coverage: alpha / 255, threshold: hash - Math.floor(hash),
            energy: 0, bit: Math.random() > 0.5 ? "1" : "0", flip: 0,
          });
        }
      }
      // Center the sampled lettering itself and remove the font's empty margins.
      // The remaining padding leaves room for the binary digits during hover.
      if (cells.length) {
        const padding = Math.ceil(step * cfg.fontScale / 2) + 2;
        const offsetX = (width - left - right) / 2;
        height = Math.ceil(bottom - top + padding * 2);
        for (const cell of cells) {
          cell.x += offsetX;
          cell.y += padding - top;
        }
      }
      wrap.style.height = `${height}px`;
      const dpr = Math.min(devicePixelRatio || 1, 2);
      surface.width = Math.round(width * dpr);
      surface.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      previous = null;
      schedule();
    }

    function move(event: PointerEvent) {
      if (!wrap || motion.matches) return;
      const rect = wrap.getBoundingClientRect();
      const next = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      const start = previous ?? next;
      const dx = next.x - start.x;
      const dy = next.y - start.y;
      const length = dx * dx + dy * dy;
      for (const cell of cells) {
        const t = length === 0 ? 0 : Math.max(0, Math.min(1,
          ((cell.x - start.x) * dx + (cell.y - start.y) * dy) / length,
        ));
        const distance = Math.hypot(cell.x - (start.x + t * dx), cell.y - (start.y + t * dy));
        if (distance >= cfg.radius) continue;
        const energy = Math.pow(1 - distance / cfg.radius, 0.72);
        if (energy > cell.energy) cell.energy = Math.min(1, cell.energy + (energy - cell.energy) * 0.65);
      }
      previous = next;
      schedule();
    }

    function leave() { previous = null; }
    function visibility() {
      if (document.hidden) {
        cancelAnimationFrame(frame);
        frame = 0;
        leave();
      } else schedule();
    }

    const observer = new ResizeObserver(() => {
      if (Math.max(1, Math.floor(wrap.getBoundingClientRect().width)) !== width) build();
    });
    observer.observe(wrap);
    wrap.addEventListener("pointermove", move);
    wrap.addEventListener("pointerleave", leave);
    wrap.addEventListener("pointercancel", leave);
    motion.addEventListener("change", build);
    document.addEventListener("visibilitychange", visibility);
    build();
    void Promise.all([
      document.fonts.load('700 16px "JetBrains Mono"'),
      document.fonts.load('800 16px "JetBrains Mono"'),
    ]).then(build).catch(() => {});

    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      observer.disconnect();
      wrap.removeEventListener("pointermove", move);
      wrap.removeEventListener("pointerleave", leave);
      wrap.removeEventListener("pointercancel", leave);
      motion.removeEventListener("change", build);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, []);

  return (
    <h1 className="home-logo" ref={wrapper} aria-label="MicroCognition">
      <canvas ref={canvas} aria-hidden="true">MicroCognition</canvas>
    </h1>
  );
}
