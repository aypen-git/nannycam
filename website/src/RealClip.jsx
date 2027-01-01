import { useEffect, useRef, useState } from "react";
import { Button } from "@/registry/components/button/button";

// room.json holds what the shipped model (v7f11) found in every frame of
// room.mp4: [class, confidence, x1, y1, x2, y2], class 0 = child, 1 = adult.
const NAMES = ["child", "adult"];
const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// How much of the picture, from the left, shows what Nannycam sees. In each
// loop the plain video plays first, then the slider travels to the right.
// It stops just short of each edge so the slider knob stays in the picture.
const PLAIN = 2, SWEEP = 1.6, START = 3, END = 97;
const sweep = (t) => {
  const x = Math.min(1, Math.max(0, (t - PLAIN) / SWEEP));
  return START + (END - START) * x * x * (3 - 2 * x);
};

export default function RealClip() {
  const video = useRef(null);
  const [data, setData] = useState(null);
  const [frame, setFrame] = useState(0);
  const [auto, setAuto] = useState(() => (reducedMotion() ? 50 : START));
  const [held, setHeld] = useState(null); // where the visitor left the slider
  const [playing, setPlaying] = useState(false);

  useEffect(() => { fetch("/room.json").then((r) => r.json()).then(setData).catch(() => {}); }, []);
  useEffect(() => {
    if (!data) return;
    let id;
    const tick = () => {
      const v = video.current;
      if (v) {
        setFrame(Math.min(data.frames.length - 1, Math.floor(v.currentTime * data.fps)));
        if (!v.paused) setAuto(sweep(v.currentTime));
      }
      id = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(id);
  }, [data]);

  const cut = held ?? auto;
  const boxes = data?.frames[frame] ?? [];
  const toggle = () => {
    const v = video.current;
    if (!v.paused) return v.pause();
    setHeld(null);
    v.play();
  };

  return (
    <figure className="clip">
      <div className="screen">
        <video ref={video} src="/room.mp4" poster="/room.jpg" muted loop playsInline autoPlay={!reducedMotion()}
          onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
          aria-label="A toddler in a red top stands in a room while an adult kneels beside a ride-on toy." />
        {data && (
          <svg viewBox={`0 0 ${data.width} ${data.height}`} style={{ clipPath: `inset(0 ${100 - cut}% 0 0)` }} aria-hidden="true">
            <rect className="tint" width={data.width} height={data.height} />
            {boxes.map(([c, p, x1, y1, x2, y2], i) => (
              <g key={i} className={`box ${NAMES[c]}`}>
                <rect x={x1 + 3} y={y1 + 3} width={x2 - x1 - 6} height={y2 - y1 - 6} rx="14" />
                <rect className="plate" x={x1 + 12} y={y1 + 12} width="232" height="58" rx="12" />
                <text x={x1 + 28} y={y1 + 52}>{NAMES[c]} {Math.round(p * 100)}%</text>
              </g>
            ))}
          </svg>
        )}
        {cut > 12 && <span className="tag left">Nannycam</span>}
        {cut < 86 && <span className="tag right">Camera</span>}
        <input type="range" min="0" max="100" value={Math.round(cut)} onChange={(e) => setHeld(Number(e.target.value))}
          aria-label="Slide to compare the camera picture with what Nannycam sees" />
        <span className="handle" style={{ left: `${cut}%` }} aria-hidden="true"><i>‹ ›</i></span>
      </div>
      <figcaption>
        <span>Slide to see what Nannycam sees. It finds who is in the room. This is our early model on a real clip, mistakes included.</span>
        <Button variant="secondary" size="sm" onClick={toggle}>{playing ? "Pause" : "Play"}</Button>
        <small>Video: <a href="https://commons.wikimedia.org/wiki/File:1_a%C3%B1o_-_Demuestra_miedo_en_algunas_situaciones.webm">CDC, “Learn the Signs. Act Early.”</a> (public domain), cropped. The CDC does not endorse Nannycam.</small>
      </figcaption>
    </figure>
  );
}
