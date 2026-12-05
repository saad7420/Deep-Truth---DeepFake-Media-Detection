/* ============================================================================
   DEEP TRUTH — HOME PAGE VISUALS
   Original CSS/SVG artwork (no external images): the hero's wave ring with
   floating "button" orbs, and the large device orb used beside each feature.
   ========================================================================= */

import type { LucideIcon } from "lucide-react";
import { AudioWaveform, Fingerprint, Image as ImageIcon, ScanFace, ShieldCheck, Video } from "lucide-react";
import { cn } from "@/app/lib/utils";

/* Hero: a tilted ring of thin ellipses with orbs sitting on it. */
const W = 560;
const H = 480;
const CX = W / 2;
const CY = H / 2;
const RX = 215;
const RY = 140;
const TILT = (-28 * Math.PI) / 180;

function onRing(deg: number) {
  const t = (deg * Math.PI) / 180;
  const x = RX * Math.cos(t);
  const y = RY * Math.sin(t);
  return {
    left: `${(((CX + x * Math.cos(TILT) - y * Math.sin(TILT)) / W) * 100).toFixed(2)}%`,
    top: `${(((CY + x * Math.sin(TILT) + y * Math.cos(TILT)) / H) * 100).toFixed(2)}%`,
  };
}

const HERO_ORBS: { icon: LucideIcon; deg: number; size: number; delay: string }[] = [
  { icon: Fingerprint, deg: 238, size: 76, delay: "0s" },
  { icon: ShieldCheck, deg: 290, size: 46, delay: "1.2s" },
  { icon: ScanFace, deg: 0, size: 84, delay: "0.6s" },
  { icon: AudioWaveform, deg: 92, size: 74, delay: "1.8s" },
  { icon: ImageIcon, deg: 150, size: 70, delay: "0.9s" },
];

export function HeroOrbit({ className }: { className?: string }) {
  const lines = Array.from({ length: 16 }, (_, i) => i);
  return (
    <div className={cn("relative mx-auto aspect-[560/480] w-full max-w-[560px]", className)} aria-hidden>
      <svg viewBox={`0 0 ${W} ${H}`} className="wave-ring absolute inset-0 h-full w-full">
        <defs>
          <linearGradient id="ring-stroke" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#61f393" stopOpacity="0.55" />
            <stop offset="0.5" stopColor="#4c93ee" stopOpacity="0.25" />
            <stop offset="1" stopColor="#61f393" stopOpacity="0.5" />
          </linearGradient>
        </defs>
        <g transform={`rotate(-28 ${CX} ${CY})`}>
          {lines.map((i) => (
            <ellipse
              key={i}
              cx={CX}
              cy={CY}
              rx={RX - 18 + i * 2.6}
              ry={RY - 22 + ((i * 7) % 16) * 2.4}
              fill="none"
              stroke="url(#ring-stroke)"
              strokeWidth="0.8"
              opacity={0.35 + (i % 4) * 0.12}
              style={{ animationDelay: `${-i * 0.55}s` }}
            />
          ))}
        </g>
      </svg>
      {HERO_ORBS.map((o, i) => (
        <span
          key={i}
          className="orb"
          style={{ ...onRing(o.deg), ["--s" as string]: `${o.size}px`, animationDelay: o.delay }}
        >
          <span className="orb-core">
            <o.icon style={{ width: o.size * 0.3, height: o.size * 0.3 }} strokeWidth={2.2} />
          </span>
        </span>
      ))}
    </div>
  );
}

/* Feature visual: a big glossy device with a glowing screen. */
export function DeviceOrb({ icon: Icon, className }: { icon: LucideIcon; className?: string }) {
  return (
    <div className={cn("device", className)} aria-hidden>
      <div className="device-ring" />
      <div className="device-shadow" />
      <div className="device-ball">
        <div className="device-screen">
          <Icon className="h-[38%] w-[38%]" strokeWidth={1.8} />
        </div>
      </div>
    </div>
  );
}

export const FEATURE_ICONS = { ImageIcon, Video, AudioWaveform, Fingerprint, ScanFace, ShieldCheck };
