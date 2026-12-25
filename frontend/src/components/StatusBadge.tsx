import type { SafetyCode } from '../types';

const STYLES: Record<SafetyCode, { bg: string; border: string; text: string; dot: string; label: string }> = {
  GREEN: {
    bg: 'bg-lime-500/10',
    border: 'border-lime-400/40',
    text: 'text-lime-400',
    dot: 'bg-lime-400',
    label: 'SAFE',
  },
  YELLOW: {
    bg: 'bg-amber-500/10',
    border: 'border-amber-400/40',
    text: 'text-amber-300',
    dot: 'bg-amber-400',
    label: 'WARNING',
  },
  RED: {
    bg: 'bg-red-500/15',
    border: 'border-red-500/50',
    text: 'text-red-400',
    dot: 'bg-red-500 animate-pulse',
    label: 'CRITICAL',
  },
  GREY: {
    bg: 'bg-zinc-500/10',
    border: 'border-zinc-500/35',
    text: 'text-zinc-400',
    dot: 'bg-zinc-400',
    label: 'UNKNOWN',
  },
};

export function StatusBadge({ code, label }: { code: SafetyCode; label?: string }) {
  const st = STYLES[code] ?? STYLES.GREY;
  return (
    <span
      className={`inline-flex items-center gap-2 px-3 py-1 rounded-full border text-xs font-semibold tracking-wider uppercase ${st.bg} ${st.border} ${st.text}`}
    >
      <span className={`w-2 h-2 rounded-full ${st.dot}`} />
      {label || st.label}
    </span>
  );
}
