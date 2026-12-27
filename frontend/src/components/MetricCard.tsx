import React from 'react';

interface MetricCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  badge?: string;
  badgePositive?: boolean;
  icon?: React.ReactNode;
  variant?: 'default' | 'compact';
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  subtext,
  badge,
  badgePositive = true,
  icon,
  variant = 'default',
}) => {
  const padding = variant === 'compact' ? 'p-4' : 'p-5';
  const valueClass =
    variant === 'compact'
      ? 'text-2xl font-extrabold text-stone-900 tracking-tight tabular-nums'
      : 'text-3xl font-extrabold text-stone-900 tracking-tight tabular-nums';

  return (
    <div
      className={`bg-white border border-surface-border rounded-xl ${padding} shadow-sm hover:border-sage-300 transition-colors`}
    >
      <div className="flex items-center justify-between text-stone-500 mb-1.5 gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider truncate">{label}</span>
        {icon && <div className="text-sage-600 flex-shrink-0">{icon}</div>}
      </div>
      <div className="flex items-baseline gap-2 min-w-0">
        <span className={`${valueClass} truncate`}>{value}</span>
        {badge && (
          <span
            className={`text-xs font-semibold px-2 py-0.5 rounded-full flex-shrink-0 ${
              badgePositive
                ? 'bg-emerald-50 text-emerald-700 border border-emerald-100'
                : 'bg-amber-50 text-amber-800 border border-amber-200'
            }`}
          >
            {badge}
          </span>
        )}
      </div>
      {subtext && <p className="text-[11px] text-stone-500 mt-1">{subtext}</p>}
    </div>
  );
};
