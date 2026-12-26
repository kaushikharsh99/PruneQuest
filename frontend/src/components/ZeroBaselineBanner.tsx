import React from 'react';
import { AlertTriangle } from 'lucide-react';

interface ZeroBaselineBannerProps {
  benchmark?: string;
}

export const ZeroBaselineBanner: React.FC<ZeroBaselineBannerProps> = ({ benchmark }) => {
  const target = benchmark ? ` on "${benchmark}"` : '';
  return (
    <div
      role="alert"
      className="bg-amber-50 border border-amber-300 rounded-xl p-4 text-xs text-amber-950 flex items-start gap-3"
    >
      <AlertTriangle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
      <div className="space-y-1">
        <p className="font-bold">Unpruned baseline scored 0.0%{target}</p>
        <p className="text-amber-900 leading-relaxed">
          Accuracy retention cannot be meaningfully computed when the baseline accuracy is 0.0%.
          Verify the dataset columns, prompt formatting, scorer/metric, and evaluation sample size
          before trusting any pruned checkpoint from this run.
        </p>
      </div>
    </div>
  );
};
