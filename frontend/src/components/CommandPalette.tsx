import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, HardDrive, Home, Library, Search, Settings, Sparkles, X } from 'lucide-react';
import { PruningRecipe, RunSummaryItem } from '../types';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  runs: RunSummaryItem[];
  recipes: PruningRecipe[];
  onNavigate: (tab: string, runId?: string) => void;
  onSelectRecipe: (recipe: PruningRecipe) => void;
}

interface PaletteEntry {
  key: string;
  group: string;
  label: string;
  hint?: string;
  icon: React.ComponentType<{ className?: string }>;
  action: () => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  runs,
  recipes,
  onNavigate,
  onSelectRecipe,
}) => {
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActiveIndex(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const entries = useMemo<PaletteEntry[]>(() => {
    const pages: PaletteEntry[] = [
      { key: 'p-home', group: 'Pages', label: 'Overview', hint: '/', icon: Home, action: () => onNavigate('home') },
      { key: 'p-new', group: 'Pages', label: 'New Optimization', hint: '/new', icon: Sparkles, action: () => onNavigate('new') },
      { key: 'p-recipes', group: 'Pages', label: 'Recipe Gallery', hint: '/recipes', icon: BookOpen, action: () => onNavigate('recipes') },
      { key: 'p-library', group: 'Pages', label: 'Experiment Library', hint: '/library', icon: Library, action: () => onNavigate('library') },
      { key: 'p-models', group: 'Pages', label: 'Models & Cache', hint: '/models', icon: HardDrive, action: () => onNavigate('models') },
      { key: 'p-settings', group: 'Pages', label: 'Settings & Diagnostics', hint: '/settings', icon: Settings, action: () => onNavigate('settings') },
    ];
    const runEntries: PaletteEntry[] = runs.slice(0, 12).map((run) => ({
      key: `r-${run.run_id}`,
      group: 'Runs',
      label: run.display_name || run.run_id,
      hint: `${run.model_id} · ${run.status}`,
      icon: Library,
      action: () =>
        onNavigate(run.status === 'running' ? 'running' : 'results', run.run_id),
    }));
    const recipeEntries: PaletteEntry[] = recipes.map((recipe) => ({
      key: `rc-${recipe.id}`,
      group: 'Recipes',
      label: recipe.title,
      hint: `${recipe.model_id} · ${recipe.benchmark}`,
      icon: BookOpen,
      action: () => onSelectRecipe(recipe),
    }));
    return [...pages, ...runEntries, ...recipeEntries];
  }, [runs, recipes, onNavigate, onSelectRecipe]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return entries;
    return entries.filter((item) =>
      `${item.group} ${item.label} ${item.hint || ''}`.toLowerCase().includes(q)
    );
  }, [entries, query]);

  if (!open) return null;

  const runAction = (item?: PaletteEntry) => {
    if (!item) return;
    item.action();
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4 bg-stone-900/40 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Command palette"
        className="w-full max-w-lg bg-white border border-surface-border rounded-2xl shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={(e) => {
          if (e.key === 'Escape') onClose();
          else if (e.key === 'ArrowDown') {
            e.preventDefault();
            setActiveIndex((idx) => Math.min(filtered.length - 1, idx + 1));
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            setActiveIndex((idx) => Math.max(0, idx - 1));
          } else if (e.key === 'Enter') {
            e.preventDefault();
            runAction(filtered[activeIndex]);
          }
        }}
      >
        <div className="flex items-center gap-2.5 px-4 py-3 border-b border-surface-border">
          <Search className="w-4 h-4 text-stone-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIndex(0);
            }}
            placeholder="Jump to a page, run, or recipe…"
            className="flex-1 text-sm text-stone-900 placeholder:text-stone-400 focus:outline-none bg-transparent"
          />
          <button
            type="button"
            aria-label="Close command palette"
            onClick={onClose}
            className="p-1 rounded-lg text-stone-400 hover:bg-surface-100 hover:text-stone-700"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="max-h-80 overflow-y-auto p-2 space-y-0.5">
          {filtered.length === 0 ? (
            <p className="py-8 text-center text-xs text-stone-500">No matching commands found.</p>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.key}
                  type="button"
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => runAction(item)}
                  className={`w-full flex items-center justify-between gap-3 px-3 py-2 rounded-lg text-left text-xs transition-colors ${
                    idx === activeIndex ? 'bg-sage-50 text-sage-900' : 'text-stone-700 hover:bg-surface-50'
                  }`}
                >
                  <span className="inline-flex items-center gap-2.5 min-w-0">
                    <Icon className="w-3.5 h-3.5 text-sage-700 shrink-0" />
                    <span className="font-semibold truncate">{item.label}</span>
                  </span>
                  <span className="text-[11px] font-mono text-stone-400 truncate max-w-[200px]">
                    {item.hint || item.group}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
