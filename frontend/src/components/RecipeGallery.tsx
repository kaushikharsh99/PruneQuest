import React, { useMemo, useState } from 'react';
import { Sparkles, Cpu, Search } from 'lucide-react';
import { PruningRecipe } from '../types';

interface RecipeGalleryProps {
  recipes: PruningRecipe[];
  selectedRecipeId: string | null;
  onSelect: (recipe: PruningRecipe) => void;
}

const RECIPE_FILTERS = ['All', 'Qwen', 'Llama', 'Mistral', '≤ 6 GB VRAM'] as const;

export const RecipeGallery: React.FC<RecipeGalleryProps> = ({
  recipes,
  selectedRecipeId,
  onSelect,
}) => {
  const [filterChip, setFilterChip] = useState<(typeof RECIPE_FILTERS)[number]>('All');
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return recipes.filter((recipe) => {
      if (filterChip === '≤ 6 GB VRAM' && recipe.estimated_min_vram_gb > 6) return false;
      if (
        filterChip !== 'All' &&
        filterChip !== '≤ 6 GB VRAM' &&
        !`${recipe.family} ${recipe.model_id} ${recipe.title}`.toLowerCase().includes(filterChip.toLowerCase())
      ) {
        return false;
      }
      if (!q) return true;
      return `${recipe.title} ${recipe.description} ${recipe.model_id} ${recipe.benchmark} ${recipe.strategy}`
        .toLowerCase()
        .includes(q);
    });
  }, [recipes, filterChip, query]);

  if (!recipes.length) return null;

  return (
    <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold text-stone-900 inline-flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-sage-700" />
            <span>Quick-Start Recipe Gallery</span>
          </h2>
          <p className="text-xs text-stone-500 mt-0.5">
            One-click starting configurations with estimated VRAM headroom. Review settings below before launching.
          </p>
        </div>
        <span className="text-[11px] font-semibold text-stone-500">
          {filtered.length} of {recipes.length} recipes
        </span>
      </div>

      {/* Search & Filter Chips */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {RECIPE_FILTERS.map((chip) => (
            <button
              key={chip}
              type="button"
              onClick={() => setFilterChip(chip)}
              className={`px-2.5 py-1 rounded-full text-[11px] font-semibold border transition-colors ${
                filterChip === chip
                  ? 'bg-sage-700 text-white border-sage-700'
                  : 'bg-surface-50 text-stone-600 border-surface-border hover:bg-surface-100'
              }`}
            >
              {chip}
            </button>
          ))}
        </div>
        <div className="relative w-full sm:w-56">
          <Search className="w-3.5 h-3.5 text-stone-400 absolute left-2.5 top-2" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter recipes…"
            className="w-full pl-8 pr-2.5 py-1 rounded-lg border border-surface-border bg-surface-50 text-xs"
          />
        </div>
      </div>

      {filtered.length === 0 ? (
        <p className="text-xs text-stone-500 py-4 text-center">No recipes match the current filter.</p>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {filtered.map((recipe) => {
            const active = selectedRecipeId === recipe.id;
            return (
              <button
                key={recipe.id}
                type="button"
                onClick={() => onSelect(recipe)}
                className={`text-left rounded-xl border p-4 transition-all space-y-2 ${
                  active
                    ? 'border-sage-600 bg-sage-50/70 ring-2 ring-sage-500/20'
                    : 'border-surface-border bg-surface-50 hover:bg-surface-100'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="text-xs font-bold text-stone-900 leading-snug">
                    {recipe.title}
                  </span>
                  <span className="text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded bg-white border border-surface-border text-stone-600 shrink-0">
                    {recipe.params_label}
                  </span>
                </div>

                <p className="text-[11px] text-stone-600 leading-relaxed">
                  {recipe.description}
                </p>

                <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[10px] font-medium">
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-white border border-surface-border text-stone-700">
                    <Cpu className="w-3 h-3 text-sage-700" />
                    ~{recipe.estimated_min_vram_gb.toFixed(1)} GB VRAM
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-sage-100 text-sage-900 capitalize">
                    {recipe.strategy}
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-white border border-surface-border text-stone-700">
                    {recipe.benchmark}
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-white border border-surface-border text-stone-700">
                    ≥{Math.round(recipe.retain * 100)}% target
                  </span>
                  {recipe.requires_eval_extra && (
                    <span className="px-2 py-0.5 rounded-full bg-amber-50 border border-amber-200 text-amber-800">
                      eval extra
                    </span>
                  )}
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
