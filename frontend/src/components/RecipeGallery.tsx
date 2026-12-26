import React from 'react';
import { Sparkles, Cpu } from 'lucide-react';
import { PruningRecipe } from '../types';

interface RecipeGalleryProps {
  recipes: PruningRecipe[];
  selectedRecipeId: string | null;
  onSelect: (recipe: PruningRecipe) => void;
}

export const RecipeGallery: React.FC<RecipeGalleryProps> = ({
  recipes,
  selectedRecipeId,
  onSelect,
}) => {
  if (!recipes.length) return null;

  return (
    <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
      <div className="flex items-center justify-between gap-2">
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
          {recipes.length} recipes
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {recipes.map((recipe) => {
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
    </div>
  );
};
