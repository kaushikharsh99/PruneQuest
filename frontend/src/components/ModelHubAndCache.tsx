import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  HardDrive,
  Search,
  Trash2,
} from 'lucide-react';
import {
  HubModelSearchItem,
  LocalCacheSummary,
} from '../types';
import {
  deleteLocalCacheItem,
  fetchLocalModelCache,
  searchHubModels,
} from '../services/api';

interface ModelHubAndCacheProps {
  onSelectModel: (modelId: string) => void;
  defaultOpen?: boolean;
}

const FAMILY_FILTERS = ['All', 'Qwen2', 'Llama', 'Mistral', 'Gemma', 'Phi'] as const;

export const ModelHubAndCache: React.FC<ModelHubAndCacheProps> = ({
  onSelectModel,
  defaultOpen = false,
}) => {
  const [open, setOpen] = useState(defaultOpen);
  const [tab, setTab] = useState<'hub' | 'cache'>('hub');

  // Hub search state
  const [query, setQuery] = useState('');
  const [familyFilter, setFamilyFilter] = useState<string>('All');
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hubResults, setHubResults] = useState<HubModelSearchItem[]>([]);
  const [offlineMsg, setOfflineMsg] = useState<string | null>(null);

  // Cache state
  const [cacheData, setCacheData] = useState<LocalCacheSummary | null>(null);
  const [loadingCache, setLoadingCache] = useState(false);
  const [cacheError, setCacheError] = useState<string | null>(null);
  const [confirmTarget, setConfirmTarget] = useState<string | null>(null);

  const loadCache = () => {
    setLoadingCache(true);
    setCacheError(null);
    fetchLocalModelCache()
      .then((res) => setCacheData(res))
      .catch((err) => setCacheError(err.message || 'Failed to inspect local cache.'))
      .finally(() => setLoadingCache(false));
  };

  useEffect(() => {
    if (open && tab === 'cache' && !cacheData && !loadingCache) {
      loadCache();
    }
  }, [open, tab]);

  const handleSearch = async () => {
    setSearching(true);
    setSearchError(null);
    setOfflineMsg(null);
    try {
      const res = await searchHubModels(
        query.trim(),
        familyFilter === 'All' ? undefined : familyFilter
      );
      setHubResults(res.results || []);
      if (!res.online) {
        setOfflineMsg(res.error || 'Hugging Face Hub is currently unreachable (offline mode).');
      }
    } catch (err: any) {
      setSearchError(err.message || 'Hub search failed.');
    } finally {
      setSearching(false);
    }
  };

  const handleDelete = async (
    kind: 'hf_cache' | 'run_intermediate',
    id: string,
    runId?: string
  ) => {
    setCacheError(null);
    try {
      await deleteLocalCacheItem({ kind, id, run_id: runId, confirm: true });
      setConfirmTarget(null);
      loadCache();
    } catch (err: any) {
      setCacheError(err.message || 'Failed to delete cached item.');
    }
  };

  return (
    <div className="border border-surface-border rounded-xl bg-surface-50/70">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between px-3.5 py-2.5 text-xs font-semibold text-stone-700 hover:text-stone-900"
      >
        <span className="inline-flex items-center gap-1.5">
          <Search className="w-3.5 h-3.5 text-sage-700" />
          Browse Hugging Face Hub &amp; Local Cache / Disk Cleanup
        </span>
        <span className="text-[11px] text-sage-700">{open ? 'Hide' : 'Open'}</span>
      </button>

      {open && (
        <div className="border-t border-surface-border p-3.5 space-y-3 bg-white rounded-b-xl">
          <div className="inline-flex bg-surface-100 border border-surface-border rounded-lg p-0.5 gap-0.5 text-xs">
            <button
              type="button"
              onClick={() => setTab('hub')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md font-semibold ${
                tab === 'hub' ? 'bg-white text-sage-800 shadow-sm' : 'text-stone-600'
              }`}
            >
              <Search className="w-3 h-3" />
              Hub Search
            </button>
            <button
              type="button"
              onClick={() => setTab('cache')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md font-semibold ${
                tab === 'cache' ? 'bg-white text-sage-800 shadow-sm' : 'text-stone-600'
              }`}
            >
              <HardDrive className="w-3 h-3" />
              Local Cache &amp; Disk
            </button>
          </div>

          {tab === 'hub' && (
            <div className="space-y-3 text-xs">
              <div className="flex flex-wrap gap-2">
                <input
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      handleSearch();
                    }
                  }}
                  placeholder="Search Hugging Face models (e.g. qwen2.5, llama-3.2, gemma)"
                  className="flex-1 min-w-[220px] rounded-lg border border-surface-border bg-surface-50 px-3 py-1.5 text-xs"
                />
                <button
                  type="button"
                  disabled={searching}
                  onClick={handleSearch}
                  className="rounded-lg bg-sage-700 hover:bg-sage-800 text-white px-3.5 py-1.5 font-semibold disabled:opacity-50"
                >
                  {searching ? 'Searching…' : 'Search Hub'}
                </button>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {FAMILY_FILTERS.map((fam) => (
                  <button
                    key={fam}
                    type="button"
                    onClick={() => setFamilyFilter(fam)}
                    className={`px-2.5 py-0.5 rounded-full border text-[11px] font-medium ${
                      familyFilter === fam
                        ? 'bg-sage-100 border-sage-400 text-sage-900'
                        : 'bg-surface-50 border-surface-border text-stone-600'
                    }`}
                  >
                    {fam}
                  </button>
                ))}
              </div>

              {offlineMsg && (
                <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-amber-900">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{offlineMsg}</span>
                </div>
              )}
              {searchError && <p role="alert" className="text-rose-700">{searchError}</p>}

              {hubResults.length > 0 && (
                <div className="divide-y divide-surface-border border border-surface-border rounded-lg max-h-60 overflow-y-auto">
                  {hubResults.map((item) => (
                    <div key={item.model_id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
                      <div className="min-w-0 space-y-0.5">
                        <div className="font-mono font-semibold text-stone-900 truncate">{item.model_id}</div>
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-stone-500">
                          <span
                            className={`rounded px-1.5 py-0.5 font-semibold ${
                              item.compatible
                                ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                                : 'bg-amber-50 text-amber-800 border border-amber-200'
                            }`}
                          >
                            {item.compatibility_badge}
                          </span>
                          <span>{item.downloads.toLocaleString()} downloads</span>
                          {item.gated && <span className="text-amber-700">Gated</span>}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          onSelectModel(item.model_id);
                          setOpen(false);
                        }}
                        className="rounded-lg border border-sage-300 bg-sage-50 hover:bg-sage-100 text-sage-900 px-2.5 py-1 font-semibold"
                      >
                        Use model
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {tab === 'cache' && (
            <div className="space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                {cacheData && (
                  <p className="text-stone-600">
                    Free disk: <span className="font-mono font-semibold">{cacheData.free_disk_gb} GB</span> · HF cache:{' '}
                    <span className="font-mono font-semibold">{cacheData.hf_cache_total_mb} MB</span> · Intermediates:{' '}
                    <span className="font-mono font-semibold">{cacheData.runs_intermediate_total_mb} MB</span>
                  </p>
                )}
                <button
                  type="button"
                  onClick={loadCache}
                  disabled={loadingCache}
                  className="text-[11px] font-semibold text-sage-700 hover:underline"
                >
                  {loadingCache ? 'Scanning…' : 'Rescan'}
                </button>
              </div>

              {cacheError && <p role="alert" className="text-rose-700">{cacheError}</p>}

              {cacheData && (
                <>
                  <div className="space-y-1.5">
                    <h4 className="font-semibold text-stone-800">Cached Hugging Face Models ({cacheData.hf_models.length})</h4>
                    {cacheData.hf_models.length === 0 ? (
                      <p className="text-stone-500">No cached Hugging Face model directories found.</p>
                    ) : (
                      <div className="divide-y divide-surface-border border border-surface-border rounded-lg">
                        {cacheData.hf_models.map((m) => {
                          const key = `hf:${m.dir_name}`;
                          return (
                            <div key={key} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
                              <div className="min-w-0">
                                <div className="font-mono font-semibold text-stone-900 truncate">{m.repo_id}</div>
                                <div className="text-[11px] text-stone-500 font-mono">
                                  {m.size_mb} MB · {m.revisions_count} snapshot(s)
                                </div>
                              </div>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={() => onSelectModel(m.repo_id)}
                                  className="rounded border border-surface-border px-2 py-1 font-semibold text-stone-700"
                                >
                                  Use
                                </button>
                                {confirmTarget === key ? (
                                  <button
                                    type="button"
                                    onClick={() => handleDelete('hf_cache', m.dir_name)}
                                    className="rounded bg-rose-600 text-white px-2.5 py-1 font-semibold"
                                  >
                                    Confirm Delete
                                  </button>
                                ) : (
                                  <button
                                    type="button"
                                    onClick={() => setConfirmTarget(key)}
                                    className="inline-flex items-center gap-1 rounded border border-rose-200 px-2 py-1 font-semibold text-rose-700 hover:bg-rose-50"
                                  >
                                    <Trash2 className="w-3 h-3" />
                                    Delete
                                  </button>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  <div className="space-y-1.5">
                    <h4 className="font-semibold text-stone-800">
                      Removable Intermediate Run Checkpoints ({cacheData.runs_intermediates.length})
                    </h4>
                    {cacheData.runs_intermediates.length === 0 ? (
                      <p className="text-stone-500">No removable intermediate checkpoints detected.</p>
                    ) : (
                      <div className="divide-y divide-surface-border border border-surface-border rounded-lg">
                        {cacheData.runs_intermediates.map((item) => {
                          const key = `inter:${item.run_id}:${item.name}`;
                          return (
                            <div key={key} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
                              <div>
                                <div className="font-mono font-semibold text-stone-900">
                                  {item.run_id} / {item.name}
                                </div>
                                <div className="text-[11px] text-stone-500 font-mono">{item.size_mb} MB</div>
                              </div>
                              {item.is_active_run ? (
                                <span className="text-[11px] text-amber-800 font-semibold">Active run</span>
                              ) : confirmTarget === key ? (
                                <button
                                  type="button"
                                  onClick={() => handleDelete('run_intermediate', item.name, item.run_id)}
                                  className="rounded bg-rose-600 text-white px-2.5 py-1 font-semibold"
                                >
                                  Confirm Delete
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => setConfirmTarget(key)}
                                  className="inline-flex items-center gap-1 rounded border border-rose-200 px-2 py-1 font-semibold text-rose-700 hover:bg-rose-50"
                                >
                                  <Trash2 className="w-3 h-3" />
                                  Delete
                                </button>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
