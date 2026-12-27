import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  Copy,
  KeyRound,
  RefreshCw,
  Terminal,
  Trash2,
} from 'lucide-react';
import { ServingApiKeyRecord } from '../types';
import {
  createServingApiKey,
  fetchServingApiKeys,
  revokeServingApiKey,
  rotateServingApiKey,
} from '../services/api';

interface OpenAIServingPanelProps {
  runId: string;
}

export const OpenAIServingPanel: React.FC<OpenAIServingPanelProps> = ({ runId }) => {
  const [keys, setKeys] = useState<ServingApiKeyRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [newKeyName, setNewKeyName] = useState<string>('Local Client');
  const [creating, setCreating] = useState<boolean>(false);
  const [revealedToken, setRevealedToken] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const loadKeys = (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    fetchServingApiKeys(signal)
      .then((res) => {
        if (!signal?.aborted) setKeys(res.keys || []);
      })
      .catch((err) => {
        if (!signal?.aborted) setError(err.message || 'Failed to load API keys.');
      })
      .finally(() => {
        if (!signal?.aborted) setLoading(false);
      });
  };

  useEffect(() => {
    const controller = new AbortController();
    loadKeys(controller.signal);
    return () => controller.abort();
  }, []);

  const handleCopy = (label: string, value: string) => {
    if (!navigator.clipboard?.writeText) return;
    navigator.clipboard
      .writeText(value)
      .then(() => {
        setCopiedKey(label);
        setTimeout(() => setCopiedKey(null), 1800);
      })
      .catch(() => {});
  };

  const handleCreate = async () => {
    setCreating(true);
    setError(null);
    try {
      const res = await createServingApiKey(newKeyName.trim() || 'Local Client');
      setRevealedToken(res.api_key);
      setKeys((prev) => [...prev, res.key]);
    } catch (err: any) {
      setError(err.message || 'Failed to create API key.');
    } finally {
      setCreating(false);
    }
  };

  const handleRotate = async (keyId: string) => {
    setError(null);
    try {
      const res = await rotateServingApiKey(keyId);
      setRevealedToken(res.api_key);
      setKeys((prev) =>
        prev
          .map((item) =>
            item.key_id === keyId ? { ...item, active: false, revoked_at: res.key.created_at } : item
          )
          .concat(res.key)
      );
    } catch (err: any) {
      setError(err.message || 'Failed to rotate API key.');
    }
  };

  const handleRevoke = async (keyId: string) => {
    setError(null);
    try {
      const res = await revokeServingApiKey(keyId);
      setKeys((prev) => prev.map((item) => (item.key_id === keyId ? res.key : item)));
    } catch (err: any) {
      setError(err.message || 'Failed to revoke API key.');
    }
  };

  const baseOrigin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'http://127.0.0.1:8765';
  const curlSnippet = `curl ${baseOrigin}/v1/chat/completions \\
  -H "Authorization: Bearer <sk-pq-...>" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${runId}","messages":[{"role":"user","content":"Summarize structured pruning."}],"stream":false}'`;

  const pythonSnippet = `from openai import OpenAI

client = OpenAI(base_url="${baseOrigin}/v1", api_key="<sk-pq-...>")
resp = client.chat.completions.create(
    model="${runId}",
    messages=[{"role": "user", "content": "Summarize structured pruning."}],
)
print(resp.choices[0].message.content)`;

  return (
    <div className="space-y-4">
      <div className="bg-surface-50 border border-surface-border rounded-xl p-4 space-y-3">
        <div>
          <h3 className="text-xs font-bold text-stone-900">OpenAI-Compatible Serving Keys</h3>
          <p className="text-xs text-stone-600 mt-0.5">
            Serve verified completed runs through <code className="font-mono">/v1/models</code> and{' '}
            <code className="font-mono">/v1/chat/completions</code>. Only SHA-256 hashes are saved on disk.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            value={newKeyName}
            onChange={(e) => setNewKeyName(e.target.value)}
            placeholder="Key label (e.g. Cursor, CLI)"
            className="rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs text-stone-900 w-56"
          />
          <button
            type="button"
            disabled={creating}
            onClick={handleCreate}
            className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-3.5 py-1.5 rounded-lg disabled:opacity-40"
          >
            <KeyRound className="w-3.5 h-3.5" />
            <span>{creating ? 'Generating…' : 'Create API Key'}</span>
          </button>
        </div>

        {revealedToken && (
          <div className="bg-amber-50 border border-amber-200 rounded-xl p-3 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-bold text-amber-900">
                Copy this key now — it will not be shown again
              </span>
              <button
                type="button"
                onClick={() => handleCopy('raw-token', revealedToken)}
                className="text-[11px] font-semibold text-amber-900 hover:underline inline-flex items-center gap-1"
              >
                <Copy className="w-3 h-3" />
                <span>{copiedKey === 'raw-token' ? 'Copied' : 'Copy key'}</span>
              </button>
            </div>
            <pre className="text-[11px] font-mono bg-white border border-amber-200 rounded-lg px-2.5 py-1.5 break-all text-stone-900">
              {revealedToken}
            </pre>
          </div>
        )}

        {error && (
          <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {loading ? (
          <p className="text-xs text-stone-500">Loading serving keys…</p>
        ) : keys.length === 0 ? (
          <p className="text-xs text-stone-500">No API keys created yet.</p>
        ) : (
          <div className="divide-y divide-surface-border border border-surface-border rounded-xl bg-white">
            {keys.map((item) => (
              <div key={item.key_id} className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-xs">
                <div className="space-y-0.5 min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-stone-900">{item.name}</span>
                    <span
                      className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                        item.active
                          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                          : 'bg-stone-100 text-stone-500 border border-stone-200'
                      }`}
                    >
                      {item.active ? 'Active' : 'Revoked'}
                    </span>
                  </div>
                  <div className="text-[11px] font-mono text-stone-500">
                    {item.prefix} · {item.key_id}
                  </div>
                </div>
                {item.active && (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleRotate(item.key_id)}
                      className="inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1 rounded-lg border border-surface-border hover:bg-surface-50 text-stone-700"
                    >
                      <RefreshCw className="w-3 h-3" />
                      <span>Rotate</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleRevoke(item.key_id)}
                      className="inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1 rounded-lg border border-rose-200 hover:bg-rose-50 text-rose-700"
                    >
                      <Trash2 className="w-3 h-3" />
                      <span>Revoke</span>
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="space-y-2.5">
        <div className="space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-stone-700 inline-flex items-center gap-1">
              <Terminal className="w-3 h-3 text-sage-700" />
              cURL Example
            </span>
            <button
              type="button"
              onClick={() => handleCopy('curl', curlSnippet)}
              className="text-[11px] font-semibold text-sage-700 hover:text-sage-900 inline-flex items-center gap-1"
            >
              <Copy className="w-3 h-3" />
              <span>{copiedKey === 'curl' ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
          <pre className="bg-stone-900 text-stone-100 p-3 rounded-xl text-[11px] font-mono overflow-x-auto whitespace-pre-wrap break-all">
            {curlSnippet}
          </pre>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-stone-700 inline-flex items-center gap-1">
              <Terminal className="w-3 h-3 text-sage-700" />
              OpenAI Python SDK
            </span>
            <button
              type="button"
              onClick={() => handleCopy('python', pythonSnippet)}
              className="text-[11px] font-semibold text-sage-700 hover:text-sage-900 inline-flex items-center gap-1"
            >
              <Copy className="w-3 h-3" />
              <span>{copiedKey === 'python' ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
          <pre className="bg-stone-900 text-stone-100 p-3 rounded-xl text-[11px] font-mono overflow-x-auto whitespace-pre-wrap break-all">
            {pythonSnippet}
          </pre>
        </div>
      </div>
    </div>
  );
};
