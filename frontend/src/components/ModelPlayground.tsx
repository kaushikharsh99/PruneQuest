import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Cpu,
  MessageSquare,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Square,
  ThumbsUp,
  Trash2,
} from 'lucide-react';
import {
  ChatMessage,
  ChatPresetPrompt,
  ChatSlotResult,
  ChatVoteTally,
  ChatVoteWinner,
  ModelSessionStatus,
} from '../types';
import {
  cancelModelSessionStream,
  fetchChatPresets,
  fetchChatVotes,
  fetchModelSession,
  recordChatVote,
  streamChatSession,
  unloadModelSession,
} from '../services/api';

interface ModelPlaygroundProps {
  runId: string;
  modelId: string;
  checkpointAvailable: boolean;
}

const DEFAULT_PRESETS: ChatPresetPrompt[] = [
  {
    id: 'explain-pruning',
    label: 'Explain Pruning',
    prompt: 'Explain structured neural network pruning in two clear sentences.',
  },
  {
    id: 'math-reasoning',
    label: 'Math Reasoning',
    prompt: 'A store discounts a $80 jacket by 25%, then adds 10% sales tax. What is the final price? Show the steps.',
  },
  {
    id: 'code-python',
    label: 'Python Function',
    prompt: 'Write a concise Python function `is_palindrome(text: str) -> bool` that ignores case and non-alphanumeric characters.',
  },
];

function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
}

export const ModelPlayground: React.FC<ModelPlaygroundProps> = ({
  runId,
  modelId,
  checkpointAvailable,
}) => {
  const [session, setSession] = useState<ModelSessionStatus | null>(null);
  const [presets, setPresets] = useState<ChatPresetPrompt[]>(DEFAULT_PRESETS);
  const [voteTally, setVoteTally] = useState<ChatVoteTally>({
    pruned: 0,
    baseline: 0,
    tie: 0,
    both_bad: 0,
    total: 0,
  });

  const [prompt, setPrompt] = useState<string>(DEFAULT_PRESETS[0].prompt);
  const [systemPrompt, setSystemPrompt] = useState<string>('');
  const [useChatTemplate, setUseChatTemplate] = useState<boolean>(true);
  const [chatTemplate, setChatTemplate] = useState<string>('');
  const [showTemplateSettings, setShowTemplateSettings] = useState<boolean>(false);
  const [multiTurn, setMultiTurn] = useState<boolean>(false);
  const [history, setHistory] = useState<ChatMessage[]>([]);
  const [compareBaseline, setCompareBaseline] = useState<boolean>(true);
  const [maxNewTokens, setMaxNewTokens] = useState<number>(128);
  const [temperature, setTemperature] = useState<number>(0);

  const [streaming, setStreaming] = useState<boolean>(false);
  const [activePhase, setActivePhase] = useState<string>('');
  const [activeStreamId, setActiveStreamId] = useState<string | null>(null);
  const [unloading, setUnloading] = useState<boolean>(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [lastPromptSent, setLastPromptSent] = useState<string>('');
  const [votedWinner, setVotedWinner] = useState<ChatVoteWinner | null>(null);

  const [prunedLiveText, setPrunedLiveText] = useState<string>('');
  const [baselineLiveText, setBaselineLiveText] = useState<string>('');
  const [prunedResult, setPrunedResult] = useState<ChatSlotResult | null>(null);
  const [baselineResult, setBaselineResult] = useState<ChatSlotResult | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef<boolean>(true);

  useEffect(() => {
    mountedRef.current = true;
    const controller = new AbortController();
    fetchChatPresets(runId, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          if (data.presets?.length) setPresets(data.presets);
          setSession(data.session);
        }
      })
      .catch(() => {});
    fetchChatVotes(runId, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted && data.tally) setVoteTally(data.tally);
      })
      .catch(() => {});
    return () => {
      mountedRef.current = false;
      controller.abort();
      abortRef.current?.abort();
    };
  }, [runId]);

  const handleRefreshSession = async () => {
    const status = await fetchModelSession().catch(() => null);
    if (status && mountedRef.current) setSession(status);
  };

  const handleUnload = async () => {
    setUnloading(true);
    setStreamError(null);
    try {
      const res = await unloadModelSession();
      if (mountedRef.current) setSession(res.session);
    } catch (err: any) {
      if (mountedRef.current) setStreamError(err.message || 'Failed to unload model.');
    } finally {
      if (mountedRef.current) setUnloading(false);
    }
  };

  const handleStop = async () => {
    const sid = activeStreamId;
    abortRef.current?.abort();
    await cancelModelSessionStream(sid || undefined);
    if (mountedRef.current) {
      setActivePhase('Stopping…');
    }
  };

  const handleClearHistory = () => {
    setHistory([]);
    setPrunedLiveText('');
    setBaselineLiveText('');
    setPrunedResult(null);
    setBaselineResult(null);
    setVotedWinner(null);
    setStreamError(null);
  };

  const handleSend = async () => {
    const cleanPrompt = prompt.trim();
    if (!cleanPrompt || streaming) return;

    const turnMessages: ChatMessage[] = multiTurn
      ? [...history, { role: 'user', content: cleanPrompt }]
      : [{ role: 'user', content: cleanPrompt }];

    setStreaming(true);
    setStreamError(null);
    setActivePhase('Connecting…');
    setPrunedLiveText('');
    setBaselineLiveText('');
    setPrunedResult(null);
    setBaselineResult(null);
    setVotedWinner(null);
    setLastPromptSent(cleanPrompt);

    const controller = new AbortController();
    abortRef.current = controller;
    let latestPrunedText = '';

    try {
      await streamChatSession(
        runId,
        {
          messages: turnMessages,
          mode: compareBaseline ? 'battle' : 'pruned',
          system_prompt: systemPrompt.trim() || undefined,
          use_chat_template: useChatTemplate,
          chat_template: chatTemplate.trim() || undefined,
          max_new_tokens: maxNewTokens,
          temperature,
        },
        {
          onSession: (ev) => {
            if (!mountedRef.current) return;
            setActiveStreamId(ev.stream_id);
            const label = ev.slot === 'baseline' ? 'Baseline' : 'Pruned';
            if (ev.phase === 'loading') {
              setActivePhase(`Loading ${label} model…`);
            } else {
              setActivePhase(
                ev.cache_hit
                  ? `Streaming ${label} (warm session)…`
                  : `Streaming ${label}…`
              );
            }
          },
          onToken: (ev) => {
            if (!mountedRef.current) return;
            if (ev.slot === 'pruned') {
              latestPrunedText += ev.text;
              setPrunedLiveText((prev) => prev + ev.text);
            } else {
              setBaselineLiveText((prev) => prev + ev.text);
            }
          },
          onSlotDone: (ev) => {
            if (!mountedRef.current) return;
            if (ev.slot === 'pruned') {
              latestPrunedText = ev.output_text;
              setPrunedResult(ev);
              setPrunedLiveText(ev.output_text);
            } else {
              setBaselineResult(ev);
              setBaselineLiveText(ev.output_text);
            }
          },
          onError: (ev) => {
            if (!mountedRef.current) return;
            setStreamError(`${ev.slot}: ${ev.message}`);
          },
          onDone: (ev) => {
            if (!mountedRef.current) return;
            setSession(ev.session);
          },
        },
        controller.signal
      );

      if (mountedRef.current && multiTurn && latestPrunedText) {
        setHistory([
          ...turnMessages,
          { role: 'assistant', content: latestPrunedText },
        ]);
        setPrompt('');
      }
    } catch (err: any) {
      if (err?.name !== 'AbortError' && mountedRef.current) {
        setStreamError(err.message || 'Streaming chat failed.');
      }
    } finally {
      abortRef.current = null;
      if (mountedRef.current) {
        setStreaming(false);
        setActivePhase('');
        setActiveStreamId(null);
      }
    }
  };

  const handleVote = async (winner: ChatVoteWinner) => {
    if (!lastPromptSent) return;
    try {
      const res = await recordChatVote(runId, {
        prompt: lastPromptSent,
        winner,
        pruned_tokens: prunedResult?.tokens_generated,
        baseline_tokens: baselineResult?.tokens_generated,
        pruned_tokens_per_sec: prunedResult?.tokens_per_sec,
        baseline_tokens_per_sec: baselineResult?.tokens_per_sec,
      });
      if (mountedRef.current) {
        setVoteTally(res.tally);
        setVotedWinner(winner);
      }
    } catch (err: any) {
      if (mountedRef.current) setStreamError(err.message || 'Failed to save vote.');
    }
  };

  const showBattleResults = Boolean(
    compareBaseline && (baselineLiveText || baselineResult || prunedLiveText || prunedResult)
  );
  const canVote = Boolean(
    compareBaseline &&
      !streaming &&
      prunedResult &&
      baselineResult &&
      !prunedResult.error &&
      !baselineResult.error
  );

  return (
    <div className="space-y-4">
      {/* Persistent Model Session Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-surface-50 border border-surface-border rounded-xl px-3.5 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <Cpu className="w-3.5 h-3.5 text-sage-700 shrink-0" />
          {session?.loaded ? (
            <>
              <span className="font-semibold text-emerald-700">Warm session</span>
              <span className="font-mono text-stone-700 truncate max-w-[260px]" title={session.model_ref || ''}>
                {session.model_ref}
              </span>
              <span className="text-[11px] text-stone-500 font-mono">
                {session.device} · TTL {formatDuration(session.expires_in_sec)}
              </span>
            </>
          ) : (
            <span className="text-stone-600">
              Single-slot GPU session idle — model stays warm after first generation (auto-evicts after idle TTL).
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleRefreshSession}
            className="text-[11px] font-semibold text-stone-600 hover:text-stone-900 inline-flex items-center gap-1"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            disabled={!session?.loaded || unloading || streaming}
            onClick={handleUnload}
            className="inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1 rounded-lg border border-surface-border bg-white text-stone-700 hover:bg-rose-50 hover:text-rose-700 hover:border-rose-200 disabled:opacity-40"
          >
            <Trash2 className="w-3 h-3" />
            <span>{unloading ? 'Unloading…' : 'Unload / Free VRAM'}</span>
          </button>
        </div>
      </div>

      {/* Preset Prompt Suite */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[11px] font-semibold text-stone-500 mr-1">Presets:</span>
        {presets.map((preset) => (
          <button
            key={preset.id}
            type="button"
            onClick={() => setPrompt(preset.prompt)}
            className="text-[11px] font-medium px-2.5 py-1 rounded-full border border-surface-border bg-white hover:bg-sage-50 hover:border-sage-300 text-stone-700 transition-colors"
          >
            {preset.label}
          </button>
        ))}
      </div>

      {/* Multi-turn Transcript */}
      {multiTurn && history.length > 0 && (
        <div className="border border-surface-border rounded-xl bg-surface-50 p-3 space-y-2 max-h-56 overflow-y-auto">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-stone-600 inline-flex items-center gap-1">
              <MessageSquare className="w-3 h-3" />
              Conversation history ({Math.floor(history.length / 2)} turns)
            </span>
            <button
              type="button"
              onClick={handleClearHistory}
              className="text-[11px] font-semibold text-stone-500 hover:text-rose-700"
            >
              Clear chat
            </button>
          </div>
          {history.map((msg, idx) => (
            <div
              key={`${msg.role}-${idx}`}
              className={`rounded-lg px-2.5 py-1.5 text-xs ${
                msg.role === 'user'
                  ? 'bg-white border border-surface-border text-stone-800'
                  : 'bg-sage-50 border border-sage-200 text-stone-900'
              }`}
            >
              <span className="font-semibold mr-1.5 capitalize">{msg.role}:</span>
              <span className="whitespace-pre-wrap">{msg.content}</span>
            </div>
          ))}
        </div>
      )}

      {/* Prompt Composer */}
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <label className="text-xs font-semibold text-stone-700">Prompt</label>
          <button
            type="button"
            onClick={() => setShowTemplateSettings((v) => !v)}
            className="text-[11px] font-semibold text-sage-700 hover:text-sage-900 inline-flex items-center gap-1"
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>{showTemplateSettings ? 'Hide chat template' : 'Chat template & system prompt'}</span>
          </button>
        </div>
        <textarea
          rows={3}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder={`Enter a prompt to stream from the pruned checkpoint or battle against ${modelId}...`}
          className="w-full rounded-xl border border-surface-border bg-surface-50 px-3 py-2 text-xs text-stone-900 focus:outline-none focus:ring-2 focus:ring-sage-500/30"
        />
      </div>

      {/* Chat Template & System Prompt Drawer */}
      {showTemplateSettings && (
        <div className="bg-surface-50 border border-surface-border rounded-xl p-3.5 space-y-3">
          <label className="inline-flex items-center gap-2 text-xs text-stone-700 cursor-pointer">
            <input
              type="checkbox"
              checked={useChatTemplate}
              onChange={(e) => setUseChatTemplate(e.target.checked)}
              className="rounded border-surface-border text-sage-700"
            />
            <span>Apply tokenizer chat template (`apply_chat_template`)</span>
          </label>
          <label className="block text-xs text-stone-700 space-y-1">
            <span className="font-semibold">System Prompt (optional)</span>
            <input
              type="text"
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder="e.g. Answer concisely and cite assumptions."
              className="w-full rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs"
            />
          </label>
          <label className="block text-xs text-stone-700 space-y-1">
            <span className="font-semibold">Custom Jinja Chat Template Override (optional)</span>
            <textarea
              rows={2}
              value={chatTemplate}
              onChange={(e) => setChatTemplate(e.target.value)}
              placeholder="Leave blank to use the tokenizer's built-in chat_template..."
              className="w-full rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
            />
          </label>
        </div>
      )}

      {/* Controls Bar */}
      <div className="flex flex-wrap items-end gap-4">
        <label className="text-xs text-stone-700 space-y-1">
          <span className="font-semibold block">Max New Tokens</span>
          <input
            type="number"
            min={1}
            max={1024}
            value={maxNewTokens}
            onChange={(e) => setMaxNewTokens(Number(e.target.value))}
            className="w-24 rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
          />
        </label>
        <label className="text-xs text-stone-700 space-y-1">
          <span className="font-semibold block">Temperature</span>
          <input
            type="number"
            min={0}
            max={2}
            step={0.1}
            value={temperature}
            onChange={(e) => setTemperature(Number(e.target.value))}
            className="w-24 rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
          />
        </label>
        <label className="inline-flex items-center gap-2 text-xs text-stone-700 pb-1.5 cursor-pointer">
          <input
            type="checkbox"
            checked={compareBaseline}
            onChange={(e) => setCompareBaseline(e.target.checked)}
            className="rounded border-surface-border text-sage-700"
          />
          <span>Compare against baseline (Model Battle)</span>
        </label>
        <label className="inline-flex items-center gap-2 text-xs text-stone-700 pb-1.5 cursor-pointer">
          <input
            type="checkbox"
            checked={multiTurn}
            onChange={(e) => setMultiTurn(e.target.checked)}
            className="rounded border-surface-border text-sage-700"
          />
          <span>Multi-turn chat</span>
        </label>

        <div className="flex items-center gap-2 ml-auto">
          {streaming && (
            <button
              type="button"
              onClick={handleStop}
              className="inline-flex items-center gap-1 bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 text-xs font-semibold px-3 py-2 rounded-xl"
            >
              <Square className="w-3 h-3 fill-current" />
              <span>Stop</span>
            </button>
          )}
          <button
            type="button"
            disabled={streaming || !prompt.trim() || !checkpointAvailable}
            onClick={handleSend}
            className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-4 py-2 rounded-xl disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5" />
            <span>{streaming ? activePhase || 'Streaming…' : 'Run Prompt Check'}</span>
          </button>
        </div>
      </div>

      {streamError && (
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{streamError}</span>
        </div>
      )}

      {/* Streaming Output / Side-by-Side Model Battle */}
      {(prunedLiveText || prunedResult || baselineLiveText || baselineResult) && (
        <div className={`grid grid-cols-1 ${showBattleResults ? 'md:grid-cols-2' : ''} gap-4`}>
          {showBattleResults && (
            <div className="border border-surface-border rounded-xl p-4 bg-surface-50 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold text-stone-800">Baseline</span>
                {baselineResult && !baselineResult.error && (
                  <span className="text-[11px] font-mono text-stone-500">
                    {baselineResult.cache_hit ? 'warm · ' : ''}
                    {baselineResult.first_token_ms !== null ? `TTFT ${baselineResult.first_token_ms.toFixed(0)}ms · ` : ''}
                    {baselineResult.latency_ms.toFixed(0)}ms · {baselineResult.tokens_generated} tok ·{' '}
                    {baselineResult.tokens_per_sec.toFixed(1)} tok/s
                  </span>
                )}
              </div>
              {baselineResult?.error ? (
                <p className="text-xs text-rose-700">{baselineResult.error}</p>
              ) : (
                <pre className="text-xs text-stone-800 whitespace-pre-wrap font-mono leading-relaxed min-h-[3rem]">
                  {baselineLiveText || (streaming ? 'Waiting for tokens…' : '(empty output)')}
                </pre>
              )}
            </div>
          )}

          <div className="border border-sage-200 rounded-xl p-4 bg-sage-50/40 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-bold text-sage-900">Pruned Checkpoint</span>
              {prunedResult && !prunedResult.error && (
                <span className="text-[11px] font-mono text-sage-700">
                  {prunedResult.cache_hit ? 'warm · ' : ''}
                  {prunedResult.first_token_ms !== null ? `TTFT ${prunedResult.first_token_ms.toFixed(0)}ms · ` : ''}
                  {prunedResult.latency_ms.toFixed(0)}ms · {prunedResult.tokens_generated} tok ·{' '}
                  {prunedResult.tokens_per_sec.toFixed(1)} tok/s
                </span>
              )}
            </div>
            {prunedResult?.error ? (
              <p className="text-xs text-rose-700">{prunedResult.error}</p>
            ) : (
              <pre className="text-xs text-stone-900 whitespace-pre-wrap font-mono leading-relaxed min-h-[3rem]">
                {prunedLiveText || (streaming ? 'Waiting for tokens…' : '(empty output)')}
              </pre>
            )}
          </div>
        </div>
      )}

      {/* Model Battle Preference Voting */}
      {compareBaseline && (canVote || voteTally.total > 0) && (
        <div className="flex flex-wrap items-center justify-between gap-3 border border-surface-border rounded-xl px-4 py-3 bg-white">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-stone-700 inline-flex items-center gap-1">
              <ThumbsUp className="w-3.5 h-3.5 text-sage-700" />
              Model Battle Vote:
            </span>
            {canVote &&
              (
                [
                  ['pruned', 'Pruned wins'],
                  ['baseline', 'Baseline wins'],
                  ['tie', 'Tie'],
                  ['both_bad', 'Both weak'],
                ] as const
              ).map(([winner, label]) => (
                <button
                  key={winner}
                  type="button"
                  onClick={() => handleVote(winner)}
                  className={`text-[11px] font-semibold px-2.5 py-1 rounded-lg border transition-colors ${
                    votedWinner === winner
                      ? 'bg-sage-700 text-white border-sage-700'
                      : 'bg-surface-50 hover:bg-sage-50 text-stone-700 border-surface-border'
                  }`}
                >
                  {label}
                </button>
              ))}
          </div>
          <span className="text-[11px] font-mono text-stone-500">
            Tally ({voteTally.total}): Pruned {voteTally.pruned} · Baseline {voteTally.baseline} · Tie {voteTally.tie}
          </span>
        </div>
      )}
    </div>
  );
};
