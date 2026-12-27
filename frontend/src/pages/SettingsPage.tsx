import React, { useEffect, useState } from 'react';
import { CheckCircle2, Copy, RefreshCw, Shield, AlertCircle } from 'lucide-react';
import { SystemDiagnosticsResponse, SystemInfo } from '../types';
import { fetchSystemDiagnostics } from '../services/api';

interface SettingsPageProps {
  systemInfo?: SystemInfo;
  themeMode?: 'light' | 'dark' | 'system';
  onChangeTheme?: (mode: 'light' | 'dark' | 'system') => void;
}

const PREF_KEYS = {
  theme: 'pq_theme',
  defaultPreset: 'pq_default_preset',
  defaultDevice: 'pq_default_device',
  desktopNotifications: 'pq_desktop_notifications',
} as const;

export const SettingsPage: React.FC<SettingsPageProps> = ({
  systemInfo,
  themeMode,
  onChangeTheme,
}) => {
  const [diag, setDiag] = useState<SystemDiagnosticsResponse | null>(systemInfo || null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [theme, setTheme] = useState<string>(() => {
    try {
      return typeof window !== 'undefined' ? window.localStorage.getItem(PREF_KEYS.theme) || 'light' : 'light';
    } catch {
      return 'light';
    }
  });
  const [defaultPreset, setDefaultPreset] = useState<string>(() => {
    try {
      return typeof window !== 'undefined' ? window.localStorage.getItem(PREF_KEYS.defaultPreset) || 'balanced' : 'balanced';
    } catch {
      return 'balanced';
    }
  });
  const [defaultDevice, setDefaultDevice] = useState<string>(() => {
    try {
      return typeof window !== 'undefined' ? window.localStorage.getItem(PREF_KEYS.defaultDevice) || 'auto' : 'auto';
    } catch {
      return 'auto';
    }
  });
  const [desktopNotif, setDesktopNotif] = useState<boolean>(() => {
    try {
      return typeof window !== 'undefined' && window.localStorage.getItem(PREF_KEYS.desktopNotifications) === '1';
    } catch {
      return false;
    }
  });

  const activeTheme = themeMode || theme;
  const updateTheme = (value: 'light' | 'dark' | 'system') => {
    savePref(PREF_KEYS.theme, value, setTheme);
    onChangeTheme?.(value);
  };

  const toggleDesktopNotifications = async (enabled: boolean) => {
    if (enabled && typeof window !== 'undefined' && 'Notification' in window && window.Notification.permission === 'default') {
      try {
        const perm = await window.Notification.requestPermission();
        if (perm !== 'granted') return;
      } catch {
        return;
      }
    }
    setDesktopNotif(enabled);
    try {
      window.localStorage.setItem(PREF_KEYS.desktopNotifications, enabled ? '1' : '0');
    } catch {
      // ignore storage errors
    }
  };

  const runDiagnostics = (checkUpdates = false, checkHf = false) => {
    setLoading(true);
    setError(null);
    fetchSystemDiagnostics({ checkUpdates, checkHf })
      .then((res) => setDiag(res))
      .catch((err) => setError(err.message || 'Diagnostics check failed.'))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    runDiagnostics(false, false);
  }, []);

  const savePref = (key: string, value: string, setter: (v: string) => void) => {
    setter(value);
    try {
      window.localStorage.setItem(key, value);
    } catch {
      // ignore storage errors
    }
  };

  const handleCopy = (label: string, text: string) => {
    if (!navigator.clipboard?.writeText) return;
    navigator.clipboard
      .writeText(text)
      .then(() => {
        setCopiedKey(label);
        setTimeout(() => setCopiedKey(null), 1800);
      })
      .catch(() => {});
  };

  const extras = Object.entries(diag?.optional_extras || {});

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-stone-900 tracking-tight">
            Settings &amp; Diagnostics
          </h1>
          <p className="text-sm text-stone-500 mt-1">
            Hardware, CUDA/ROCm drivers, optional extras, security posture, and workspace preferences.
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => runDiagnostics(true, true)}
          className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-3.5 py-2 rounded-xl disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Check Updates &amp; HF Auth</span>
        </button>
      </div>

      {error && (
        <div role="alert" className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Environment & Version Card */}
      <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
        <h2 className="text-sm font-bold text-stone-900">Environment Snapshot</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
          <div className="rounded-xl bg-surface-50 border border-surface-border p-3">
            <span className="text-stone-400 block text-[10px] uppercase font-semibold">PruneQuest</span>
            <span className="font-mono font-bold text-stone-900">
              v{diag?.prunequest_version || '—'}
            </span>
            {diag?.checked_updates && (
              <span className="block text-[11px] text-stone-500 mt-0.5">
                {diag.update_available && diag.latest_version
                  ? `Update available: v${diag.latest_version}`
                  : diag.latest_version
                    ? 'Up to date'
                    : 'PyPI unreachable'}
              </span>
            )}
          </div>
          <div className="rounded-xl bg-surface-50 border border-surface-border p-3">
            <span className="text-stone-400 block text-[10px] uppercase font-semibold">OS / Python</span>
            <span className="font-mono font-bold text-stone-900">
              {diag?.os_name || '—'} · Python {diag?.python_version || '—'}
            </span>
          </div>
          <div className="rounded-xl bg-surface-50 border border-surface-border p-3">
            <span className="text-stone-400 block text-[10px] uppercase font-semibold">PyTorch / Runtime</span>
            <span className="font-mono font-bold text-stone-900">
              {diag?.torch_version || '—'}
            </span>
            <span className="block text-[11px] text-stone-500 mt-0.5">
              {diag?.cuda_version
                ? `CUDA ${diag.cuda_version}${diag.driver_version ? ` · Driver ${diag.driver_version}` : ''}`
                : diag?.rocm_version
                  ? `ROCm ${diag.rocm_version}`
                  : 'CPU backend'}
            </span>
          </div>
          <div className="rounded-xl bg-surface-50 border border-surface-border p-3">
            <span className="text-stone-400 block text-[10px] uppercase font-semibold">Free Disk</span>
            <span className="font-mono font-bold text-stone-900">
              {diag?.free_disk_gb != null ? `${diag.free_disk_gb} GB` : '—'}
            </span>
          </div>
          <div className="rounded-xl bg-surface-50 border border-surface-border p-3">
            <span className="text-stone-400 block text-[10px] uppercase font-semibold">Hugging Face Auth</span>
            <span className="font-semibold text-stone-900">
              {diag?.hf_auth?.logged_in
                ? diag.hf_auth.username
                  ? `Signed in (${diag.hf_auth.username})`
                  : 'Token detected'
                : 'Not signed in'}
            </span>
          </div>
          <div className="rounded-xl bg-surface-50 border border-surface-border p-3">
            <span className="text-stone-400 block text-[10px] uppercase font-semibold inline-flex items-center gap-1">
              <Shield className="w-3 h-3" /> Tunnel &amp; Proxy
            </span>
            <span className="font-semibold text-stone-900 block">
              cloudflared: {diag?.cloudflared_available ? 'Installed' : 'Not installed'}
            </span>
            <span className="text-[11px] text-stone-500">
              Proxy hosts: {diag?.proxy_hosts_configured ? 'Configured' : 'Loopback only'}
            </span>
          </div>
        </div>
        {diag?.runs_root && (
          <p className="text-[11px] text-stone-500 font-mono break-all">
            runs_root: {diag.runs_root}
          </p>
        )}
      </div>

      {/* Optional Extras */}
      <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-3">
        <h2 className="text-sm font-bold text-stone-900">Optional Extras &amp; Tooling</h2>
        {extras.length === 0 ? (
          <p className="text-xs text-stone-500">Scanning installed extras…</p>
        ) : (
          <div className="divide-y divide-surface-border border border-surface-border rounded-xl">
            {extras.map(([name, info]) => (
              <div key={name} className="p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-bold text-stone-900">{name}</span>
                    {info.installed ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-700 px-2 py-0.5 text-[10px] font-semibold">
                        <CheckCircle2 className="w-3 h-3" /> Ready
                      </span>
                    ) : (
                      <span className="rounded-full bg-amber-50 border border-amber-200 text-amber-800 px-2 py-0.5 text-[10px] font-semibold">
                        Missing
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] text-stone-500 mt-0.5">{info.details}</p>
                </div>
                {!info.installed && (
                  <button
                    type="button"
                    onClick={() => handleCopy(name, info.install_command)}
                    className="inline-flex items-center gap-1 rounded-lg border border-surface-border bg-surface-50 hover:bg-surface-100 px-2.5 py-1.5 font-mono text-[11px] text-stone-700"
                  >
                    <Copy className="w-3 h-3" />
                    <span>{copiedKey === name ? 'Copied' : info.install_command}</span>
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Workspace Preferences */}
      <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-bold text-stone-900">Workspace Preferences</h2>
          <button
            type="button"
            onClick={() => {
              savePref(PREF_KEYS.theme, 'light', setTheme);
              savePref(PREF_KEYS.defaultPreset, 'balanced', setDefaultPreset);
              savePref(PREF_KEYS.defaultDevice, 'auto', setDefaultDevice);
            }}
            className="text-xs font-semibold text-stone-500 hover:text-stone-900"
          >
            Reset defaults
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
          <label className="space-y-1">
            <span className="font-semibold text-stone-700">Theme</span>
            <select
              value={activeTheme}
              onChange={(e) => updateTheme(e.target.value as 'light' | 'dark' | 'system')}
              className="w-full rounded-lg border border-surface-border bg-surface-50 px-3 py-2"
            >
              <option value="light">Light</option>
              <option value="dark">Dark</option>
              <option value="system">System</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="font-semibold text-stone-700">Default Search Preset</span>
            <select
              value={defaultPreset}
              onChange={(e) => savePref(PREF_KEYS.defaultPreset, e.target.value, setDefaultPreset)}
              className="w-full rounded-lg border border-surface-border bg-surface-50 px-3 py-2"
            >
              <option value="quick">Quick Check</option>
              <option value="balanced">Balanced</option>
              <option value="thorough">Thorough Search</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="font-semibold text-stone-700">Default Device</span>
            <select
              value={defaultDevice}
              onChange={(e) => savePref(PREF_KEYS.defaultDevice, e.target.value, setDefaultDevice)}
              className="w-full rounded-lg border border-surface-border bg-surface-50 px-3 py-2"
            >
              <option value="auto">Auto</option>
              <option value="cuda:0">cuda:0</option>
              <option value="cpu">cpu</option>
            </select>
          </label>
        </div>
        <label className="inline-flex items-center gap-2 text-xs text-stone-700 cursor-pointer pt-1">
          <input
            type="checkbox"
            checked={desktopNotif}
            onChange={(e) => toggleDesktopNotifications(e.target.checked)}
            className="rounded accent-sage-700"
          />
          <span>Show browser desktop notifications when an optimization finishes or fails</span>
        </label>
      </div>
    </div>
  );
};
