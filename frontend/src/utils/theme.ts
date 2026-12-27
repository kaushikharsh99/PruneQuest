export type ThemeMode = 'light' | 'dark' | 'system';

export const THEME_STORAGE_KEY = 'pq_theme';

export function resolveTheme(mode: ThemeMode, systemPrefersDark: boolean): 'light' | 'dark' {
  if (mode === 'dark') return 'dark';
  if (mode === 'light') return 'light';
  return systemPrefersDark ? 'dark' : 'light';
}

export function loadStoredTheme(): ThemeMode {
  try {
    const raw = typeof window !== 'undefined' ? window.localStorage.getItem(THEME_STORAGE_KEY) : null;
    if (raw === 'light' || raw === 'dark' || raw === 'system') return raw;
  } catch {
    // ignore storage failures
  }
  return 'system';
}

export function saveStoredTheme(mode: ThemeMode): void {
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(THEME_STORAGE_KEY, mode);
    }
  } catch {
    // ignore storage failures
  }
}

export function applyTheme(mode: ThemeMode): 'light' | 'dark' {
  const prefersDark =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-color-scheme: dark)').matches
      : false;
  const resolved = resolveTheme(mode, prefersDark);
  if (typeof document !== 'undefined') {
    document.documentElement.classList.toggle('dark', resolved === 'dark');
  }
  return resolved;
}

export function notifyBrowserJobOutcome(title: string, body: string): void {
  try {
    if (
      typeof window !== 'undefined' &&
      'Notification' in window &&
      window.Notification.permission === 'granted' &&
      window.localStorage.getItem('pq_desktop_notifications') === '1'
    ) {
      new window.Notification(title, { body });
    }
  } catch {
    // ignore unsupported environments
  }
}
