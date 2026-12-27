export type StudioTab =
  | 'home'
  | 'new'
  | 'recipes'
  | 'running'
  | 'results'
  | 'library'
  | 'models'
  | 'settings';

export interface ParsedRoute {
  tab: StudioTab;
  runId?: string;
}

export function parseRoute(pathname: string): ParsedRoute {
  const clean = (pathname || '/').split('?')[0].split('#')[0].replace(/\/+$/, '') || '/';
  if (clean === '/') return { tab: 'home' };
  if (clean === '/new') return { tab: 'new' };
  if (clean === '/recipes') return { tab: 'recipes' };
  if (clean === '/library') return { tab: 'library' };
  if (clean === '/models') return { tab: 'models' };
  if (clean === '/settings') return { tab: 'settings' };

  const liveMatch = clean.match(/^\/runs\/([^/]+)\/live$/);
  if (liveMatch) {
    try {
      return { tab: 'running', runId: decodeURIComponent(liveMatch[1]) };
    } catch {
      return { tab: 'running', runId: liveMatch[1] };
    }
  }

  const runMatch = clean.match(/^\/runs\/([^/]+)$/);
  if (runMatch) {
    try {
      return { tab: 'results', runId: decodeURIComponent(runMatch[1]) };
    } catch {
      return { tab: 'results', runId: runMatch[1] };
    }
  }

  return { tab: 'home' };
}

export function buildRoutePath(tab: string, runId?: string): string {
  switch (tab) {
    case 'new':
      return '/new';
    case 'recipes':
      return '/recipes';
    case 'library':
      return '/library';
    case 'models':
      return '/models';
    case 'settings':
      return '/settings';
    case 'running':
      return runId ? `/runs/${encodeURIComponent(runId)}/live` : '/library';
    case 'results':
      return runId ? `/runs/${encodeURIComponent(runId)}` : '/library';
    case 'home':
    default:
      return '/';
  }
}
