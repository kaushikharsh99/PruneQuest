import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  HardDrive,
  Home,
  Library,
  Menu,
  Monitor,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import { SystemInfo } from '../types';
import { ThemeMode } from '../utils/theme';

interface SidebarProps {
  currentTab: string;
  onNavigate: (tab: string, runId?: string) => void;
  onOpenCommandPalette: () => void;
  hasActiveJob: boolean;
  activeRunId?: string;
  latestRunId?: string;
  systemInfo?: SystemInfo;
  collapsed: boolean;
  onToggleCollapse: () => void;
  themeMode?: ThemeMode;
  onCycleTheme?: () => void;
}

interface NavItem {
  id: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  runId?: string;
  badge?: boolean;
}

export const Sidebar: React.FC<SidebarProps> = ({
  currentTab,
  onNavigate,
  onOpenCommandPalette,
  hasActiveJob,
  activeRunId,
  latestRunId,
  systemInfo,
  collapsed,
  onToggleCollapse,
  themeMode = 'system',
  onCycleTheme,
}) => {
  const [mobileOpen, setMobileOpen] = useState(false);

  const groups: Array<{ title: string; items: NavItem[] }> = [
    {
      title: 'Workspace',
      items: [
        { id: 'home', label: 'Overview', icon: Home },
        { id: 'new', label: 'New Optimization', icon: Sparkles },
        { id: 'recipes', label: 'Recipes', icon: BookOpen },
      ],
    },
    {
      title: 'Inspect',
      items: [
        { id: 'running', label: 'Live Run', icon: Activity, runId: activeRunId, badge: hasActiveJob },
        { id: 'results', label: 'Results', icon: BarChart3, runId: latestRunId },
        { id: 'library', label: 'Experiment Library', icon: Library },
      ],
    },
    {
      title: 'System',
      items: [
        { id: 'models', label: 'Models & Cache', icon: HardDrive },
        { id: 'settings', label: 'Settings', icon: Settings },
      ],
    },
  ];

  const handleSelect = (item: NavItem) => {
    onNavigate(item.id, item.runId);
    setMobileOpen(false);
  };

  const renderNavGroups = (isCompact: boolean) => (
    <div className="flex-1 overflow-y-auto px-2.5 py-3 space-y-5">
      {groups.map((group) => (
        <div key={group.title} className="space-y-1">
          {!isCompact && (
            <div className="px-2.5 text-[10px] font-bold uppercase tracking-wider text-stone-400">
              {group.title}
            </div>
          )}
          {group.items.map((item) => {
            const Icon = item.icon;
            const active = currentTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? 'page' : undefined}
                title={isCompact ? item.label : undefined}
                onClick={() => handleSelect(item)}
                className={`w-full flex items-center ${
                  isCompact ? 'justify-center px-0' : 'justify-between px-2.5'
                } py-2 rounded-lg text-xs font-medium transition-colors ${
                  active
                    ? 'bg-sage-100 text-sage-900 font-semibold'
                    : 'text-stone-600 hover:bg-surface-100 hover:text-stone-900'
                }`}
              >
                <span className="inline-flex items-center gap-2.5 min-w-0">
                  <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-sage-700' : 'text-stone-500'}`} />
                  {!isCompact && <span className="truncate">{item.label}</span>}
                </span>
                {!isCompact && item.badge && (
                  <span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping" />
                )}
              </button>
            );
          })}
        </div>
      ))}
    </div>
  );

  return (
    <>
      {/* Mobile Header */}
      <header className="lg:hidden sticky top-0 z-40 h-14 bg-surface-50/95 backdrop-blur border-b border-surface-border px-4 flex items-center justify-between">
        <button
          type="button"
          onClick={() => onNavigate('home')}
          className="inline-flex items-center gap-2 font-semibold text-stone-900 text-sm"
        >
          <span className="w-7 h-7 rounded-lg bg-sage-700 text-white font-bold text-xs inline-flex items-center justify-center">
            PQ
          </span>
          <span>PruneQuest Studio</span>
        </button>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            aria-label="Open command palette"
            onClick={onOpenCommandPalette}
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg text-stone-600 hover:bg-surface-100"
          >
            <Search className="w-4 h-4" />
          </button>
          <button
            type="button"
            aria-label={mobileOpen ? 'Close sidebar' : 'Open sidebar'}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((v) => !v)}
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg text-stone-700 hover:bg-surface-100"
          >
            {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </header>

      {/* Mobile Slide-Over Drawer */}
      {mobileOpen && (
        <div className="lg:hidden fixed inset-0 z-50 flex">
          <div className="fixed inset-0 bg-stone-900/30" onClick={() => setMobileOpen(false)} />
          <aside
            aria-label="Mobile navigation"
            className="relative w-64 max-w-[80vw] bg-white border-r border-surface-border flex flex-col shadow-xl"
          >
            <div className="h-14 px-4 border-b border-surface-border flex items-center justify-between">
              <span className="font-bold text-sm text-stone-900">PruneQuest Studio</span>
              <button
                type="button"
                aria-label="Close sidebar"
                onClick={() => setMobileOpen(false)}
                className="p-1.5 rounded-lg text-stone-500 hover:bg-surface-100"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            {renderNavGroups(false)}
          </aside>
        </div>
      )}

      {/* Desktop Collapsible Sidebar */}
      <aside
        aria-label="Main navigation"
        className={`hidden lg:flex lg:flex-col lg:sticky lg:top-0 lg:h-screen bg-white border-r border-surface-border transition-all shrink-0 ${
          collapsed ? 'w-16' : 'w-60'
        }`}
      >
        <div className={`h-16 px-3 border-b border-surface-border flex items-center ${collapsed ? 'justify-center' : 'justify-between'}`}>
          <button
            type="button"
            onClick={() => onNavigate('home')}
            className="flex items-center gap-2.5 text-left min-w-0"
          >
            <span className="w-8 h-8 rounded-lg bg-sage-700 text-white font-bold text-sm inline-flex items-center justify-center shrink-0">
              PQ
            </span>
            {!collapsed && (
              <div className="min-w-0">
                <span className="font-semibold text-stone-900 text-sm block truncate">PruneQuest</span>
                <span className="text-[10px] uppercase font-bold text-sage-600 tracking-widest block -mt-0.5">
                  Studio
                </span>
              </div>
            )}
          </button>
          {!collapsed && (
            <button
              type="button"
              aria-label="Collapse sidebar"
              onClick={onToggleCollapse}
              className="p-1.5 rounded-lg text-stone-400 hover:text-stone-700 hover:bg-surface-100"
            >
              <PanelLeftClose className="w-4 h-4" />
            </button>
          )}
        </div>

        {/* Cmd+K Search Trigger */}
        <div className="px-2.5 pt-3">
          <button
            type="button"
            onClick={onOpenCommandPalette}
            title="Search pages, runs, and recipes (Cmd+K)"
            className={`w-full flex items-center ${
              collapsed ? 'justify-center px-0' : 'justify-between px-2.5'
            } py-1.5 rounded-lg border border-surface-border bg-surface-50 hover:bg-surface-100 text-xs text-stone-500`}
          >
            <span className="inline-flex items-center gap-2">
              <Search className="w-3.5 h-3.5" />
              {!collapsed && <span>Jump to…</span>}
            </span>
            {!collapsed && <kbd className="text-[10px] font-mono bg-white border border-surface-border px-1.5 rounded">⌘K</kbd>}
          </button>
        </div>

        {renderNavGroups(collapsed)}

        {/* Footer: theme toggle, hardware pill & expand control */}
        <div className="border-t border-surface-border p-2.5 space-y-2">
          {onCycleTheme && (
            <button
              type="button"
              onClick={onCycleTheme}
              title={`Theme: ${themeMode} (click to cycle)`}
              aria-label={`Switch theme (current: ${themeMode})`}
              className={`w-full flex items-center ${
                collapsed ? 'justify-center px-0' : 'justify-between px-2.5'
              } py-1.5 rounded-lg text-xs text-stone-600 hover:bg-surface-100 hover:text-stone-900`}
            >
              <span className="inline-flex items-center gap-2">
                {themeMode === 'dark' ? (
                  <Moon className="w-3.5 h-3.5 text-sage-700" />
                ) : themeMode === 'light' ? (
                  <Sun className="w-3.5 h-3.5 text-amber-600" />
                ) : (
                  <Monitor className="w-3.5 h-3.5 text-stone-500" />
                )}
                {!collapsed && <span className="capitalize">{themeMode} theme</span>}
              </span>
            </button>
          )}
          {collapsed && (
            <button
              type="button"
              aria-label="Expand sidebar"
              onClick={onToggleCollapse}
              className="w-full flex justify-center p-1.5 rounded-lg text-stone-500 hover:bg-surface-100"
            >
              <PanelLeftOpen className="w-4 h-4" />
            </button>
          )}
          {systemInfo && !collapsed && (
            <div className="flex items-center gap-2 px-2.5 py-2 bg-surface-50 border border-surface-border rounded-lg text-[11px] text-stone-600">
              <Cpu className="w-3.5 h-3.5 text-sage-700 shrink-0" />
              <div className="min-w-0">
                <div className="font-semibold text-stone-800 truncate">
                  {systemInfo.cuda_available ? systemInfo.device_name : 'CPU Only'}
                </div>
                {systemInfo.cuda_available && (
                  <div className="font-mono text-[10px] text-stone-500">
                    {systemInfo.vram_free_gb.toFixed(1)} / {systemInfo.vram_total_gb.toFixed(1)} GB
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </aside>
    </>
  );
};
