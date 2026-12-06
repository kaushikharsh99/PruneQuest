import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

export default function ReportMarkdown({ source }: { source: string }) {
  return (
    <div className="space-y-3 overflow-x-auto bg-surface-50 border border-surface-border rounded-xl p-5 text-xs leading-relaxed text-stone-800
      [&_h3]:font-semibold [&_h3]:text-base [&_h4]:font-semibold [&_h4]:text-sm [&_h5]:font-semibold
      [&_a]:text-sage-700 [&_a]:underline [&_ul]:list-disc [&_ol]:list-decimal [&_li]:ml-5
      [&_table]:w-full [&_th]:text-left [&_th]:bg-surface-100 [&_th]:p-2 [&_td]:p-2 [&_td]:border-t
      [&_code]:break-words [&_pre]:overflow-x-auto [&_pre]:rounded-lg [&_pre]:bg-stone-900 [&_pre]:p-3 [&_pre]:text-stone-100">
      <Markdown
        remarkPlugins={[remarkGfm]}
        skipHtml
        components={{
          h1: ({ children }) => <h3>{children}</h3>,
          h2: ({ children }) => <h4>{children}</h4>,
          h3: ({ children }) => <h5>{children}</h5>,
        }}
      >
        {source}
      </Markdown>
    </div>
  );
}
