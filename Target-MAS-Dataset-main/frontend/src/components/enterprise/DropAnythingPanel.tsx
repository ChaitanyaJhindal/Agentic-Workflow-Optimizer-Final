import React, { useRef, useState } from 'react';
import { UploadCloud, FolderOpen, Play, Copy, Download, Search, FileCode2, X } from 'lucide-react';
import { isStaticDemoMode } from '../../services/staticMode';
import { enterpriseFetch } from '../../services/apiConfig';
import type { DropResult } from '../../types/enterprise';

const PRESET_SAMPLES: Record<string, { label: string; files: { name: string; content: string; type: string }[] }> = {
  py_agent: {
    label: 'Python Agent',
    files: [
      {
        name: 'ticket_classifier.py',
        type: 'text/plain',
        content: `from openai import OpenAI\n\nclient = OpenAI()\n\ndef classify_ticket(ticket_text: str):\n    # Verbose prompt + heavyweight model for simple classification\n    return client.chat.completions.create(\n        model="openai/gpt-oss-120b",\n        messages=[\n            {"role": "system", "content": "Please ensure that you carefully extract valid JSON category and priority only."},\n            {"role": "user", "content": ticket_text},\n        ],\n    )\n`,
      },
    ],
  },
  ts_sdk: {
    label: 'TypeScript SDK',
    files: [
      {
        name: 'summarizer.ts',
        type: 'text/plain',
        content: `import { generateText } from "ai";\nimport { openai } from "@ai-sdk/openai";\n\nexport async function summarizeNote(note: string) {\n  return generateText({\n    model: openai("gpt-4o"),\n    system: "Please make sure to return concise JSON bullet summary of the note.",\n    prompt: note,\n  });\n}\n`,
      },
    ],
  },
  multi_yaml: {
    label: 'Code + YAML Prompt',
    files: [
      {
        name: 'lead_router.py',
        type: 'text/plain',
        content: `import requests\n\ndef route_lead(lead_json: str):\n    return requests.post(\n        "https://openrouter.ai/api/v1/chat/completions",\n        json={"model": "openai/gpt-oss-120b", "messages": [{"role": "system", "content": "Please ensure that you carefully score inbound lead JSON."}, {"role": "user", "content": lead_json}]},\n    ).json()\n`,
      },
      {
        name: 'prompts.yaml',
        type: 'text/plain',
        content: `prompts:\n  reviewer:\n    role: Compliance Reviewer\n    system_prompt: "You are a strict compliance security reviewer. Validate every payload field before approval."\n`,
      },
    ],
  },
  csv_traces: {
    label: 'Raw CSV Traces',
    files: [
      {
        name: 'events.csv',
        type: 'text/csv',
        content: `run_id,step,llm_model,input_tokens,tokens_out,elapsed_seconds,status\nr1,planner,openai/gpt-oss-120b,850,180,1.45,ok\nr1,formatter,openai/gpt-oss-120b,420,60,0.65,ok\nr2,planner,openai/gpt-oss-120b,890,190,1.52,ok\nr2,formatter,openai/gpt-oss-120b,410,55,0.60,ok\n`,
      },
    ],
  },
};

const RECIPES = [
  'cost_pareto',
  'latency_bottlenecks',
  'handoff_bloat',
  'error_clusters',
  'cache_opportunities',
  'retry_loops',
];

interface DropAnythingPanelProps {
  onBusyChange?: (label: string | null) => void;
  onDropCompleted?: (result: DropResult) => void;
  onViewOffice?: () => void;
}

export const DropAnythingPanel: React.FC<DropAnythingPanelProps> = ({
  onBusyChange,
  onDropCompleted,
  onViewOffice,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  const [queuedFiles, setQueuedFiles] = useState<File[]>([]);
  const [pastedName, setPastedName] = useState<string>('workflow.py');
  const [pastedContent, setPastedContent] = useState<string>(
    `from openai import OpenAI\nclient = OpenAI()\n\ndef extract_invoice(doc: str):\n    return client.chat.completions.create(\n        model="openai/gpt-oss-120b",\n        messages=[\n            {"role": "system", "content": "Please ensure that you carefully extract JSON vendor and amount."},\n            {"role": "user", "content": doc},\n        ],\n    )\n`
  );
  const [workspacePath, setWorkspacePath] = useState<string>('');
  const [provider, setProvider] = useState<'openrouter' | 'groq'>('openrouter');
  const [monthlyRuns, setMonthlyRuns] = useState<number>(100000);
  const [question, setQuestion] = useState<string>('');
  const [dragging, setDragging] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [result, setResult] = useState<DropResult | null>(null);
  const [activeRecipe, setActiveRecipe] = useState<string>('cost_pareto');
  const [queryOut, setQueryOut] = useState<Record<string, any> | null>(null);
  const [copiedDiff, setCopiedDiff] = useState<boolean>(false);

  const appendFiles = (list: FileList | File[]) => {
    const incoming = Array.from(list);
    setQueuedFiles((prev) => {
      const byKey = new Map(prev.map((f) => [f.name + ':' + f.size, f]));
      for (const f of incoming) {
        const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
        const wrapped = rel !== f.name ? new File([f], rel, { type: f.type }) : f;
        byKey.set(wrapped.name + ':' + wrapped.size, wrapped);
      }
      return Array.from(byKey.values());
    });
  };

  const handleRunOptimization = async () => {
    setBusy(true);
    setErrMsg(null);
    onBusyChange?.('Running Drop-Anything Pipeline...');
    try {
      let res: Response;
      if (queuedFiles.length > 0) {
        const fd = new FormData();
        for (const f of queuedFiles) {
          fd.append('files', f, f.name);
        }
        fd.append('provider', provider);
        fd.append('monthly_run_volume', String(monthlyRuns));
        if (question.trim()) fd.append('question', question.trim());
        res = await enterpriseFetch('/api/v2/drop/upload', { method: 'POST', body: fd });
      } else {
        const stem = (pastedName || 'workflow').replace(/^.*[/\\]/, '').replace(/\.[^.]+$/, '') || 'pasted_codebase';
        const bodyPayload: Record<string, any> = {
          workflow_id: workspacePath.trim() ? undefined : stem,
          provider,
          monthly_run_volume: monthlyRuns,
          question: question.trim() || undefined,
        };
        if (workspacePath.trim()) {
          bodyPayload.repo_path = workspacePath.trim();
        } else {
          bodyPayload.source_files = [{ file_path: pastedName || 'workflow.py', content: pastedContent }];
        }
        res = await enterpriseFetch('/api/v2/drop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(bodyPayload),
        });
      }
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(`${res.status}: ${txt.slice(0, 180)}`);
      }
      const data = (await res.json()) as DropResult;
      setResult(data);
      setQueryOut({ rows: data.diagnostics?.cost_pareto ?? [], recipe: 'cost_pareto' });
      onDropCompleted?.(data);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : 'Drop optimization failed.');
    } finally {
      setBusy(false);
      onBusyChange?.(null);
    }
  };

  const handleRunQueryRecipe = async (recipe: string, customQuestion?: string) => {
    if (isStaticDemoMode()) return;
    setActiveRecipe(recipe);
    try {
      const payload: Record<string, any> = {
        workflow_id: result?.workflow_id || 'dropped_bundle',
        recipe,
        question: customQuestion || undefined,
      };
      if (workspacePath.trim() && queuedFiles.length === 0) {
        payload.repo_path = workspacePath.trim();
      } else if (queuedFiles.length === 0) {
        payload.source_files = [{ file_path: pastedName || 'workflow.py', content: pastedContent }];
      } else {
        const inlineFiles = await Promise.all(
          queuedFiles.filter((f) => !f.name.toLowerCase().endsWith('.zip')).slice(0, 30).map(async (f) => ({
            file_path: f.name,
            content: await f.text(),
          }))
        );
        payload.source_files = inlineFiles;
      }
      const res = await enterpriseFetch('/api/v2/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        setQueryOut((await res.json()) as Record<string, any>);
      }
    } catch {
      // keep existing diagnostics visible
    }
  };

  const combinedDiff = (result?.diffs ?? []).map((d) => d.unified_diff).join('\n\n');

  const handleDownloadPatch = () => {
    if (!combinedDiff) return;
    const blob = new Blob([combinedDiff], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${result?.workflow_id || 'awo'}_optimizations.patch`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
          <h2 className="pixel-title" style={{ fontSize: 12 }}>
            OPTION 1 — DROP ANYTHING (CODE REPO, FOLDER, .ZIP, NOTEBOOK, PROMPTS OR TRACES)
          </h2>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {Object.entries(PRESET_SAMPLES).map(([k, p]) => (
              <button
                key={k}
                type="button"
                className="pixel-btn"
                style={{ padding: '4px 8px', fontSize: 11 }}
                onClick={() => {
                  setQueuedFiles(p.files.map((item) => new File([item.content], item.name, { type: item.type })));
                  setWorkspacePath('');
                }}
              >
                Load {p.label}
              </button>
            ))}
          </div>
        </div>

        {/* Drag & Drop Target */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (e.dataTransfer.files?.length) appendFiles(e.dataTransfer.files);
          }}
          style={{
            border: `2px dashed ${dragging ? '#d9822b' : 'var(--border-pixel)'}`,
            background: dragging ? '#fcecd2' : 'var(--bg-inset)',
            borderRadius: 6,
            padding: 16,
            textAlign: 'center',
            marginBottom: 12,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <UploadCloud size={22} color="#1f3a2e" />
            <span className="mono" style={{ fontSize: 12, fontWeight: 700 }}>
              Drag &amp; Drop Python, TS/JS, Go/Java/Rust, .ipynb, .zip, YAML/Markdown/TOML Prompts, or OTel/CSV/JSONL Traces
            </span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'center', gap: 10, marginTop: 10, flexWrap: 'wrap' }}>
            <button type="button" className="pixel-btn" onClick={() => fileInputRef.current?.click()}>
              <FileCode2 size={14} /> Choose Files / .zip
            </button>
            <button type="button" className="pixel-btn" onClick={() => folderInputRef.current?.click()}>
              <FolderOpen size={14} /> Choose Whole Folder
            </button>
            {queuedFiles.length > 0 && (
              <button type="button" className="pixel-btn" onClick={() => setQueuedFiles([])}>
                Clear Queue ({queuedFiles.length})
              </button>
            )}
          </div>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            style={{ display: 'none' }}
            onChange={(e) => e.target.files && appendFiles(e.target.files)}
          />
          <input
            ref={folderInputRef}
            type="file"
            multiple
            {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
            style={{ display: 'none' }}
            onChange={(e) => e.target.files && appendFiles(e.target.files)}
          />
        </div>

        {/* File queue chips */}
        {queuedFiles.length > 0 && (
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
            {queuedFiles.map((f) => (
              <span
                key={f.name + f.size}
                className="mono"
                style={{
                  fontSize: 11,
                  padding: '3px 8px',
                  background: '#dff2e3',
                  border: '1px solid #1b5c3b',
                  borderRadius: 4,
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                }}
              >
                <span>{f.name}</span>
                <span style={{ color: '#665b4c' }}>({Math.max(1, Math.round(f.size / 1024))} KB)</span>
                <button
                  type="button"
                  aria-label={`Remove ${f.name}`}
                  onClick={() => setQueuedFiles((prev) => prev.filter((x) => x.name !== f.name))}
                  style={{ background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}
                >
                  <X size={12} />
                </button>
              </span>
            ))}
          </div>
        )}

        {/* Quick Paste or Local Workspace Path */}
        {queuedFiles.length === 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginBottom: 10 }}>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <input
                type="text"
                className="pixel-input mono"
                style={{ flex: '1 1 260px', fontSize: 12 }}
                placeholder="Optional workspace relative path (e.g., Target-MAS-Dataset-main/Agents/contract_review)"
                value={workspacePath}
                onChange={(e) => setWorkspacePath(e.target.value)}
              />
              <input
                type="text"
                className="pixel-input mono"
                style={{ width: 170, fontSize: 12 }}
                placeholder="Filename (workflow.py)"
                value={pastedName}
                onChange={(e) => setPastedName(e.target.value)}
              />
            </div>
            {!workspacePath.trim() && (
              <textarea
                className="pixel-input mono"
                rows={6}
                style={{ width: '100%', fontSize: 12, padding: 10 }}
                value={pastedContent}
                onChange={(e) => setPastedContent(e.target.value)}
              />
            )}
          </div>
        )}

        {/* Controls Bar */}
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <label className="mono" style={{ fontSize: 12 }}>
            Catalog:{' '}
            <select
              className="pixel-select"
              value={provider}
              onChange={(e) => setProvider(e.target.value as 'openrouter' | 'groq')}
            >
              <option value="openrouter">OpenRouter</option>
              <option value="groq">Groq Pool</option>
            </select>
          </label>
          <label className="mono" style={{ fontSize: 12 }}>
            Monthly Runs:{' '}
            <input
              type="number"
              className="pixel-input"
              style={{ width: 100 }}
              value={monthlyRuns}
              min={100}
              step={1000}
              onChange={(e) => setMonthlyRuns(Math.max(100, Number(e.target.value) || 10000))}
            />
          </label>
          <input
            type="text"
            className="pixel-input mono"
            style={{ flex: '1 1 220px', fontSize: 12 }}
            placeholder="Optional Trace Analyst Q&A (e.g., What drives cost?)"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
          <button
            type="button"
            className="pixel-btn"
            style={{ background: '#e8b339', fontWeight: 700 }}
            disabled={busy || isStaticDemoMode()}
            onClick={() => void handleRunOptimization()}
          >
            <Play size={14} /> {busy ? 'Optimizing...' : 'Run Drop-Anything Optimization'}
          </button>
        </div>

        {errMsg && (
          <div className="mono" style={{ color: 'var(--badge-fail-fg)', marginTop: 8, fontSize: 12 }}>
            {errMsg}
          </div>
        )}
      </section>

      {/* Results View */}
      {result && (
        <section className="pixel-panel" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
          {onViewOffice && (
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
              <span className="mono" style={{ fontSize: 12, fontWeight: 700, color: '#1b5c3b' }}>
                Synced `{result.workflow_id}` to the 2D Pixel Office
              </span>
              <button type="button" className="pixel-btn pixel-btn-primary" style={{ padding: '5px 12px', fontSize: 11 }} onClick={onViewOffice}>
                View in 2D Office →
              </button>
            </div>
          )}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 8 }}>
            <div className="mono" style={{ background: 'var(--bg-inset)', padding: 8, borderRadius: 4, fontSize: 11 }}>
              <div>Workflow / Nodes</div>
              <strong>{result.graph.nodes.length} nodes ({result.graph.languages.join(', ') || 'traces'})</strong>
            </div>
            <div className="mono" style={{ background: 'var(--bg-inset)', padding: 8, borderRadius: 4, fontSize: 11 }}>
              <div>SQLite Indexed</div>
              <strong>{result.index_counts?.spans ?? 0} spans / {result.index_counts?.nodes ?? 0} nodes</strong>
            </div>
            <div className="mono" style={{ background: 'var(--badge-pass-bg)', padding: 8, borderRadius: 4, fontSize: 11 }}>
              <div>Est. Monthly Savings</div>
              <strong>${Number(result.plan?.estimated_total_monthly_savings_usd ?? 0).toFixed(2)}/mo</strong>
            </div>
            <div className="mono" style={{ background: 'var(--bg-inset)', padding: 8, borderRadius: 4, fontSize: 11 }}>
              <div>Candidates / Diffs</div>
              <strong>{result.plan.candidates.length} candidates • {result.diffs.length} patch(es)</strong>
            </div>
          </div>

          {/* Trace Data Analyst Interactive Explorer */}
          <div style={{ borderTop: '1px solid #d4cbb3', paddingTop: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
              <span className="mono" style={{ fontSize: 12, fontWeight: 700 }}>
                <Search size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                Indexed Trace Data Analyst (Zero Raw Dump):
              </span>
              {RECIPES.map((r) => (
                <button
                  key={r}
                  type="button"
                  className="pixel-btn"
                  style={{
                    padding: '3px 8px',
                    fontSize: 10,
                    background: activeRecipe === r ? '#1f3a2e' : 'var(--bg-paper)',
                    color: activeRecipe === r ? '#faf6ea' : 'var(--ink-primary)',
                  }}
                  onClick={() => void handleRunQueryRecipe(r)}
                >
                  {r}
                </button>
              ))}
            </div>
            {queryOut?.summary && (
              <pre className="mono" style={{ background: 'var(--bg-inset)', padding: 8, fontSize: 11, borderRadius: 4, whiteSpace: 'pre-wrap' }}>
                {String(queryOut.summary)}
              </pre>
            )}
          </div>

          {/* Optimization Candidates Table */}
          {result.plan.candidates.length > 0 && (
            <table className="mono" style={{ width: '100%', fontSize: 11, borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ textAlign: 'left', borderBottom: '2px solid var(--border-pixel)' }}>
                  <th style={{ padding: 6 }}>Dimension</th>
                  <th style={{ padding: 6 }}>Target</th>
                  <th style={{ padding: 6 }}>Optimization</th>
                  <th style={{ padding: 6 }}>Cost Δ</th>
                  <th style={{ padding: 6 }}>$ / 1k</th>
                </tr>
              </thead>
              <tbody>
                {result.plan.candidates.map((c) => (
                  <tr key={c.candidate_id} style={{ borderBottom: '1px solid #ddd' }}>
                    <td style={{ padding: 6 }}>{c.dimension}</td>
                    <td style={{ padding: 6 }}>{(c.target_nodes ?? []).join(', ')}</td>
                    <td style={{ padding: 6 }}>{c.title}</td>
                    <td style={{ padding: 6 }}>-{Number(c.estimated_cost_reduction_pct ?? 0).toFixed(1)}%</td>
                    <td style={{ padding: 6 }}>${Number(c.estimated_savings_usd_per_1k_runs ?? 0).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {/* Color-coded Diff Viewer */}
          {result.diffs.length > 0 && (
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                <strong className="mono" style={{ fontSize: 12 }}>
                  Lossless Unified Diffs ({result.diffs.length} file(s))
                </strong>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    type="button"
                    className="pixel-btn"
                    style={{ padding: '4px 9px', fontSize: 11 }}
                    onClick={() => {
                      void navigator.clipboard?.writeText(combinedDiff);
                      setCopiedDiff(true);
                      setTimeout(() => setCopiedDiff(false), 1800);
                    }}
                  >
                    <Copy size={12} /> {copiedDiff ? 'Copied!' : 'Copy Patch'}
                  </button>
                  <button
                    type="button"
                    className="pixel-btn"
                    style={{ padding: '4px 9px', fontSize: 11 }}
                    onClick={handleDownloadPatch}
                  >
                    <Download size={12} /> Download .patch
                  </button>
                </div>
              </div>
              <pre
                className="mono"
                style={{
                  background: '#17231e',
                  color: '#e6f4ea',
                  padding: 10,
                  fontSize: 11,
                  overflowX: 'auto',
                  borderRadius: 4,
                  lineHeight: 1.45,
                }}
              >
                {combinedDiff.split('\n').map((ln, idx) => {
                  const color = ln.startsWith('+') && !ln.startsWith('+++')
                    ? '#8ce99a'
                    : ln.startsWith('-') && !ln.startsWith('---')
                      ? '#ffa8a8'
                      : ln.startsWith('@@')
                        ? '#f3d27a'
                        : '#d8e2dc';
                  return (
                    <div key={idx} style={{ color }}>
                      {ln}
                    </div>
                  );
                })}
              </pre>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
