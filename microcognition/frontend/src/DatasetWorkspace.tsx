import { useEffect, useRef, useState } from "react";
import { CopyButton, ModeIcon } from "./controls";
import type {
  DatasetJob,
  DatasetRecommendation,
  InferenceProvider,
  PdfExtraction,
  Settings,
} from "./localProvider";
import { DATASET_PRESETS } from "./workspace";

function downloadText(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export function DatasetWorkspace({
  id,
  provider,
  ready,
  settings,
  focused,
  busy,
  setBusy,
  onError,
}: {
  id: string;
  provider: InferenceProvider | null;
  ready: boolean;
  settings: Settings;
  focused: boolean;
  busy: boolean;
  setBusy: (busy: boolean) => void;
  onError: (err: unknown) => void;
}) {
  const fileInput = useRef<HTMLInputElement>(null);
  const controller = useRef<AbortController | null>(null);
  const pauseRequested = useRef(false);

  const [pdf, setPdf] = useState<PdfExtraction | null>(null);
  const [showPreview, setShowPreview] = useState(false);
  const [recommendations, setRecommendations] = useState<DatasetRecommendation[]>([]);
  const [selectedType, setSelectedType] = useState("Technical Question Answering");
  const [prompt, setPrompt] = useState(DATASET_PRESETS[0].prompt);
  const [targetExamples, setTargetExamples] = useState(20);
  const [batchSize, setBatchSize] = useState(5);
  const [totalTokens, setTotalTokens] = useState(40000);

  const [job, setJob] = useState<DatasetJob | null>(null);
  const [statusLabel, setStatusLabel] = useState("");

  useEffect(() => {
    if (!provider || !ready) return;
    let live = true;
    provider
      .getDatasetJob(id)
      .then(({ job: saved }) => {
        if (!live || !saved) return;
        setJob(saved);
        if (saved.prompt) setPrompt(saved.prompt);
        if (saved.workflow.selected_dataset_type) {
          setSelectedType(saved.workflow.selected_dataset_type);
        }
        if (saved.recommendations?.length) {
          setRecommendations(saved.recommendations);
        }
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [provider, ready, id]);

  function requestPause() {
    pauseRequested.current = true;
    controller.current?.abort();
  }

  async function handlePdfFile(file: File | undefined) {
    if (!file || !provider) return;
    if (!file.name.toLowerCase().endsWith(".pdf") && file.type !== "application/pdf") {
      onError(new Error("Please upload a PDF file (.pdf)."));
      return;
    }
    const ctl = new AbortController();
    controller.current = ctl;
    setBusy(true);
    setStatusLabel("Indexing PDF…");
    onError("");
    try {
      const extracted = await provider.extractPdf(file, ctl.signal);
      setPdf(extracted);
      setRecommendations([]);
      if (extracted.ocr_needed) {
        onError(new Error("Scanned/image-heavy PDF detected. OCR is required before dataset generation."));
        return;
      }
      setStatusLabel("Analyzing knowledge & recommending datasets…");
      const recRes = await provider.recommendDatasets(
        extracted.manifest.hash,
        totalTokens,
        4000,
        ctl.signal,
      );
      setRecommendations(recRes.recommendations);
      if (recRes.recommendations.length > 0) {
        const top = recRes.recommendations[0];
        setSelectedType(top.name);
        setPrompt(
          `${top.name}: ${top.learning_objective} Input: ${top.input_format}. Output: ${top.target_output_format}.`,
        );
      }
    } catch (err) {
      if (!ctl.signal.aborted) onError(err);
    } finally {
      controller.current = null;
      setBusy(false);
      setStatusLabel("");
    }
  }

  async function startPreviewJob() {
    if (!provider || !pdf || !ready || busy) return;
    const ctl = new AbortController();
    controller.current = ctl;
    setBusy(true);
    setStatusLabel("Creating plan & generating 5 preview examples…");
    onError("");
    try {
      const created = await provider.createDatasetJob(
        {
          conversation_id: id,
          doc_hash: pdf.manifest.hash,
          selected_dataset_type: selectedType,
          prompt: prompt.trim(),
          format: "JSONL",
          target_examples: targetExamples,
          batch_size: batchSize,
          total_tokens: totalTokens,
          reserved_tokens: Math.min(4000, Math.floor(totalTokens * 0.1)),
        },
        ctl.signal,
      );
      setJob(created);
      const { job: afterPreview } = await provider.stepDatasetJob(
        created.job_id,
        "preview",
        settings,
        ctl.signal,
      );
      setJob(afterPreview);
    } catch (err) {
      if (!ctl.signal.aborted) onError(err);
    } finally {
      controller.current = null;
      setBusy(false);
      setStatusLabel("");
    }
  }

  async function runBatches(activeJob: DatasetJob) {
    if (!provider || !ready || busy) return;
    pauseRequested.current = false;
    const ctl = new AbortController();
    controller.current = ctl;
    setBusy(true);
    onError("");
    let current = activeJob;
    try {
      while (
        current.status !== "completed" &&
        current.accepted_examples.length < current.progress.target_examples &&
        !pauseRequested.current
      ) {
        setStatusLabel(
          `Generating batch ${current.progress.last_completed_batch + 1} (${current.progress.accepted}/${current.progress.target_examples} accepted)…`,
        );
        const { job: updated } = await provider.stepDatasetJob(
          current.job_id,
          "generate_batch",
          settings,
          ctl.signal,
        );
        current = updated;
        setJob(updated);
        if (updated.workflow.current_step === "budget_paused") {
          onError(new Error("Token budget reached (recovery reserve protected). Job paused cleanly."));
          break;
        }
        if (updated.status === "completed") break;
        if (pauseRequested.current) {
          const { job: paused } = await provider.stepDatasetJob(
            updated.job_id,
            "pause",
            settings,
          );
          setJob(paused);
          break;
        }
      }
    } catch (err) {
      if (ctl.signal.aborted) {
        try {
          const { job: paused } = await provider.stepDatasetJob(
            current.job_id,
            "pause",
            settings,
          );
          setJob(paused);
        } catch {}
        onError("Paused. Progress and accepted examples are saved in the ledger.");
      } else {
        onError(err);
      }
    } finally {
      controller.current = null;
      setBusy(false);
      setStatusLabel("");
    }
  }

  async function handleExport() {
    if (!provider || !job) return;
    const data = await provider.exportDatasetJob(job.job_id);
    const base = job.document.filename.replace(/\.pdf$/i, "");
    if (data.train_jsonl) {
      downloadText(`${base}_train.jsonl`, data.train_jsonl, "application/x-ndjson");
    }
    if (data.eval_jsonl) {
      downloadText(`${base}_eval.jsonl`, data.eval_jsonl, "application/x-ndjson");
    }
    downloadText(
      `${base}_manifest.json`,
      JSON.stringify(data.manifest, null, 2),
      "application/json",
    );
  }

  async function discardJob() {
    if (!provider || !job || busy) return;
    await provider.deleteDatasetJob(job.job_id);
    setJob(null);
  }

  const manifest = pdf?.manifest || job?.document || null;
  const activeExamples =
    job && job.accepted_examples.length > 0
      ? job.accepted_examples
      : job?.preview_examples || [];
  const jsonlOutput = activeExamples.map((x) => JSON.stringify(x)).join("\n");
  const budgetPct = job
    ? Math.min(100, Math.round((job.budget.consumed_tokens / Math.max(1, job.budget.total_tokens)) * 100))
    : 0;

  return (
    <>
      <div className="tool-task" hidden={focused}>
        <section className="task-form">
          <header className="task-heading">
            <h2>PDF-to-Dataset workflow</h2>
            {job && (
              <span className="optional">
                Phase: <strong>{job.workflow.phase}</strong>
              </span>
            )}
          </header>

          <div className="input-column">
            <fieldset disabled={busy}>
              <div className="dataset-upload-box">
                <input
                  ref={fileInput}
                  type="file"
                  accept=".pdf,application/pdf"
                  hidden
                  onChange={(e) => {
                    void handlePdfFile(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                {!manifest ? (
                  <div
                    className="dataset-dropzone"
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      void handlePdfFile(e.dataTransfer.files?.[0]);
                    }}
                  >
                    <p>Upload a PDF book to index sections, concepts, code, and math.</p>
                    <button
                      type="button"
                      className="primary-button"
                      disabled={!ready || busy}
                      onClick={() => fileInput.current?.click()}
                    >
                      Upload PDF
                    </button>
                  </div>
                ) : (
                  <div className="dataset-file-summary">
                    <div>
                      <strong>{manifest.filename}</strong>
                      <small>
                        {manifest.pages} pages · {manifest.sections.length} sections ·{" "}
                        {manifest.concepts.length} concepts
                        {pdf?.cached ? " · cached" : ""}
                      </small>
                    </div>
                    <div className="dataset-file-actions">
                      {pdf?.preview_text && (
                        <button
                          type="button"
                          className="small-button"
                          onClick={() => setShowPreview((v) => !v)}
                        >
                          {showPreview ? "Hide" : "Preview"}
                        </button>
                      )}
                      <button
                        type="button"
                        className="small-button"
                        onClick={() => fileInput.current?.click()}
                      >
                        Replace PDF
                      </button>
                    </div>
                  </div>
                )}
                {pdf?.preview_text && showPreview && (
                  <textarea
                    readOnly
                    rows={4}
                    className="dataset-preview-text"
                    value={pdf.preview_text}
                  />
                )}
              </div>

              {recommendations.length > 0 && (
                <div className="dataset-suggestions" role="list" aria-label="Recommended dataset types">
                  <span className="field-label">Recommended dataset types</span>
                  {recommendations.slice(0, 4).map((rec, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`dataset-suggestion-card${selectedType === rec.name ? " selected" : ""}`}
                      onClick={() => {
                        setSelectedType(rec.name);
                        setPrompt(
                          `${rec.name}: ${rec.learning_objective} Input: ${rec.input_format}. Output: ${rec.target_output_format}.`,
                        );
                      }}
                    >
                      <strong>{rec.name}</strong>
                      <small>
                        {rec.difficulty} · {rec.verification_method}
                      </small>
                    </button>
                  ))}
                </div>
              )}

              <label htmlFor="dataset-preset">
                Preset types <span className="optional">Optional</span>
                <select
                  id="dataset-preset"
                  value=""
                  onChange={(e) => {
                    const preset = DATASET_PRESETS.find((p) => p.title === e.target.value);
                    if (preset) {
                      setSelectedType(preset.title);
                      setPrompt(`${preset.title}: ${preset.prompt}`);
                    }
                  }}
                >
                  <option value="">Choose a preset (Q&amp;A, Code gen, Debugging, Math)…</option>
                  {DATASET_PRESETS.map((p) => (
                    <option key={p.title} value={p.title}>
                      {p.title} — {p.inputDesc} → {p.targetDesc}
                    </option>
                  ))}
                </select>
              </label>

              <label htmlFor="dataset-prompt">
                Dataset objective
                <textarea
                  id="dataset-prompt"
                  rows={2}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                />
              </label>

              <div className="field-row">
                <label htmlFor="target-examples">
                  Target examples
                  <input
                    id="target-examples"
                    type="number"
                    min={5}
                    max={500}
                    value={targetExamples}
                    onChange={(e) => setTargetExamples(Number(e.target.value) || 20)}
                  />
                </label>
                <label htmlFor="batch-size">
                  Batch size
                  <input
                    id="batch-size"
                    type="number"
                    min={1}
                    max={25}
                    value={batchSize}
                    onChange={(e) => setBatchSize(Number(e.target.value) || 5)}
                  />
                </label>
              </div>
              <label htmlFor="token-budget">
                Token budget (4,000 reserved)
                <input
                  id="token-budget"
                  type="number"
                  min={5000}
                  max={500000}
                  step={1000}
                  value={totalTokens}
                  onChange={(e) => setTotalTokens(Number(e.target.value) || 40000)}
                />
              </label>
            </fieldset>

            <div className="dataset-form-actions">
              <button
                type="button"
                className="primary-button full-width"
                disabled={!ready || busy || !pdf || pdf.ocr_needed || !prompt.trim()}
                onClick={() => void startPreviewJob()}
              >
                {busy && statusLabel ? statusLabel : "Plan & generate 5 preview examples"}
              </button>
            </div>
          </div>
        </section>
      </div>

      <section className="task-result" aria-label="Dataset ledger and output">
        <h2>
          {job
            ? `Dataset Ledger · ${job.progress.accepted}/${job.progress.target_examples} accepted`
            : "Dataset Ledger & Preview"}
        </h2>

        <div className="reply-content">
          {!job ? (
            <p className="result-placeholder">
              <ModeIcon mode="dataset" size={24} pixel />
              Upload a PDF, review recommended dataset types, and generate 5 validated preview examples.
            </p>
          ) : (
            <div className="dataset-stage-box">
              <div className="dataset-meta-bar">
                <span>
                  <strong>Accepted:</strong> {job.progress.accepted} ·{" "}
                  <strong>Rejected:</strong> {job.progress.rejected} ·{" "}
                  <strong>Preview:</strong> {job.preview_examples.length}
                </span>
                <small>
                  Budget: {job.budget.consumed_tokens.toLocaleString()} /{" "}
                  {job.budget.total_tokens.toLocaleString()} tokens ({budgetPct}%)
                </small>
              </div>

              <textarea
                readOnly
                aria-label="Validated JSONL examples"
                rows={12}
                className="dataset-code-editor"
                value={jsonlOutput || "No validated examples yet."}
              />
            </div>
          )}
        </div>

        <div className="message-actions">
          {busy && (
            <>
              <span role="status">{statusLabel || "Working…"}</span>
              <button type="button" onClick={requestPause}>
                Pause
              </button>
            </>
          )}

          {!busy && job && job.status !== "completed" && (
            <button
              type="button"
              className="primary-button"
              disabled={!ready}
              onClick={() => void runBatches(job)}
            >
              {job.progress.accepted > 0
                ? `Resume generation (${job.progress.accepted}/${job.progress.target_examples})`
                : "Approve preview & generate dataset"}
            </button>
          )}

          {!busy && job && activeExamples.length > 0 && (
            <>
              <CopyButton text={jsonlOutput} label="Copy JSONL" />
              <button type="button" disabled={!job.accepted_examples.length} onClick={() => void handleExport()}>
                Export JSONL + Manifest
              </button>
            </>
          )}

          {!busy && job && (
            <button type="button" onClick={() => void discardJob()}>
              Discard job
            </button>
          )}
        </div>
      </section>
    </>
  );
}
