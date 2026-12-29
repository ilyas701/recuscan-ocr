import { useEffect, useMemo, useRef, useState } from "react";
import { extractFile } from "../api.js";
import { FIELDS } from "../constants.js";

// Durées de l'animation de lecture (ms)
const READ_MS = 1700; // le faisceau passe, les lignes lues s'allument
const CHOOSE_MS = 1100; // les 4 lignes retenues prennent leur couleur
const TYPE_SPEED = { company: 34, date: 45, address: 14, total: 70 };

const ORIGIN_LABELS = {
  tesseract: "lu par Tesseract",
  easyocr: "lu par EasyOCR",
  "fiche connue (tesseract)": "fournisseur connu",
  "fiche connue (easyocr)": "fournisseur connu",
};

const reducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function toCSV(items) {
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const head = ["fichier", ...FIELDS.map((f) => f.key)].join(",");
  const rows = items.filter((r) => r.data).map((r) => [r.name, ...FIELDS.map((f) => r.data.document[f.key])].map(esc).join(","));
  return [head, ...rows].join("\n");
}

/* ------------------------------------------------------------ texte qui s'écrit lettre par lettre */
function TypeText({ text, delay, speed, active }) {
  const [n, setN] = useState(active ? 0 : text.length);
  useEffect(() => {
    if (!active) { setN(text.length); return undefined; }
    setN(0);
    let i = 0;
    let iv;
    const t = setTimeout(() => {
      iv = setInterval(() => { i += 1; setN(i); if (i >= text.length) clearInterval(iv); }, speed);
    }, delay);
    return () => { clearTimeout(t); clearInterval(iv); };
  }, [text, delay, speed, active]);
  const typing = active && n > 0 && n < text.length;
  return (
    <>
      <span aria-hidden="true">{text.slice(0, n)}{typing && <span className="caret" />}</span>
      <span className="visually-hidden">{text}</span>
    </>
  );
}

/* ------------------------------------------------------------ la vitre du scanner */
function ScanView({ item, phase, page }) {
  const scan = item.data?.scans?.[page];
  if (item.status === "pending" || !scan) {
    return (
      <div className="bed" role="img" aria-label={`Lecture de ${item.name} en cours`}>
        <div className="doc pending">
          {item.preview ? <img src={item.preview} alt="" style={{ maxHeight: 500 }} /> : <div className="pdf-ghost">PDF</div>}
        </div>
        {item.status === "pending" && <div className="beam loop" />}
      </div>
    );
  }
  const { width: w, height: h } = scan;
  const fitByWidth = w / h > (0.86 * 470) / (0.92 * 560);
  const docStyle = { aspectRatio: `${w} / ${h}`, ...(fitByWidth ? { width: "86%" } : { height: "92%" }) };
  const pct = ([x0, y0, x1, y1]) => ({
    left: `${(x0 / w) * 100}%`, top: `${(y0 / h) * 100}%`,
    width: `${((x1 - x0) / w) * 100}%`, height: `${((y1 - y0) / h) * 100}%`,
  });
  const lines = Object.entries(scan.lines).flatMap(([ocr, boxes]) =>
    boxes.map((b, i) => ({ key: `${ocr}-${i}`, cls: ocr === "easyocr" ? "e" : "t", b })));
  const fieldBoxes = FIELDS.flatMap((f, k) => (scan.fields[f.key] || []).map((b, i) => ({ key: `${f.key}-${i}`, f, b, k })));
  return (
    <div className="bed">
      <div className={`doc ${phase}`} style={docStyle}>
        <img src={scan.image} alt={`Ticket ${item.name}, page ${page + 1}, redressé et en niveaux de gris`} />
        {lines.map(({ key, cls, b }) => (
          <div key={key} className={`box ${cls}`} style={{ ...pct(b), "--d": `${(b[1] / h) * (READ_MS - 150)}ms` }} />
        ))}
        {phase !== "read" && fieldBoxes.map(({ key, f, b, k }) => (
          <div key={key} className="box f" style={{ ...pct(b), "--c": f.color, "--d": `${k * 120}ms` }} />
        ))}
      </div>
      {phase === "read" && <div className="beam once" />}
    </div>
  );
}

/* ------------------------------------------------------------ une ligne de résultat */
function FieldRow({ f, value, conf, origin, page, typing, delay }) {
  const big = f.key === "total";
  const long = f.key === "address";
  const hidden = typing === "hide";
  return (
    <div className="field" style={{ "--c": f.color }}>
      <span className="field-label"><span className="swatch" />{f.label}</span>
      <span className={`field-value ${big ? "big" : ""} ${long ? "long" : ""} ${!value && !hidden ? "empty" : ""}`}>
        {hidden ? <span className="skeleton" aria-hidden="true" /> : value ? (
          <>
            <TypeText text={value} delay={delay} speed={TYPE_SPEED[f.key]} active={typing === "type"} />
            {big && typing === "show" && <span className="unit">RM</span>}
          </>
        ) : "non trouvé"}
      </span>
      <span className="field-meta">
        {!hidden && value && origin && (
          <span className={`origin ${origin.startsWith("fiche") ? "known" : ""}`}>{ORIGIN_LABELS[origin] || origin}</span>
        )}
        {!hidden && value && conf !== undefined && (
          <span className="conf" title="Probabilité donnée par LightGBM">
            {conf < 0.5 && <span className="warn">à vérifier</span>}
            <span className="conf-bar"><span style={{ width: `${Math.round(conf * 100)}%` }} /></span>
            {Math.round(conf * 100)} %
          </span>
        )}
        {!hidden && page && <span>page {page}</span>}
      </span>
    </div>
  );
}

const PHASES = ["Prétraitement", "Deux OCR", "LightGBM", "Fusion"];
const PHASE_STATE = {
  pending: ["now", "", "", ""], // le prétraitement dure moins d'une seconde côté serveur
  reading: ["done", "now", "", ""], // puis les deux OCR, la partie la plus longue
  read: ["done", "now", "", ""],
  choose: ["done", "done", "now", ""],
  write: ["done", "done", "done", "now"],
  done: ["done", "done", "done", "done"],
  error: ["", "", "", ""],
};

function Tick() {
  return (
    <svg className="tick" viewBox="0 0 14 14" aria-hidden="true"><path d="M2.5 7.5l3 3 6-7" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
  );
}

/* ------------------------------------------------------------ résultat d'un ticket (avec animation) */
function Result({ item, onPlayed, onNew }) {
  const [phase, setPhase] = useState(item.status === "pending" ? "pending" : item.played ? "done" : "read");
  const [page, setPage] = useState(0);
  const [showOcr, setShowOcr] = useState(false);
  const [preDone, setPreDone] = useState(false);
  const d = item.data;

  // Pendant l'attente, l'interface ne reçoit pas l'avancement du serveur : on suit son ordre réel
  // (prétraitement, très court, puis les deux OCR) pour ne jamais montrer deux étapes en même temps.
  useEffect(() => {
    if (item.status !== "pending") return undefined;
    setPreDone(false);
    const t = setTimeout(() => setPreDone(true), 900);
    return () => clearTimeout(t);
  }, [item.id, item.status]);

  // Ordre d'écriture des champs : chacun commence quand le précédent a fini
  const schedule = useMemo(() => {
    if (!d) return { delays: {}, total: 0 };
    let t = 0;
    const delays = {};
    for (const f of FIELDS) {
      delays[f.key] = t;
      t += (d.document[f.key] || "").length * TYPE_SPEED[f.key] + 150;
    }
    return { delays, total: t };
  }, [d]);

  useEffect(() => {
    if (item.status === "pending") { setPhase("pending"); return undefined; }
    if (item.status === "error") { setPhase("error"); return undefined; }
    if (item.played || reducedMotion()) { setPhase("done"); onPlayed(item.id); return undefined; }
    setPhase("read");
    const t1 = setTimeout(() => setPhase("choose"), READ_MS);
    const t2 = setTimeout(() => setPhase("write"), READ_MS + CHOOSE_MS);
    const t3 = setTimeout(() => { setPhase("done"); onPlayed(item.id); }, READ_MS + CHOOSE_MS + schedule.total + 200);
    return () => { clearTimeout(t1); clearTimeout(t2); clearTimeout(t3); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [item.id, item.status]);

  const seconds = d ? d.pages.reduce((s, p) => s + p.seconds, 0) : 0;
  const multi = d && d.pages.length > 1;
  const typing = phase === "write" ? "type" : phase === "done" ? "show" : "hide";
  const title = {
    pending: "Lecture en cours…",
    error: "Lecture impossible",
  }[phase] || `Ticket lu en ${seconds.toFixed(1).replace(".", ",")} s`;
  const angle = d?.pages[page]?.deskew_angle || 0;

  return (
    <div className="stage">
      <div className="scan-col">
        <ScanView item={item} phase={phase} page={page} />
        <div className="scan-meta">
          <span>{item.name}{d?.scans?.[page] ? ` · ${d.scans[page].width} × ${d.scans[page].height} px` : ""}</span>
          {d && Math.abs(angle) > 0.05 && <span>Redressé de {Math.abs(angle).toFixed(1).replace(".", ",")}°</span>}
        </div>
        {multi && (
          <div className="pager">
            {d.pages.map((_, i) => (
              <button key={i} aria-pressed={i === page} onClick={() => setPage(i)}>Page {i + 1}</button>
            ))}
          </div>
        )}
      </div>

      <div className="result-col" aria-live="polite">
        <div>
          <h1>{title}</h1>
          <p className="lead">
            {phase === "pending" && "Tesseract et EasyOCR lisent l'image. Au premier ticket, le chargement des modèles ajoute quelques secondes."}
            {phase === "error" && item.error}
            {!["pending", "error"].includes(phase) && "Deux OCR ont lu le ticket, LightGBM a choisi les bonnes lignes, puis la fusion a gardé la lecture la plus sûre pour chaque champ."}
          </p>
        </div>

        {phase !== "error" && (
          <div className="fields">
            {FIELDS.map((f) => (
              <FieldRow
                key={f.key} f={f} typing={typing} delay={schedule.delays[f.key] || 0}
                value={d?.document[f.key]} conf={d?.confidence[f.key]} origin={d?.origin?.[f.key]}
                page={multi ? d.source_page[f.key] : null}
              />
            ))}
          </div>
        )}

        <ol className="phases" aria-label="Étapes du traitement">
          {PHASES.map((p, i) => {
            const s = PHASE_STATE[phase === "pending" && preDone ? "reading" : phase][i];
            return (
              <li key={p} className={s}>
                {s === "done" ? <Tick /> : s === "now" ? <span className="spinner" style={{ width: 12, height: 12 }} /> : null}
                {i + 1}. {p}
              </li>
            );
          })}
        </ol>

        {(phase === "done" || phase === "error") && (
          <div className="actions">
            {d && (
              <button
                className="btn"
                onClick={() => download(item.name.replace(/\.[^.]+$/, "") + ".json",
                  JSON.stringify({ fichier: item.name, document: d.document, confidence: d.confidence, origin: d.origin, pages: d.pages }, null, 2),
                  "application/json")}
              >
                Télécharger le JSON
              </button>
            )}
            <button className="btn ghost" onClick={onNew}>Analyser un autre ticket</button>
            {d && (
              <button className="btn ghost" aria-expanded={showOcr} onClick={() => setShowOcr(!showOcr)}>
                {showOcr ? "Masquer" : "Voir"} le texte lu par les OCR
              </button>
            )}
          </div>
        )}
        {showOcr && d && (
          <div className="ocr-grid">
            {Object.entries(d.ocr_text[page]).map(([name, txt]) => (
              <div key={name}>
                <div className="meta">{name === "easyocr" ? "EasyOCR" : "Tesseract"}</div>
                <pre className="ocr">{txt}</pre>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------ page « Analyser » */
export default function Scanner() {
  const [items, setItems] = useState([]);
  const [currentId, setCurrentId] = useState(null);
  const [over, setOver] = useState(false);
  const input = useRef(null);
  const current = items.find((i) => i.id === currentId);

  const patch = (id, p) => setItems((prev) => prev.map((x) => (x.id === id ? { ...x, ...p } : x)));

  const run = async (files) => {
    const fresh = files.map((f) => ({
      id: crypto.randomUUID(), name: f.name, file: f, status: "pending",
      preview: f.type.startsWith("image/") ? URL.createObjectURL(f) : null,
    }));
    if (!fresh.length) return;
    setItems((prev) => [...fresh, ...prev]);
    setCurrentId(fresh[0].id);
    for (const it of fresh) { // un fichier après l'autre : les OCR occupent tout le processeur
      setCurrentId(it.id);
      try {
        const data = await extractFile(it.file);
        patch(it.id, { status: "ready", data });
      } catch (e) {
        patch(it.id, { status: "error", error: `${e.message}. Vérifiez que le fichier est une photo ou un PDF lisible, puis réessayez.` });
      }
    }
  };

  const pick = () => input.current?.click();
  const dropProps = {
    onDragOver: (e) => { e.preventDefault(); setOver(true); },
    onDragLeave: () => setOver(false),
    onDrop: (e) => { e.preventDefault(); setOver(false); run([...e.dataTransfer.files]); },
  };

  const fileInput = (
    <input ref={input} type="file" multiple accept=".jpg,.jpeg,.png,.pdf" hidden
      onChange={(e) => { run([...e.target.files]); e.target.value = ""; }} />
  );

  if (!current) {
    return (
      <div className="welcome">
        {fileInput}
        <button className={`bed dropzone ${over ? "over" : ""}`} onClick={pick} {...dropProps}
          aria-label="Choisir un ticket à analyser (JPG, PNG ou PDF)">
          <div className="beam idle-beam" aria-hidden="true" />
          <div className="dropzone-inner">
            <svg width="56" height="56" viewBox="0 0 56 56" aria-hidden="true">
              <rect x="14" y="6" width="28" height="44" rx="4" fill="none" stroke="#e4ecf5" strokeWidth="2" />
              <path d="M20 16h16M20 22h11M20 28h14M20 38h8M34 38h2" stroke="#a9bcd1" strokeWidth="2" strokeLinecap="round" />
              <line x1="6" y1="28" x2="50" y2="28" stroke="#4fd1e8" strokeWidth="3" strokeLinecap="round" />
            </svg>
            <div className="dropzone-title">Dépose un ticket ici</div>
            <div className="dropzone-sub">ou clique pour en choisir un · JPG, PNG ou PDF</div>
          </div>
        </button>
        <div>
          <h1>Dépose un ticket de caisse. Regarde l'IA le lire.</h1>
          <p>
            Deux OCR lisent la photo, un modèle LightGBM repère l'entreprise, la date, l'adresse et le total,
            puis les valeurs s'affichent, prêtes à exporter en JSON.
          </p>
        </div>
      </div>
    );
  }

  const done = items.filter((i) => i.data);
  return (
    <div {...dropProps}>
      {fileInput}
      <Result key={current.id} item={current} onNew={pick} onPlayed={(id) => patch(id, { played: true })} />
      {items.length > 1 && (
        <section className="history" aria-label="Tickets déjà analysés">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 12 }}>
            <h2 style={{ margin: 0 }}>Tickets analysés ({items.length})</h2>
            {done.length > 1 && (
              <button className="btn ghost small" onClick={() => download("tickets.csv", toCSV(items), "text/csv")}>Exporter en CSV</button>
            )}
          </div>
          <ul className="history-list">
            {items.map((it) => (
              <li key={it.id}>
                <button className="history-item" aria-pressed={it.id === currentId} onClick={() => setCurrentId(it.id)}>
                  {it.data?.scans?.[0] ? <img src={it.data.scans[0].image} alt="" /> : it.preview ? <img src={it.preview} alt="" /> : <span className="pdf-ghost" style={{ width: 40, height: 54, fontSize: 10 }}>PDF</span>}
                  <span className="h-text">
                    <span className="h-title" style={{ display: "block" }}>{it.data?.document.company || it.name}</span>
                    <span className="h-sub" style={{ display: "block" }}>
                      {it.status === "pending" ? "lecture…" : it.status === "error" ? "erreur" : `${it.data.document.total || "?"} RM · ${it.data.document.date || "sans date"}`}
                    </span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
