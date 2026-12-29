import { useEffect, useState } from "react";
import { fetchHealth, fetchReport } from "./api.js";
import Performance from "./components/Performance.jsx";
import Pipeline from "./components/Pipeline.jsx";
import Scanner from "./components/Scanner.jsx";

const TABS = [
  { id: "scan", label: "Analyser" },
  { id: "pipeline", label: "Comment ça marche" },
  { id: "perf", label: "Résultats du modèle" },
];

const HEADS = {
  pipeline: {
    title: "Comment ReçuScan lit un ticket",
    text: "Quatre phases, du pixel au JSON : préparer l'image, la lire avec deux OCR, choisir les bonnes lignes avec LightGBM, puis fusionner les deux lectures.",
  },
  perf: {
    title: "Résultats du modèle",
    text: "Scores F1 sur les 126 tickets de test du dataset SROIE, que le modèle n'a jamais vus pendant l'entraînement. Une réponse compte comme juste seulement si elle est identique, lettre par lettre.",
  },
};

function useHealth() {
  const [h, setH] = useState({ state: "wait" });
  useEffect(() => {
    let stop = false;
    let t;
    const ping = async () => {
      try {
        const r = await fetchHealth();
        if (!stop) setH({ state: "ok", easyocr: r.easyocr });
      } catch {
        if (!stop) { setH({ state: "off" }); t = setTimeout(ping, 4000); } // le serveur démarre peut-être encore
      }
    };
    ping();
    return () => { stop = true; clearTimeout(t); };
  }, []);
  return h;
}

export default function App() {
  const [tab, setTab] = useState("scan");
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  const health = useHealth();

  useEffect(() => {
    if (tab === "scan" || report) return;
    fetchReport().then(setReport).catch((e) => setError(e.message));
  }, [tab, report]);

  const status = health.state === "ok"
    ? { cls: "ok", text: health.easyocr ? "Tesseract et EasyOCR prêts" : "Tesseract prêt (EasyOCR non installé)" }
    : health.state === "off"
      ? { cls: "off", text: "Serveur en démarrage…" }
      : { cls: "wait", text: "Connexion au serveur…" };

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
            <rect x="7" y="3" width="20" height="28" rx="3" fill="none" stroke="#e4ecf5" strokeWidth="2" />
            <line x1="3" y1="17" x2="31" y2="17" stroke="#4fd1e8" strokeWidth="2.5" strokeLinecap="round" />
          </svg>
          ReçuScan
        </div>
        <nav className="tabs" aria-label="Sections">
          {TABS.map((t) => (
            <button key={t.id} aria-current={tab === t.id ? "page" : undefined} onClick={() => setTab(t.id)}>{t.label}</button>
          ))}
        </nav>
        <div className="status" role="status"><span className={`status-dot ${status.cls}`} />{status.text}</div>
      </header>

      <main className="page">
        {/* toujours monté (masqué) pour garder les tickets analysés quand on change d'onglet */}
        <div hidden={tab !== "scan"}><Scanner /></div>
        {tab !== "scan" && (
          <>
            <div className="section-head">
              <h1>{HEADS[tab].title}</h1>
              <p>{HEADS[tab].text}</p>
            </div>
            {error && <div className="error">Impossible de charger les résultats : {error}. Vérifiez que le serveur tourne (uvicorn backend.main:app --port 8000).</div>}
            {!report && !error && <div className="loading"><span className="spinner" /> Chargement…</div>}
            {tab === "pipeline" && report && <Pipeline report={report} />}
            {tab === "perf" && report && <Performance report={report} />}
          </>
        )}
      </main>
      <footer className="footer">Projet de vision par ordinateur · Sujet 4 : OCR-Based Information Extraction from Images and PDFs · dataset SROIE (ICDAR 2019)</footer>
    </>
  );
}
