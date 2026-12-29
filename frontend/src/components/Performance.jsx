import { SCORE_COLS } from "../constants.js";

const OURS = "Modèle final";
const MID = "Notre modèle";
const REGEX = "Baseline regex";
const GITHUB = "Code GitHub";

const ABLATION_LABELS = {
  "LightGBM (train Tesseract)": "Entraîné sur le texte Tesseract seul",
  "LightGBM (train Tesseract + OCR annoté)": "Entraîné sur Tesseract + texte annoté (retenu)",
  "Ablation : sans features visuelles": "Retenu, mais sans les features visuelles",
};

function ScoreCell({ v, color, ref_ }) {
  const d = ref_ !== undefined ? v - ref_ : null;
  return (
    <td>
      <div className="score-cell">
        <span className="score-bar"><span style={{ width: `${v * 100}%`, background: color }} /></span>
        {v.toFixed(3)}
        {d !== null && Math.abs(d) >= 0.0005 && (
          <span className={`delta ${d < 0 ? "neg" : ""}`}>{d > 0 ? "+" : ""}{(d * 100).toFixed(1)}</span>
        )}
      </div>
    </td>
  );
}

function ComparisonTable({ ocr, rows }) {
  const regex = rows.find((r) => r.methode.startsWith(REGEX));
  const hasGithub = rows.some((r) => r.methode.startsWith(GITHUB));
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <div className="filename">F1 sur le jeu de test SROIE (126 reçus) · {ocr}</div>
          <div className="meta">
            Correspondance exacte avec l'annotation, comme dans la compétition ICDAR 2019. En vert : gain du modèle final
            par rapport à la baseline regex, en points de F1.
          </div>
        </div>
      </div>
      <div className="table-wrap">
        <table className="scores">
          <thead><tr><th>Méthode</th>{SCORE_COLS.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>
            {rows.map((r) => {
              const ours = r.methode.startsWith(OURS);
              const mid = r.methode.startsWith(MID);
              return (
                <tr key={r.methode} className={ours ? "ours" : mid ? "mid" : ""}>
                  <td>{r.methode}</td>
                  {SCORE_COLS.map((c) => (
                    <ScoreCell key={c} v={r[c]} color={ours ? "#4fd1e8" : mid ? "#6f9cc7" : "#5d718a"} ref_={ours && regex ? regex[c] : undefined} />
                  ))}
                </tr>
              );
            })}
            {!hasGithub && (
              <tr>
                <td>Code GitHub : BiLSTM (zzzDavid/ICDAR-2019-SROIE)</td>
                <td colSpan={SCORE_COLS.length} className="muted">
                  À entraîner sur GPU : <code>notebooks/baseline_github_bilstm_colab.ipynb</code>, puis copier les fichiers
                  <code>scores_bilstm_*.csv</code> dans <code>results/</code>.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function OcrImprovement({ rows }) {
  if (!rows?.length) return null;
  const LABELS = {
    tesseract: "Tesseract seul",
    "tesseract + fournisseurs connus": "Tesseract + fournisseurs connus",
    easyocr: "EasyOCR seul",
    "easyocr + fournisseurs connus": "EasyOCR + fournisseurs connus",
    "fusion Tesseract + EasyOCR + fournisseurs connus": "Fusion Tesseract + EasyOCR + fournisseurs (retenu)",
  };
  const cols = [["company", "Entreprise"], ["date", "Date"], ["address", "Adresse"], ["total", "Total"], ["moyenne", "Moyenne"],
    ["moyenne_magasins_connus", "Moy. magasins connus"], ["moyenne_magasins_nouveaux", "Moy. magasins nouveaux"]];
  return (
    <div className="card">
      <h2>Amélioration de la lecture (bout en bout, 126 reçus de test)</h2>
      <p className="meta" style={{ marginBottom: 10 }}>
        Deux OCR lisent chaque reçu ; le même modèle LightGBM extrait les champs de chaque lecture, puis on garde, champ par
        champ, la valeur qui correspond à un <b>fournisseur connu</b> (liste construite sur les seules réponses d'entraînement)
        ou celle dont le modèle est le plus sûr. Magasins connus = déjà vus à l'entraînement (91 reçus) ; nouveaux = jamais vus (35).
      </p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Lecture</th>{cols.map(([, l]) => <th key={l}>{l}</th>)}</tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.methode} className={r.methode.startsWith("fusion") ? "ours" : ""}>
                <td>{LABELS[r.methode] || r.methode}</td>
                {cols.map(([k]) => <td key={k} className="num">{Number(r[k]).toFixed(3)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="meta" style={{ marginTop: 10 }}>
        Le gain vient surtout des magasins déjà connus. Sur un magasin jamais vu, seule une meilleure lecture peut aider :
        l'entreprise et l'adresse restent limitées par les fautes de l'OCR (la métrique exige une correspondance exacte).
      </p>
    </div>
  );
}

function Kpis({ comparison }) {
  const get = (m, o) => comparison.find((r) => r.methode.startsWith(m) && r.ocr.startsWith(o));
  const oursGt = get(OURS, "OCR annoté");
  const regexGt = get(REGEX, "OCR annoté");
  const oursT = get(OURS, "Bout en bout");
  const regexT = get(REGEX, "Bout en bout");
  if (!oursGt || !regexGt || !oursT || !regexT) return null;
  const kpis = [
    { label: "F1 moyen · OCR annoté", value: oursGt.Moyenne, ref: regexGt.Moyenne },
    { label: "F1 du montant total · OCR annoté", value: oursGt.Total, ref: regexGt.Total },
    { label: "F1 moyen · bout en bout", value: oursT.Moyenne, ref: regexT.Moyenne },
    { label: "F1 du montant total · bout en bout", value: oursT.Total, ref: regexT.Total },
  ];
  return (
    <div className="kpis">
      {kpis.map((k) => (
        <div className="kpi" key={k.label}>
          <div className="kpi-label">{k.label}</div>
          <div className="kpi-value">{k.value.toFixed(3)}</div>
          <div className="kpi-sub up">+{((k.value - k.ref) * 100).toFixed(1)} pts vs baseline regex ({k.ref.toFixed(3)})</div>
        </div>
      ))}
    </div>
  );
}

export default function Performance({ report }) {
  const { comparison, ablation, cv, ocr_improvement } = report;
  const ocrs = [...new Set(comparison.map((r) => r.ocr))];
  const keys = ["company", "date", "address", "total", "moyenne"];
  return (
    <>
      <Kpis comparison={comparison} />
      {ocrs.map((ocr) => (
        <ComparisonTable key={ocr} ocr={ocr} rows={comparison.filter((r) => r.ocr === ocr)} />
      ))}

      <OcrImprovement rows={ocr_improvement} />

      <div className="grid2">
        <div className="card">
          <h2>Expériences : données d'entraînement et ablation (LightGBM, Tesseract)</h2>
          <p className="meta" style={{ marginBottom: 10 }}>
            F1 moyen sur le test. Une <b>ablation</b> consiste à retirer une partie du modèle pour mesurer ce qu'elle apporte.
          </p>
          <table>
            <thead><tr><th>Variante</th><th>OCR annoté</th><th>Tesseract</th><th>Total (Tess.)</th></tr></thead>
            <tbody>
              {[...new Set(ablation.map((r) => r.modele))].map((m) => {
                const g = ablation.find((r) => r.modele === m && r.ocr_test === "gt");
                const t = ablation.find((r) => r.modele === m && r.ocr_test === "tesseract");
                return (
                  <tr key={m} className={m.includes("+ OCR annoté") ? "ours" : ""}>
                    <td>{ABLATION_LABELS[m] || m}</td>
                    <td className="num">{g?.moyenne.toFixed(3)}</td>
                    <td className="num">{t?.moyenne.toFixed(3)}</td>
                    <td className="num">{t?.total.toFixed(3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="card">
          <h2>Validation croisée 5 plis (OCR Tesseract)</h2>
          <p className="meta" style={{ marginBottom: 10 }}>
            Le train est découpé en 5 parts : on entraîne sur 4, on teste sur la 5e, 5 fois. Un petit écart-type = un modèle stable.
          </p>
          <table>
            <thead><tr><th>Champ</th><th>F1 moyen</th><th>Écart-type</th></tr></thead>
            <tbody>
              {keys.map((k) => {
                const r = cv.find((x) => x.champ === k);
                return r ? (
                  <tr key={k} className={k === "moyenne" ? "ours" : ""}>
                    <td>{k}</td><td className="num">{r.moyenne.toFixed(3)}</td><td className="num">± {r.ecart_type.toFixed(3)}</td>
                  </tr>
                ) : null;
              })}
            </tbody>
          </table>
        </div>
      </div>

      <p className="muted note">
        « OCR annoté » isole la qualité de l'extracteur (texte parfait fourni par SROIE ; le modèle final y ajoute la base de
        fournisseurs connus). « Bout en bout » mesure toute la chaîne, telle qu'elle tourne dans cette application (pour le
        modèle final : fusion de Tesseract et EasyOCR) : les fautes de lecture de l'OCR y comptent. L'écart entre les deux
        montre que la limite principale est l'OCR (noms d'entreprise et adresses mal lus), pas l'extracteur.
      </p>
    </>
  );
}
