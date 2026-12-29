import { useState } from "react";
import { FEATURE_LABELS, MODEL_LABELS } from "../constants.js";

// Les 4 phases imposées par le cahier des charges
const STEPS = [
  { n: 1, title: "Prétraitement", tag: "OpenCV · pdf2image",
    text: "PDF → image 200 DPI, niveaux de gris, redressement automatique de l'inclinaison." },
  { n: 2, title: "Extraction de caractéristiques", tag: "Tesseract + EasyOCR · features",
    text: "Deux OCR lisent l'image (lignes + positions), puis vecteurs de features : mise en page, visuel, texte, contexte." },
  { n: 3, title: "Apprentissage", tag: "LightGBM · SROIE",
    text: "4 modèles entraînés sur 500 reçus SROIE annotés, étiquetage automatique par appariement approximatif." },
  { n: 4, title: "Reconnaissance", tag: "JSON",
    text: "Choix des lignes les plus probables pour chaque OCR, fusion des 2 lectures avec la base de fournisseurs connus → JSON." },
];

const PREPRO_LABELS = {
  "raw/psm6": "Image brute",
  "gray/psm6": "Niveaux de gris",
  "gray_deskew/psm6": "Gris + redressement",
  "gray_up15/psm6": "Gris + agrandissement ×1,5",
  "gray_up/psm6": "Gris + agrandissement + redressement",
  "binary_up/psm6": "Débruitage + binarisation adaptative",
  "gray/psm4": "Gris, Tesseract en mode colonne (psm 4)",
  "gray/psm6/rot4": "Photo tournée de 4°, sans redressement",
  "gray_deskew/psm6/rot4": "Photo tournée de 4°, avec redressement",
};
const RETAINED = "gray_deskew/psm6";

function Pct({ v }) {
  return <td className="num">{(v * 100).toFixed(1)} %</td>;
}

function Preprocessing({ rows }) {
  return (
    <>
      <div className="grid2">
        <div className="card">
          <h2>Ce qui est fait</h2>
          <ul className="plain">
            <li><b>PDF → image</b> avec <code>pdf2image</code> à 200 DPI (points par pouce), un peu plus que les 150 DPI suggérés, car les caractères des tickets sont petits.</li>
            <li><b>Niveaux de gris</b> : on retire la couleur, inutile pour lire le texte.</li>
            <li><b>Redressement (deskew)</b> : on mesure l'angle des lignes de texte et on tourne l'image pour les remettre à l'horizontale.</li>
          </ul>
        </div>
        <div className="card">
          <h2>Pourquoi ce choix</h2>
          <p className="note">
            9 configurations testées sur 80 reçus d'entraînement. On mesure la <b>similarité</b> entre le texte lu par Tesseract et le
            texte réel, et le <b>rappel</b> par champ : la part des valeurs à extraire qui apparaissent dans le texte OCR.
            C'est le plafond de ce que le modèle pourra trouver ensuite.
          </p>
          <p className="note">
            Sur les scans bien droits, les écarts sont faibles (l'agrandissement ×1,5 trouve même un peu mieux le total).
            Le <b>redressement</b> est retenu pour la robustesse : sur une photo tournée de 4°, il remonte le rappel de
            l'entreprise de 73,8 % à 86,2 %. La binarisation adaptative, elle, <b>dégrade</b> le rappel de l'entreprise (76,2 %).
          </p>
        </div>
      </div>
      <div className="card">
        <h2>Comparaison des prétraitements (OCR Tesseract)</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Configuration</th><th>Similarité texte</th><th>Rappel entreprise</th><th>Rappel date</th><th>Rappel adresse</th><th>Rappel total</th></tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.config} className={r.config === RETAINED ? "ours" : ""}>
                  <td>{PREPRO_LABELS[r.config] || r.config}{r.config === RETAINED && " ✓ retenu"}</td>
                  <Pct v={r.sim_texte} /><Pct v={r.recall_company} /><Pct v={r.recall_date} />
                  <Pct v={r.recall_address} /><Pct v={r.recall_total} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

function Importance({ title, rows }) {
  const max = Math.max(...rows.map((r) => r.part), 0.0001);
  return (
    <div className="card">
      <h2>{title}</h2>
      <p className="meta" style={{ marginBottom: 10 }}>Top 10 des features (part du gain total des arbres)</p>
      {rows.map((r) => (
        <div className="imp-row" key={r.feature} title={FEATURE_LABELS[r.feature] || r.feature}>
          <code>{r.feature}</code>
          <span className="imp-bar"><span style={{ width: `${(r.part / max) * 100}%` }} /></span>
          <span className="num muted">{(r.part * 100).toFixed(0)} %</span>
          {FEATURE_LABELS[r.feature] && <span className="imp-desc">{FEATURE_LABELS[r.feature]}</span>}
        </div>
      ))}
    </div>
  );
}

function Features({ importance, models }) {
  const nf = Object.fromEntries(models.map((m) => [m.name, m.n_features]));
  return (
    <>
      <div className="grid2">
        <div className="card">
          <h2>2a. OCR : Tesseract + EasyOCR sur CPU</h2>
          <p className="note">
            <b>Tesseract</b> (<code>pytesseract.image_to_data</code>, moteur LSTM, <code>--oem 1 --psm 6</code>) renvoie chaque
            mot avec sa <b>boîte englobante</b> (le rectangle x, y, largeur, hauteur qui l'entoure) et un score de confiance.
          </p>
          <p className="note">
            <b>EasyOCR</b> (deep learning : détecteur de texte CRAFT + reconnaissance CRNN) lit la même image redressée.
            Ses fautes sont différentes de celles de Tesseract : combiner les deux lectures donne plus de chances d'avoir la
            bonne. Dans les deux cas, les segments sont regroupés en lignes.
          </p>
        </div>
        <div className="card">
          <h2>2b. Vecteurs de caractéristiques</h2>
          <ul className="plain">
            <li><b>Mise en page</b> : position verticale/horizontale, largeur, centrage, rang de la ligne.</li>
            <li><b>Visuel</b> (mesuré sur les pixels) : hauteur des caractères, densité d'encre (gras), confiance OCR.</li>
            <li><b>Texte</b> : proportions lettres/chiffres, mots-clés, code postal, téléphone, formats de date et de montant.</li>
            <li><b>Contexte</b> : les mêmes indices pour les 2 lignes avant et après.</li>
          </ul>
          <p className="meta" style={{ marginTop: 8 }}>
            {nf.line} features par ligne · {nf.amount} par montant candidat · {nf.date} par date candidate
          </p>
        </div>
      </div>
      <div className="grid3">
        <Importance title="Modèle « lignes » (entreprise, adresse)" rows={importance.line || []} />
        <Importance title="Modèle « total »" rows={importance.amount || []} />
        <Importance title="Modèle « date »" rows={importance.date || []} />
      </div>
    </>
  );
}

function Training({ models, cv }) {
  return (
    <div className="grid2">
      <div className="card">
        <h2>Données et protocole</h2>
        <dl className="kv">
          <dt>Dataset</dt><dd>SROIE (ICDAR 2019), version corrigée du dépôt zzzDavid, 626 reçus annotés</dd>
          <dt>Split</dt><dd>500 entraînement / 126 test, fixe (graine 42), identique pour toutes les méthodes</dd>
          <dt>Étiquetage</dt><dd>automatique : chaque ligne OCR est appariée au texte annoté avec <code>rapidfuzz</code> (correspondance approximative, car Tesseract fait des fautes)</dd>
          <dt>Augmentation</dt><dd>chaque reçu d'entraînement est vu 2 fois : texte Tesseract (bruité) + texte annoté (propre)</dd>
          <dt>Validation</dt><dd>validation croisée 5 plis sur le train</dd>
          <dt>Matériel</dt><dd>CPU uniquement, quelques secondes d'entraînement</dd>
        </dl>
      </div>
      <div className="card">
        <h2>4 classifieurs LightGBM</h2>
        <p className="note">
          LightGBM = des centaines de petits arbres de décision entraînés l'un après l'autre, chacun corrigeant les erreurs
          des précédents (« gradient boosting »). Rapide sur CPU et efficace sur des features tabulaires.
        </p>
        <table>
          <thead><tr><th>Modèle</th><th>Rôle</th><th>Features</th><th>Arbres</th></tr></thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.name}><td><code>{m.name}</code></td><td>{MODEL_LABELS[m.name] || ""}</td><td className="num">{m.n_features}</td><td className="num">{m.n_trees}</td></tr>
            ))}
          </tbody>
        </table>
        {cv.length > 0 && (
          <p className="meta" style={{ marginTop: 10 }}>
            Validation croisée 5 plis (F1 moyen, OCR Tesseract) : {cv.find((r) => r.champ === "moyenne")?.moyenne.toFixed(3)}
            {" "}± {cv.find((r) => r.champ === "moyenne")?.ecart_type.toFixed(3)} → scores stables d'un pli à l'autre.
          </p>
        )}
      </div>
    </div>
  );
}

function Recognition() {
  return (
    <div className="grid2">
      <div className="card">
        <h2>Décodage</h2>
        <ul className="plain">
          <li><b>Entreprise / adresse</b> : la ligne la plus probable, étendue aux lignes voisines de probabilité ≥ 0,5 (une adresse tient souvent sur 2-3 lignes).</li>
          <li><b>Total</b> : le montant candidat de plus forte probabilité ; un 2e modèle décide s'il faut garder « RM » devant.</li>
          <li><b>Date</b> : le candidat date de plus forte probabilité.</li>
          <li><b>Fusion des 2 OCR</b> : le modèle extrait les champs de chaque lecture. Pour l'entreprise et l'adresse, si une
            valeur ressemble fortement à un <b>fournisseur connu</b> (≥ 90 % pour le nom, ≥ 85 % pour l'adresse), on renvoie
            l'orthographe exacte de sa fiche ; sinon, et pour la date et le total, on garde la valeur dont le modèle est le plus sûr.</li>
          <li><b>Base de fournisseurs connus</b> : construite uniquement sur les réponses des 500 reçus d'entraînement
            (<code>models/known_merchants.json</code>). Comme une liste de fournisseurs dans une entreprise.</li>
          <li><b>PDF de plusieurs pages</b> : pour chaque champ, on garde la page où le modèle est le plus confiant.</li>
        </ul>
      </div>
      <div className="card">
        <h2>Sortie JSON</h2>
        <pre className="ocr" style={{ marginTop: 6 }}>{`{
  "document": {
    "company": "…", "date": "25/12/2018",
    "address": "…", "total": "9.00"
  },
  "confidence": { "company": 0.97, … },
  "source_page": { "total": 1, … },
  "origin": { "company": "fiche connue (tesseract)", "total": "easyocr", … },
  "pages": [ { "deskew_angle": -0.4, "seconds": 6.1, … } ]
}`}</pre>
      </div>
    </div>
  );
}

export default function Pipeline({ report }) {
  const [step, setStep] = useState(1);
  return (
    <>
      <div className="steps">
        {STEPS.map((s) => (
          <button key={s.n} className="step" aria-pressed={step === s.n} onClick={() => setStep(s.n)}>
            <div className="step-n">{s.n}</div>
            <div className="step-title">{s.title}</div>
            <div className="step-text">{s.text}</div>
            <div className="step-tag">{s.tag}</div>
          </button>
        ))}
      </div>
      {step === 1 && <Preprocessing rows={report.preprocessing} />}
      {step === 2 && <Features importance={report.importance} models={report.models} />}
      {step === 3 && <Training models={report.models} cv={report.cv} />}
      {step === 4 && <Recognition />}
    </>
  );
}
