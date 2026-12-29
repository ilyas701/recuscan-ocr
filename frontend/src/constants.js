// Champs extraits : une couleur par champ (cadres sur l'image et pastilles des résultats)
export const FIELDS = [
  { key: "company", label: "Entreprise", color: "#ff7a6b" },
  { key: "date", label: "Date", color: "#8ab6ff" },
  { key: "address", label: "Adresse", color: "#6ee0a0" },
  { key: "total", label: "Total", color: "#ffc35c" },
];

// Fichiers d'exemple servis depuis frontend/public/samples
export const SAMPLES = [
  { file: "recu_exemple.jpg", label: "Reçu (image)" },
  { file: "recu_exemple_2.jpg", label: "Reçu 2 (image)" },
  { file: "recu_incline_4deg.jpg", label: "Photo inclinée de 4°" },
  { file: "recu_exemple.pdf", label: "Reçu (PDF)" },
];

export const SCORE_COLS = ["Entreprise", "Date", "Adresse", "Total", "Moyenne"];

// Explication simple des features les plus importantes (affichées dans l'onglet Pipeline)
export const FEATURE_LABELS = {
  kw_company: "mots-clés d'entreprise (SDN BHD, ENTERPRISE…)",
  kw_address: "mots-clés d'adresse (JALAN, TAMAN…)",
  from_company_kw: "distance à la 1re ligne « entreprise »",
  idx: "numéro de la ligne",
  idx_rel: "position relative de la ligne",
  n_comma: "nombre de virgules",
  prev_kw_address: "ligne précédente = adresse ?",
  letter_r: "proportion de lettres",
  kw_stop: "mots de fin d'en-tête (TEL, GST…)",
  from_postcode: "distance au code postal",
  digit_r: "proportion de chiffres",
  eq_cash_minus_change: "= espèces − monnaie rendue",
  value_rank: "rang du montant (du plus grand)",
  value_rel_max: "montant / plus grand montant",
  count_same: "nb de fois où ce montant apparaît",
  kw_TOTAL: "mot TOTAL sur la ligne",
  value: "valeur du montant",
  n_cands: "nombre de candidats",
  line_idx_rel: "position de la ligne dans le reçu",
  char_pos: "position dans la ligne",
  line_char_h_rel: "taille des caractères (visuel)",
  len: "longueur du texte de la date",
  year_ok: "année plausible",
  kw_time: "heure sur la même ligne",
  kw_date: "mot DATE sur la ligne",
  kw_neg: "mots trompeurs (EXPIRY, DUE, VALID…)",
  cand_rank: "rang du candidat",
  year4: "année sur 4 chiffres",
  has_dash: "séparateur « - »",
  has_slash: "séparateur « / »",
};

export const MODEL_LABELS = {
  line: "Lignes → entreprise / adresse / autre",
  amount: "Montants candidats → est-ce le total ?",
  prefix: "Total → garder « RM » devant ?",
  date: "Dates candidates → est-ce la date du reçu ?",
};
