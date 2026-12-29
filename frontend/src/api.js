// Appels à l'API FastAPI (en dev, Vite redirige /api vers http://localhost:8000)

async function handle(res) {
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Erreur ${res.status}`);
  }
  return res.json();
}

export async function extractFile(file) {
  const form = new FormData();
  form.append("file", file);
  return handle(await fetch("/api/extract", { method: "POST", body: form }));
}

export async function fetchReport() {
  return handle(await fetch("/api/report"));
}

export async function fetchHealth() {
  return handle(await fetch("/api/health"));
}
