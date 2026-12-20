export const API_BASE =
  (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000").replace(/\/$/, "");

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  let data = {};
  try {
    data = await res.json();
  } catch {
    data = { message: `Server returned status ${res.status}` };
  }

  if (!res.ok) {
    const error = new Error(data.message || `Request failed (${res.status})`);
    error.details = data.details || null;
    error.status = res.status;
    throw error;
  }

  return data;
}

export const api = {
  getHealth: () => request("/health"),
  predict: (payload) =>
    request("/predict", { method: "POST", body: JSON.stringify(payload) }),
  explain: (payload) =>
    request("/explain", { method: "POST", body: JSON.stringify(payload) }),
  getHistory: (limit = 10) =>
    request(`/predictions?limit=${limit}&include_explanation=true`),
  getPredictionById: (id) =>
    request(`/predictions/${encodeURIComponent(id)}`),
  getGlobalShap: () => request("/explanations/global"),
};

export function buildAssetUrl(relativePath, bustCache = false) {
  if (!relativePath) return "";
  const clean = relativePath.startsWith("/") ? relativePath : `/${relativePath}`;
  return bustCache ? `${API_BASE}${clean}?t=${Date.now()}` : `${API_BASE}${clean}`;
}