const configuredBase = import.meta.env.VITE_API_BASE_URL?.trim() ?? "";

export const API_BASE_URL = configuredBase.replace(/\/$/, "");
export const apiUrl = (path) => `${API_BASE_URL}${path}`;
export const assetUrl = (path) => new URL(path, `${API_BASE_URL || window.location.origin}/`).toString();
