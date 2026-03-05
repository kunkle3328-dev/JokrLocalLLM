
export class HtmlInsteadOfJsonError extends Error {
  constructor(public url: string, public finalUrl: string, public status: number, public snippet: string) {
    super(`Server returned HTML instead of JSON for URL: ${url} (Status: ${status})`);
    this.name = 'HtmlInsteadOfJsonError';
  }
}

export interface FetchResult {
  text: string;
  contentType: string;
  status: number;
  ok: boolean;
  finalUrl: string;
}

export async function fetchTextChecked(url: string, opts?: RequestInit): Promise<FetchResult> {
  const response = await fetch(url, opts);
  const contentType = response.headers.get('Content-Type') || '';
  const text = await response.text();
  
  return {
    text,
    contentType,
    status: response.status,
    ok: response.ok,
    finalUrl: response.url
  };
}

export async function fetchJsonChecked<T = any>(url: string, opts?: RequestInit): Promise<T> {
  const { text, contentType, status, ok, finalUrl } = await fetchTextChecked(url, opts);
  
  if (!ok) {
    const snippet = text.slice(0, 100).replace(/\n/g, ' ');
    throw new Error(`FETCH_ERROR: ${status} for ${url}. Snippet: ${snippet}`);
  }

  const isHtml = text.trim().startsWith('<') || 
                 text.includes('<!DOCTYPE') || 
                 contentType.includes('text/html');

  if (isHtml) {
    const snippet = text.slice(0, 200).replace(/\n/g, ' ');
    throw new HtmlInsteadOfJsonError(url, finalUrl, status, snippet);
  }

  try {
    return JSON.parse(text) as T;
  } catch (e) {
    console.error('[FetchGuard] JSON Parse Error:', e, 'Content:', text.slice(0, 100));
    throw new Error(`INVALID_JSON: Failed to parse response from ${url}. Snippet: ${text.slice(0, 100)}`);
  }
}

export async function fetchChecked(url: string | URL | Request, opts?: RequestInit): Promise<Response> {
  const response = await fetch(url, opts);
  
  // We only care about checking model-related files (JSON, ONNX, etc.)
  // and preventing HTML hijacking.
  const urlString = url.toString();
  const isModelAsset = urlString.includes('.json') || 
                       urlString.includes('.onnx') || 
                       urlString.includes('.bin') ||
                       urlString.includes('.wasm');

  if (isModelAsset) {
    if (!response.ok) {
      throw new Error(`FETCH_ERROR: ${response.status} for ${urlString}`);
    }

    const contentType = response.headers.get('Content-Type') || '';
    if (contentType.includes('text/html')) {
      const text = await response.clone().text();
      const snippet = text.slice(0, 200).replace(/\n/g, ' ');
      throw new HtmlInsteadOfJsonError(urlString, response.url, response.status, snippet);
    }

    // For JSON files, we can do a more aggressive check
    if (urlString.includes('.json')) {
      const clone = response.clone();
      const text = await clone.text();
      const isHtml = text.trim().startsWith('<') || text.includes('<!DOCTYPE');
      if (isHtml) {
        const snippet = text.slice(0, 200).replace(/\n/g, ' ');
        throw new HtmlInsteadOfJsonError(urlString, response.url, response.status, snippet);
      }
    }
  }

  return response;
}
