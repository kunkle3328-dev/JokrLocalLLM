
export type ModelSource = 'local' | 'hf' | 'url';

export interface ModelRef {
  id: string;
  source: ModelSource;
  baseUrl?: string;
  name: string;
  quantization?: string;
  sizeGb?: number;
}

/**
 * Normalizes a string to prevent .split() crashes and ensures it's a string.
 */
export function normalizeString(x: any): string {
  if (typeof x === 'string') return x;
  if (x === null || x === undefined) return '';
  try {
    return String(x);
  } catch (e) {
    return '';
  }
}

/**
 * Normalizes a base URL to ensure it ends with a slash, strips index.html,
 * and resolves relative to location.origin if needed.
 */
export function normalizeBaseUrl(url: string): string {
  let normalized = normalizeString(url).trim();
  if (!normalized) return '';

  // Strip index.html or other common filenames
  normalized = normalized.replace(/\/(index\.html|index\.php|home\.html)$/i, '/');

  // Ensure it starts with a protocol or /
  if (!normalized.startsWith('http') && !normalized.startsWith('/')) {
    normalized = '/' + normalized;
  }

  // Resolve relative to origin if it starts with /
  if (normalized.startsWith('/')) {
    normalized = window.location.origin + normalized;
  }

  // Ensure trailing slash
  if (!normalized.endsWith('/')) {
    normalized += '/';
  }

  // Clean up double slashes (except after protocol)
  normalized = normalized.replace(/([^:]\/)\/+/g, '$1');

  return normalized;
}

/**
 * Normalizes a model reference from various possible formats (string, object, etc.)
 */
export function normalizeModelRef(input: any): ModelRef {
  if (!input) {
    throw new Error('MISSING_MODEL_REFERENCE');
  }

  // If it's already a well-formed object
  if (typeof input === 'object' && input.id && input.source) {
    return {
      id: normalizeString(input.id),
      source: input.source as ModelSource,
      baseUrl: input.baseUrl ? normalizeBaseUrl(input.baseUrl) : undefined,
      name: normalizeString(input.name || input.id),
      quantization: input.quantization ? normalizeString(input.quantization) : undefined,
      sizeGb: typeof input.sizeGb === 'number' ? input.sizeGb : undefined,
    };
  }

  // If it's just a string (legacy or simple HF ID)
  if (typeof input === 'string') {
    const id = normalizeString(input);
    const isUrl = id.startsWith('http') || id.startsWith('/');
    return {
      id,
      source: isUrl ? 'url' : 'hf',
      name: id.split('/').filter(Boolean).pop() || id,
      baseUrl: isUrl ? normalizeBaseUrl(id) : undefined
    };
  }

  throw new Error('INVALID_MODEL_REFERENCE_FORMAT');
}

/**
 * Resolves the actual fetch URL for a model asset
 */
export function resolveModelUrl(ref: ModelRef, hfToken?: string): { 
  baseUrl: string; 
  headers: Record<string, string>;
  isGated: boolean;
} {
  const headers: Record<string, string> = {};
  let baseUrl = '';
  let isGated = false;

  switch (ref.source) {
    case 'local':
      // Assets hosted on the same origin under /models/
      baseUrl = normalizeBaseUrl(`/models/${ref.id}/`);
      break;
    case 'url':
      // Custom user-provided URL
      baseUrl = normalizeBaseUrl(ref.baseUrl || ref.id);
      break;
    case 'hf':
    default:
      // Hugging Face
      baseUrl = `https://huggingface.co/${ref.id}/resolve/main/`;
      if (hfToken) {
        headers['Authorization'] = `Bearer ${hfToken}`;
      }
      break;
  }

  return { baseUrl, headers, isGated };
}
