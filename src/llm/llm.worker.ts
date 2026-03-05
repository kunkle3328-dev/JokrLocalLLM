import { pipeline, env } from '@xenova/transformers';
import { fetchJsonChecked, fetchChecked, HtmlInsteadOfJsonError } from '../utils/fetchGuard';

// Configuration for local inference
env.allowLocalModels = true;
env.allowRemoteModels = true;
env.useBrowserCache = true;

// Override fetch to use our guard
(env as any).fetch = fetchChecked;

let generator: any = null;
let currentModelId: string | null = null;

/**
 * Preflight check to detect gated/blocked models or HTML-as-JSON errors
 */
async function preflightCheck(modelId: string, baseUrl: string, headers: Record<string, string>) {
  try {
    // Try to fetch a small config file to check access and content type
    const url = `${baseUrl}config.json`;
    await fetchJsonChecked(url, { method: 'GET', headers });
    return true;
  } catch (error: any) {
    if (error instanceof HtmlInsteadOfJsonError) {
      throw new Error(`HTML_INSTEAD_OF_JSON: The server returned HTML instead of JSON for ${error.url}. This usually means a 404 page or SPA redirect. Snippet: ${error.snippet}`);
    }
    if (error.message.includes('401') || error.message.includes('403')) {
      throw new Error(`ACCESS_DENIED: ${error.message}`);
    }
    // If it's a network error or something else, we might still want to try the actual load
    console.warn('[Worker] Preflight check failed, but continuing...', error);
    return true;
  }
}

/**
 * Loads a manifest.json if it exists and returns the file list
 */
async function loadManifest(baseUrl: string, headers: Record<string, string>) {
  try {
    const url = `${baseUrl}manifest.json`;
    const manifest = await fetchJsonChecked(url, { method: 'GET', headers });
    return manifest;
  } catch (e) {
    if (e instanceof HtmlInsteadOfJsonError) {
      throw e; // Re-throw if it's an HTML error, as this is critical
    }
    console.log('[Worker] No manifest.json found or failed to load, proceeding with default discovery.');
    return null;
  }
}

/**
 * Pre-fetches and validates files from a manifest
 */
async function prefetchFromManifest(manifest: any, baseUrl: string, headers: Record<string, string>) {
  if (!manifest || !manifest.files) return;

  const files = manifest.files;
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const url = `${baseUrl}${file.path}`;
    
    self.postMessage({ 
      type: 'status', 
      status: 'loading', 
      detail: `Validating ${file.path}... (${i + 1}/${files.length})` 
    });

    try {
      if (file.type === 'json') {
        await fetchJsonChecked(url, { method: 'GET', headers });
      } else {
        const response = await fetchChecked(url, { method: 'GET', headers });
        await response.arrayBuffer();
      }
      
      self.postMessage({ 
        type: 'status', 
        status: 'loading', 
        detail: `Finished ${file.path}` 
      });
    } catch (error: any) {
      if (file.required !== false) {
        throw error;
      }
      console.warn(`[Worker] Optional file ${file.path} failed to prefetch:`, error);
    }
  }
}

/**
 * Handle messages from the main thread
 */
self.onmessage = async (event: MessageEvent) => {
  const { type, payload, requestId } = event.data;

  switch (type) {
    case 'init':
      let modelId = 'Xenova/Qwen2.5-0.5B-Instruct';
      try {
        const { 
          modelId: requestedModelId, 
          preferBackend = 'auto', 
          hfToken, 
          baseUrl: customBaseUrl 
        } = payload;
        
        if (requestedModelId) modelId = requestedModelId;
        
        if (currentModelId === modelId && generator) {
          self.postMessage({ type: 'status', status: 'ready', detail: 'Model already loaded' });
          return;
        }

        self.postMessage({ type: 'status', status: 'loading', detail: `Resolving ${modelId}...` });

        // Resolve source and headers
        const headers: Record<string, string> = {};
        let finalBaseUrl = '';

        if (customBaseUrl) {
          finalBaseUrl = customBaseUrl;
        } else if (modelId.startsWith('http')) {
          finalBaseUrl = modelId;
        } else {
          // Default HF resolution if no custom URL
          finalBaseUrl = `https://huggingface.co/${modelId}/resolve/main/`;
          if (hfToken) {
            headers['Authorization'] = `Bearer ${hfToken}`;
          }
        }

        if (!finalBaseUrl.endsWith('/')) finalBaseUrl += '/';

        // 1. Load Manifest if available
        const manifest = await loadManifest(finalBaseUrl, headers);
        if (manifest) {
          self.postMessage({ type: 'status', status: 'loading', detail: `Manifest loaded: ${manifest.displayName || modelId}` });
          // 2. Pre-fetch and validate files from manifest
          await prefetchFromManifest(manifest, finalBaseUrl, headers);
        } else {
          // 3. Fallback Preflight check (check config.json)
          try {
            await preflightCheck(modelId, finalBaseUrl, headers);
          } catch (preflightError: any) {
            if (preflightError.message.includes('ACCESS_DENIED')) {
              throw new Error(`ACCESS DENIED: HUGGING FACE RETURNED 401/403. THIS MODEL MIGHT BE GATED OR THE CONNECTION IS BLOCKED. (${modelId})`);
            }
            if (preflightError.message.includes('HTML_INSTEAD_OF_JSON')) {
              throw preflightError;
            }
          }
        }

        // Configure environment for this specific load
        env.remoteHost = finalBaseUrl.split('/resolve/')[0] || 'https://huggingface.co';
        env.remotePathTemplate = finalBaseUrl.includes('/resolve/') 
          ? '{model}/resolve/{revision}/' 
          : '{model}/'; // For custom URLs that don't follow HF structure

        // Note: transformers.js doesn't easily support custom headers per request in the current version
        // but we can try to override the fetch function if needed. 
        // For now, we rely on the preflight check to warn the user.

        self.postMessage({ type: 'status', status: 'loading', detail: `Initializing ${modelId}...` });

        // Backend selection
        const hasGpu = !!(self.navigator as any).gpu;
        const device = (preferBackend === 'webgpu' && hasGpu) || (preferBackend === 'auto' && hasGpu) 
          ? 'webgpu' 
          : 'cpu';

        console.log(`[Worker] Initializing pipeline for ${modelId} on ${device}`);

        generator = await pipeline('text-generation', modelId, {
          device: device as any,
          progress_callback: (progress: any) => {
            if (progress.status === 'progress') {
              self.postMessage({ 
                type: 'status', 
                status: 'loading', 
                progress: progress.progress,
                detail: `Downloading ${progress.file}: ${Math.round(progress.progress)}%` 
              });
            } else if (progress.status === 'initiate') {
              self.postMessage({ 
                type: 'status', 
                status: 'loading', 
                detail: `Initiating ${progress.file}...` 
              });
            } else if (progress.status === 'done') {
              self.postMessage({ 
                type: 'status', 
                status: 'loading', 
                detail: `Finished ${progress.file}` 
              });
            }
          }
        } as any);

        currentModelId = modelId;
        self.postMessage({ type: 'status', status: 'ready', detail: `Model loaded on ${device}` });
      } catch (error: any) {
        console.error('[Worker] Init Error:', error);
        let errorDetail = error.message || 'Failed to initialize model';
        if (errorDetail.includes('401') || errorDetail.includes('403') || errorDetail.includes('Unauthorized')) {
          errorDetail = `ACCESS DENIED: HUGGING FACE RETURNED 401/403. THIS MODEL MIGHT BE GATED OR THE CONNECTION IS BLOCKED. (${modelId})`;
        }
        self.postMessage({ type: 'status', status: 'error', detail: errorDetail });
      }
      break;

    case 'generate':
      if (!generator) {
        self.postMessage({ type: 'error', requestId, detail: 'Model not initialized' });
        return;
      }

      try {
        const { messages, params } = payload;
        
        // Format messages for the model
        const prompt = messages.map((m: any) => `${m.role}: ${m.content}`).join('\n') + '\nassistant:';

        let lastLength = 0;
        await generator(prompt, {
          ...params,
          callback_function: (beams: any) => {
            const decodedText = generator.tokenizer.decode(beams[0].output_token_ids, {
              skip_special_tokens: true,
            });
            
            // Send only the new tokens
            const newText = decodedText.slice(lastLength);
            if (newText) {
              self.postMessage({ type: 'token', requestId, token: newText });
              lastLength = decodedText.length;
            }
          }
        });

        self.postMessage({ type: 'done', requestId });
      } catch (error: any) {
        self.postMessage({ type: 'error', requestId, detail: error.message || 'Generation failed' });
      }
      break;

    case 'abort':
      self.postMessage({ type: 'done', requestId });
      break;
  }
};
