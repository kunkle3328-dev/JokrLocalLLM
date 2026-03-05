export type LLMStatus = 'loading' | 'ready' | 'error';

export interface LLMStatusUpdate {
  status: LLMStatus;
  detail?: string;
  progress?: number;
}

export interface LLMMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface LLMGenerateParams {
  max_new_tokens: number;
  temperature: number;
  top_p: number;
  repetition_penalty?: number;
  stop?: string[];
}

class LLMClient {
  private worker: Worker | null = null;
  private statusCallback: ((update: LLMStatusUpdate) => void) | null = null;
  private tokenCallbacks: Map<string, (token: string) => void> = new Map();
  private doneCallbacks: Map<string, () => void> = new Map();
  private errorCallbacks: Map<string, (error: string) => void> = new Map();

  init(onStatus: (update: LLMStatusUpdate) => void, config: { modelId: string; hfToken?: string; baseUrl?: string; preferBackend?: string }) {
    if (this.worker) {
      this.worker.terminate();
    }

    this.statusCallback = onStatus;
    
    // Vite worker import pattern
    this.worker = new Worker(new URL('./llm.worker.ts', import.meta.url), {
      type: 'module'
    });

    this.worker.onmessage = (event) => {
      const { type, status, detail, progress, token, requestId } = event.data;

      switch (type) {
        case 'status':
          if (this.statusCallback) {
            this.statusCallback({ status, detail, progress });
          }
          break;
        case 'token':
          const tcb = this.tokenCallbacks.get(requestId);
          if (tcb) tcb(token);
          break;
        case 'done':
          const dcb = this.doneCallbacks.get(requestId);
          if (dcb) dcb();
          this.cleanupRequest(requestId);
          break;
        case 'error':
          const ecb = this.errorCallbacks.get(requestId);
          if (ecb) ecb(detail || 'Unknown error');
          this.cleanupRequest(requestId);
          break;
      }
    };

    this.worker.onerror = (err) => {
      console.error('Worker error:', err);
      if (this.statusCallback) {
        this.statusCallback({ status: 'error', detail: 'Worker failed to start. Check console for details.' });
      }
    };

    this.worker.postMessage({
      type: 'init',
      payload: config
    });
  }

  generate(
    messages: LLMMessage[],
    params: LLMGenerateParams,
    onToken: (token: string) => void,
    onDone: () => void,
    onError: (err: string) => void
  ): string {
    if (!this.worker) {
      onError('LLM Client not initialized');
      return '';
    }

    const requestId = Math.random().toString(36).substring(7);
    this.tokenCallbacks.set(requestId, onToken);
    this.doneCallbacks.set(requestId, onDone);
    this.errorCallbacks.set(requestId, onError);

    this.worker.postMessage({
      type: 'generate',
      requestId,
      payload: { messages, params }
    });

    return requestId;
  }

  abort(requestId: string) {
    if (this.worker) {
      this.worker.postMessage({ type: 'abort', requestId });
    }
    this.cleanupRequest(requestId);
  }

  private cleanupRequest(requestId: string) {
    this.tokenCallbacks.delete(requestId);
    this.doneCallbacks.delete(requestId);
    this.errorCallbacks.delete(requestId);
  }

  terminate() {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
  }
}

export const llmClient = new LLMClient();
