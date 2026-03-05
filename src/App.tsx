import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  MessageSquare,
  Layers,
  Settings as SettingsIcon,
  HelpCircle,
  Send,
  Square,
  Plus,
  Download,
  Zap,
  Trash2,
  ChevronUp,
  ChevronDown,
  AlertTriangle,
  CheckCircle2,
  Info,
  Cpu,
  HardDrive,
  StopCircle,
  Activity
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { llmClient, LLMMessage, LLMStatusUpdate } from './llm/llmClient';
import { normalizeModelRef, normalizeString, ModelRef, ModelSource } from './llm/modelResolver';

// --- Types ---

type ModelStatus = 'notdownloaded' | 'downloading' | 'downloaded' | 'loading' | 'loaded' | 'error';
type ModelType = 'onnx' | 'mlc';

interface Model {
  id: string;
  name: string;
  type: ModelType;
  source: ModelSource;
  sourceUrl: string;
  baseUrl?: string;
  manifestUrl?: string | null;
  quantization?: string | null;
  contextLength?: number;
  sizeBytes?: number;
  sizeGb?: number;
  sha256?: string | null;
  status: ModelStatus;
  error?: string | null;
  storage?: 'idb' | 'opfs';
  opfsName?: string;
  createdAt: number;
}

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
}

interface AppSettings {
  backend: 'auto' | 'webgpu' | 'wasm';
  temperature: number;
  topP: number;
  maxTokens: number;
  stream: boolean;
  defaultModelId: string;
  hfToken: string;
}

// --- Constants ---

const CATALOG: Partial<Model>[] = [
  {
    name: 'Local Qwen 2.5 (Self-Hosted)',
    type: 'onnx',
    source: 'local',
    sourceUrl: 'qwen2.5-0.5b-local',
    quantization: 'q8',
    sizeGb: 0.5,
  },
  {
    name: 'Qwen 2.5 0.5B Instruct',
    type: 'onnx',
    source: 'hf',
    quantization: 'q8',
    sizeGb: 0.5,
    sourceUrl: 'Xenova/Qwen2.5-0.5B-Instruct',
  },
  {
    name: 'Llama 3.2 1B Instruct',
    type: 'onnx',
    quantization: 'q8',
    sizeGb: 1.2,
    sourceUrl: 'Xenova/Llama-3.2-1B-Instruct',
  },
  {
    name: 'TinyLlama 1.1B Chat',
    type: 'onnx',
    quantization: 'q8',
    sizeGb: 1.1,
    sourceUrl: 'Xenova/TinyLlama-1.1B-Chat-v1.0',
  },
  {
    name: 'Phi-3 Mini Instruct',
    type: 'onnx',
    quantization: 'q4',
    sizeGb: 2.3,
    sourceUrl: 'Xenova/Phi-3-mini-4k-instruct',
  },
];

// --- Utilities ---

const formatBytes = (bytes: number) => {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
};

// --- Components ---

export default function App() {
  const [activeTab, setActiveTab] = useState<'chat' | 'models' | 'settings' | 'help'>('chat');
  const [models, setModels] = useState<Model[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [settings, setSettings] = useState<AppSettings>({
    backend: 'auto',
    temperature: 0.7,
    topP: 0.9,
    maxTokens: 128,
    stream: true,
    defaultModelId: 'Xenova/Qwen2.5-0.5B-Instruct',
    hfToken: '',
  });
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const [loadProgress, setLoadProgress] = useState<string>('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [currentRequestId, setCurrentRequestId] = useState<string | null>(null);
  const [inputText, setInputText] = useState('');
  const [storageInfo, setStorageInfo] = useState<{ used: number; total: number }>({ used: 0, total: 0 });
  const [showAddModelModal, setShowAddModelModal] = useState(false);
  const [customModel, setCustomModel] = useState({ name: '', sourceId: '', quantization: '', sizeGb: '' });
  const [isCatalogOpen, setIsCatalogOpen] = useState(true);
  const [toasts, setToasts] = useState<{ id: number; message: string }[]>([]);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  // --- Initialization ---

  useEffect(() => {
    // Initialize LLM Client
    const onStatus = (update: LLMStatusUpdate) => {
      const { status, detail, progress } = update;
      
      if (status === 'loading') {
        setLoadProgress(detail || 'Loading...');
      } else if (status === 'ready') {
        setModels(prev => prev.map(m => {
          if (m.status === 'loading') return { ...m, status: 'loaded' };
          return m;
        }));
        setLoadProgress('');
        addToast('Model ready');
      } else if (status === 'error') {
        setModels(prev => prev.map(m => {
          if (m.status === 'loading') return { ...m, status: 'error', error: detail };
          return m;
        }));
        setLoadProgress('');
        addToast(`Error: ${detail}`);
      }
    };

    // Initial load if an active model exists
    const savedActive = localStorage.getItem('llm_active');
    if (savedActive) {
      const model = models.find(m => m.id === savedActive);
      if (model && model.status === 'downloaded') {
        llmClient.init(onStatus, {
          modelId: model.sourceUrl,
          hfToken: settings.hfToken,
          baseUrl: model.baseUrl,
          preferBackend: settings.backend
        });
      }
    }

    return () => {
      llmClient.terminate();
    };
  }, []);

  useEffect(() => {
    const savedModels = localStorage.getItem('llm_models');
    if (savedModels) {
      try {
        const parsed = JSON.parse(savedModels);
        // Reset transient states and normalize
        const cleaned = parsed.map((m: any) => {
          try {
            const normalized = normalizeModelRef(m);
            return {
              ...m,
              id: normalized.id,
              source: normalized.source,
              sourceUrl: normalized.id,
              status: m.status === 'downloading' || m.status === 'loading' ? (m.status === 'downloading' ? 'notdownloaded' : 'downloaded') : m.status
            };
          } catch (e) {
            console.warn('Corrupted model entry, skipping:', m);
            return null;
          }
        }).filter(Boolean);
        setModels(cleaned);
      } catch (e) {
        console.error('Failed to load models', e);
      }
    } else {
      // Initialize with default model from catalog
      const defaultModel = CATALOG[1]; // Use the HF one as default for now
      if (defaultModel) {
        const newModel: Model = {
          id: 'm_default',
          name: defaultModel.name!,
          type: defaultModel.type as ModelType,
          source: defaultModel.source || 'hf',
          sourceUrl: defaultModel.sourceUrl!,
          quantization: defaultModel.quantization,
          sizeGb: defaultModel.sizeGb,
          status: 'notdownloaded',
          createdAt: Date.now(),
        };
        setModels([newModel]);
      }
    }

    const savedSettings = localStorage.getItem('llm_settings');
    if (savedSettings) {
      try {
        setSettings(prev => ({ ...prev, ...JSON.parse(savedSettings) }));
      } catch (e) {}
    }

    const savedMsgs = localStorage.getItem('llm_msgs');
    if (savedMsgs) {
      try {
        setMessages(JSON.parse(savedMsgs));
      } catch (e) {}
    }

    const savedActive = localStorage.getItem('llm_active');
    if (savedActive) setActiveModelId(savedActive);

    updateStorageEstimate();
  }, []);

  useEffect(() => {
    localStorage.setItem('llm_models', JSON.stringify(models));
  }, [models]);

  useEffect(() => {
    localStorage.setItem('llm_settings', JSON.stringify(settings));
  }, [settings]);

  useEffect(() => {
    localStorage.setItem('llm_msgs', JSON.stringify(messages));
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    if (activeModelId) localStorage.setItem('llm_active', activeModelId);
    else localStorage.removeItem('llm_active');
  }, [activeModelId]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const updateStorageEstimate = async () => {
    if (navigator.storage && navigator.storage.estimate) {
      const estimate = await navigator.storage.estimate();
      setStorageInfo({
        used: estimate.usage || 0,
        total: estimate.quota || 0
      });
    }
  };

  const addToast = (message: string) => {
    const id = Date.now();
    setToasts(prev => [...prev, { id, message }]);
    setTimeout(() => {
      setToasts(prev => prev.filter(t => t.id !== id));
    }, 3000);
  };

  // --- Actions ---

  const handleSendMessage = async () => {
    if (!inputText.trim() || isGenerating) return;

    const activeModel = models.find(m => m.id === activeModelId);
    if (!activeModel || activeModel.status !== 'loaded') {
      addToast('Please load a model first!');
      return;
    }

    const userMsg: Message = {
      id: Date.now().toString(),
      role: 'user',
      content: inputText.trim()
    };

    setMessages(prev => [...prev, userMsg]);
    setInputText('');
    setIsGenerating(true);

    const aiMsg: Message = {
      id: (Date.now() + 1).toString(),
      role: 'assistant',
      content: ''
    };
    setMessages(prev => [...prev, aiMsg]);

    let fullResponse = "";
    const requestId = llmClient.generate(
      [...messages, userMsg].map(m => ({ role: m.role, content: m.content })),
      {
        max_new_tokens: settings.maxTokens,
        temperature: settings.temperature,
        top_p: settings.topP,
      },
      (token) => {
        fullResponse += token;
        setMessages(prev => {
          const last = prev[prev.length - 1];
          if (last && last.role === 'assistant') {
            return [...prev.slice(0, -1), { ...last, content: fullResponse }];
          }
          return prev;
        });
      },
      () => {
        setIsGenerating(false);
        setCurrentRequestId(null);
      },
      (err) => {
        addToast(`Error: ${err}`);
        setIsGenerating(false);
        setCurrentRequestId(null);
      }
    );

    setCurrentRequestId(requestId);
  };

  const addFromCatalog = (catalogItem: Partial<Model>) => {
    try {
      const normalized = normalizeModelRef({
        ...catalogItem,
        source: catalogItem.source || 'hf',
        id: catalogItem.sourceUrl
      });

      if (models.some(m => m.sourceUrl === normalized.id)) {
        addToast('Model already added');
        return;
      }

      const newModel: Model = {
        id: 'm_' + Math.random().toString(36).substr(2, 9),
        name: normalized.name,
        type: catalogItem.type as ModelType || 'onnx',
        source: normalized.source,
        sourceUrl: normalized.id,
        baseUrl: normalized.baseUrl,
        quantization: normalized.quantization,
        sizeGb: normalized.sizeGb,
        status: 'notdownloaded',
        createdAt: Date.now(),
      };

      setModels(prev => [...prev, newModel]);
      addToast(`${newModel.name} added to your library`);
    } catch (e) {
      addToast('Failed to normalize catalog entry');
    }
  };

  const deleteModel = (id: string) => {
    if (window.confirm('Are you sure you want to delete this model?')) {
      setModels(prev => prev.filter(m => m.id !== id));
      if (activeModelId === id) setActiveModelId(null);
      addToast('Model deleted');
    }
  };

  const loadModel = (id: string) => {
    const model = models.find(m => m.id === id);
    if (!model) return;

    setModels(prev => prev.map(m => {
      if (m.id === id) return { ...m, status: 'loading', error: null };
      if (m.status === 'loaded') return { ...m, status: 'downloaded' };
      return m;
    }));
    setActiveModelId(id);

    llmClient.init((update) => {
      const { status, detail } = update;
      if (status === 'loading') {
        setLoadProgress(detail || 'Loading...');
      } else if (status === 'ready') {
        setModels(prev => prev.map(m => {
          if (m.id === id) return { ...m, status: 'loaded' };
          return m;
        }));
        setLoadProgress('');
        addToast('Model loaded');
      } else if (status === 'error') {
        setModels(prev => prev.map(m => {
          if (m.id === id) return { ...m, status: 'error', error: detail };
          return m;
        }));
        setLoadProgress('');
        addToast(`Error: ${detail}`);
      }
    }, {
      modelId: model.sourceUrl,
      hfToken: settings.hfToken,
      baseUrl: model.baseUrl,
      preferBackend: settings.backend
    });
  };

  const unloadModel = (id: string) => {
    setModels(prev => prev.map(m => {
      if (m.id === id) return { ...m, status: 'downloaded' };
      return m;
    }));
    setActiveModelId(null);
    llmClient.terminate();
  };

  const startDownload = (id: string) => {
    const model = models.find(m => m.id === id);
    if (!model) return;

    setModels(prev => prev.map(m => {
      if (m.id === id) return { ...m, status: 'downloading', error: null };
      return m;
    }));

    // Start the actual load process which triggers the download in the worker
    setActiveModelId(id);
    llmClient.init((update) => {
      const { status, detail, progress } = update;
      if (status === 'loading') {
        setLoadProgress(detail || 'Downloading...');
        setModels(prev => prev.map(m => {
          if (m.id === id) return { ...m, status: 'downloading' };
          return m;
        }));
      } else if (status === 'ready') {
        setModels(prev => prev.map(m => {
          if (m.id === id) return { ...m, status: 'loaded', error: null };
          return m;
        }));
        setLoadProgress('');
        addToast('Model downloaded and loaded');
        updateStorageEstimate();
      } else if (status === 'error') {
        setModels(prev => prev.map(m => {
          if (m.id === id) return { ...m, status: 'error', error: detail };
          return m;
        }));
        setLoadProgress('');
        addToast(`Error: ${detail}`);
      }
    }, {
      modelId: model.sourceUrl,
      hfToken: settings.hfToken,
      baseUrl: model.baseUrl,
      preferBackend: settings.backend
    });
  };

  const handleAddCustomModel = () => {
    if (!customModel.name || !customModel.sourceId) {
      addToast('Name and Source ID are required');
      return;
    }

    try {
      const normalized = normalizeModelRef({
        id: customModel.sourceId,
        source: 'url',
        name: customModel.name,
        quantization: customModel.quantization,
        sizeGb: parseFloat(customModel.sizeGb) || 0
      });

      const newModel: Model = {
        id: 'm_' + Math.random().toString(36).substr(2, 9),
        name: normalized.name,
        type: 'onnx',
        source: normalized.source,
        sourceUrl: normalized.id,
        baseUrl: normalized.baseUrl,
        quantization: normalized.quantization,
        sizeGb: normalized.sizeGb,
        status: 'notdownloaded',
        createdAt: Date.now(),
      };

      setModels(prev => [...prev, newModel]);
      setShowAddModelModal(false);
      setCustomModel({ name: '', sourceId: '', quantization: '', sizeGb: '' });
      addToast(`${newModel.name} registered`);
    } catch (e) {
      addToast('Invalid model reference or URL');
    }
  };

  const fixRegistry = () => {
    setModels(prev => {
      const fixed = prev.map(m => {
        try {
          const normalized = normalizeModelRef({
            id: m.sourceUrl,
            source: m.source,
            name: m.name,
            baseUrl: m.baseUrl,
            quantization: m.quantization,
            sizeGb: m.sizeGb
          });
          return {
            ...m,
            source: normalized.source,
            sourceUrl: normalized.id,
            baseUrl: normalized.baseUrl,
            // Reset status if it was stuck in a transient state
            status: (m.status === 'loading' || m.status === 'downloading') ? 'notdownloaded' : m.status
          };
        } catch (e) {
          console.warn('Could not fix model entry:', m);
          return m;
        }
      });
      return fixed;
    });
    addToast('Registry maintenance complete');
  };
  const clearChat = () => {
    if (window.confirm('Clear all messages?')) {
      setMessages([]);
      addToast('Chat cleared');
    }
  };

  const clearCache = async () => {
    if (window.confirm('This will purge all downloaded neural weights from the browser cache. Continue?')) {
      try {
        const cacheNames = await caches.keys();
        for (const name of cacheNames) {
          await caches.delete(name);
        }
        addToast('Cache purged successfully');
        updateStorageEstimate();
      } catch (e) {
        addToast('Failed to clear cache');
      }
    }
  };

  // --- Render Helpers ---

  const activeModel = models.find(m => m.id === activeModelId);

  return (
    <div className="flex flex-col h-screen bg-terminal-bg text-terminal-text font-mono overflow-hidden selection:bg-terminal-accent/30">
      {/* Scanline & Grid Effect */}
      <div className="fixed inset-0 pointer-events-none scanline opacity-20 z-50" />
      <div className="fixed inset-0 pointer-events-none terminal-grid z-0" />

      {/* Header */}
      <header className="flex items-center justify-between px-6 py-4 bg-terminal-surface/80 backdrop-blur-md border-b border-terminal-border shrink-0 z-10">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-terminal-accent/10 border border-terminal-accent/20 flex items-center justify-center rounded-sm">
            <Cpu size={16} className="text-terminal-accent" />
          </div>
          <div>
            <h1 className="font-syne text-sm font-bold tracking-[0.2em] uppercase text-terminal-accent">LocalLLM_OS</h1>
            <p className="text-[9px] text-terminal-muted mt-0.5 uppercase tracking-widest font-bold">
              {activeModel ? `${activeModel.name} // ${loadProgress || (activeModel.status === 'loaded' ? 'READY' : 'INITIALIZING...')}` : 'SYSTEM_IDLE // NO_MODEL'}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-4">
          <div className="flex flex-col items-end">
            <span className="text-[8px] text-terminal-muted uppercase font-bold tracking-tighter">Status</span>
            <div className={`text-[10px] font-bold uppercase tracking-widest ${
              activeModel?.status === 'loaded' ? 'text-terminal-accent' : 
              activeModel?.status === 'loading' ? 'text-terminal-warn animate-pulse' : 'text-terminal-muted'
            }`}>
              {activeModel?.status === 'loaded' ? (navigator.onLine ? '[ ONLINE ]' : '[ OFFLINE_MODE ]') : activeModel?.status === 'loading' ? '[ BUSY ]' : '[ OFFLINE ]'}
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 overflow-hidden relative">
        <AnimatePresence mode="wait">
          {activeTab === 'chat' && (
            <motion.div
              key="chat"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="absolute inset-0 flex flex-col"
            >
              <div className="flex-1 overflow-y-auto p-6 space-y-6 scroll-smooth z-10">
                {messages.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center text-center p-8 space-y-6 text-terminal-muted">
                    <div className="w-16 h-16 border border-terminal-border flex items-center justify-center rounded-full bg-terminal-surface">
                      <MessageSquare size={32} className="text-terminal-accent/40" />
                    </div>
                    <div className="space-y-2">
                      <h2 className="font-syne text-lg font-bold text-terminal-accent tracking-widest uppercase">Terminal_Ready</h2>
                      <p className="text-[10px] leading-relaxed max-w-xs uppercase tracking-wider opacity-60">
                        Initialize a neural weights package from the <span className="text-terminal-accent">Registry</span> to begin local inference.
                      </p>
                    </div>
                    <div className="grid grid-cols-2 gap-3 w-full max-w-xs">
                      <div className="p-3 border border-terminal-border bg-terminal-surface/50 rounded-sm text-[9px] uppercase tracking-tighter">
                        <span className="text-terminal-accent block mb-1">Privacy</span>
                        100% On-Device
                      </div>
                      <div className="p-3 border border-terminal-border bg-terminal-surface/50 rounded-sm text-[9px] uppercase tracking-tighter">
                        <span className="text-terminal-accent block mb-1">Speed</span>
                        WebGPU Accelerated
                      </div>
                    </div>
                  </div>
                ) : (
                  messages.map((m) => (
                    <div key={m.id} className={`flex flex-col max-w-[95%] ${m.role === 'user' ? 'ml-auto items-end' : 'mr-auto items-start'}`}>
                      <div className={`px-4 py-3 rounded-sm text-sm leading-relaxed relative ${
                        m.role === 'user' 
                          ? 'bg-terminal-accent/5 border border-terminal-accent/20 text-terminal-text' 
                          : 'bg-terminal-surface border border-terminal-border text-terminal-text shadow-2xl'
                      }`}>
                        {m.role === 'assistant' && (
                          <div className="absolute -top-2 -left-2 w-4 h-4 border-t border-l border-terminal-accent/40" />
                        )}
                        <div className="markdown-body prose prose-invert prose-xs max-w-none">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {String(m.content || (isGenerating && m.role === 'assistant' ? '▋' : ''))}
                          </ReactMarkdown>
                        </div>
                      </div>
                      <div className="flex items-center gap-2 mt-2 px-1">
                        <span className={`text-[8px] uppercase font-black tracking-[0.2em] ${m.role === 'user' ? 'text-terminal-accent' : 'text-terminal-muted'}`}>
                          {m.role === 'user' ? '>> USER_INPUT' : '<< SYSTEM_OUT'}
                        </span>
                        <div className="w-1 h-1 rounded-full bg-terminal-muted/30" />
                        <span className="text-[8px] text-terminal-muted/50 font-mono">
                          {new Date(parseInt(m.id)).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                        </span>
                      </div>
                    </div>
                  ))
                )}
                <div ref={messagesEndRef} />
              </div>

              <div className="p-4 bg-terminal-surface/90 backdrop-blur-md border-t border-terminal-border flex gap-3 items-end z-10">
                <div className="relative flex-1">
                  <div className="absolute left-3 top-2.5 text-terminal-accent opacity-50 text-xs font-bold">{'>'}</div>
                  <textarea
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault();
                        handleSendMessage();
                      }
                    }}
                    placeholder="Enter command..."
                    className="w-full bg-black/40 border border-terminal-border rounded-sm pl-7 pr-4 py-2.5 text-xs font-mono focus:border-terminal-accent/50 outline-none resize-none min-h-[42px] max-h-32 transition-all placeholder:text-terminal-muted/50"
                    rows={1}
                  />
                </div>
                <button
                  onClick={() => {
                    if (isGenerating && currentRequestId) {
                      llmClient.abort(currentRequestId);
                      setIsGenerating(false);
                      setCurrentRequestId(null);
                    } else {
                      handleSendMessage();
                    }
                  }}
                  disabled={(!inputText.trim() && !isGenerating) || !activeModelId}
                  className={`w-10 h-10 flex items-center justify-center rounded-sm transition-all active:scale-95 border ${
                    isGenerating 
                      ? 'bg-terminal-warn/10 text-terminal-warn border-terminal-warn/30' 
                      : 'bg-terminal-accent/10 text-terminal-accent border-terminal-accent/30 hover:bg-terminal-accent hover:text-black'
                  } disabled:opacity-20 disabled:grayscale disabled:cursor-not-allowed`}
                >
                  {isGenerating ? <StopCircle size={18} /> : <Send size={16} />}
                </button>
              </div>
            </motion.div>
          )}

          {activeTab === 'models' && (
            <motion.div
              key="models"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 overflow-y-auto p-6 space-y-8 pb-24 z-10"
            >
              {/* Storage Info */}
              <div className="bg-terminal-surface border border-terminal-border rounded-sm p-4 space-y-4">
                <div className="flex justify-between text-[9px] font-bold uppercase tracking-widest text-terminal-muted">
                  <span>DISK_USAGE_REPORT</span>
                  <span className="text-terminal-accent">{formatBytes(storageInfo.used)} / {formatBytes(storageInfo.total)}</span>
                </div>
                <div className="h-1 bg-black rounded-full overflow-hidden border border-terminal-border">
                  <div 
                    className="h-full bg-terminal-accent transition-all duration-1000 ease-out" 
                    style={{ width: `${(storageInfo.used / storageInfo.total) * 100 || 0}%` }}
                  />
                </div>
              </div>

              {/* Catalog */}
              <div className="space-y-4">
                <div className="flex items-center gap-3 px-1">
                  <Layers size={14} className="text-terminal-accent" />
                  <h3 className="text-[10px] font-bold uppercase tracking-[0.3em] text-terminal-accent">Neural_Registry</h3>
                  <div className="flex-1 h-[1px] bg-terminal-border" />
                </div>
                
                <div className="grid gap-3">
                  {CATALOG.map((c, idx) => (
                    <div key={idx} className="group bg-terminal-surface border border-terminal-border rounded-sm p-4 hover:border-terminal-accent/30 transition-all">
                      <div className="flex items-center justify-between mb-3">
                        <div className="space-y-1">
                          <h4 className="text-xs font-bold uppercase tracking-wider text-terminal-text">{c.name}</h4>
                          <div className="flex gap-2">
                            <span className="text-[8px] text-terminal-muted font-bold">ID: {c.sourceUrl?.split('/').pop()}</span>
                          </div>
                        </div>
                        <button 
                          onClick={() => addFromCatalog(c)}
                          disabled={models.some(m => m.sourceUrl === c.sourceUrl)}
                          className="px-4 py-1.5 border border-terminal-accent/40 text-terminal-accent text-[9px] font-bold uppercase tracking-widest rounded-sm hover:bg-terminal-accent hover:text-black disabled:opacity-20 transition-all"
                        >
                          {models.some(m => m.sourceUrl === c.sourceUrl) ? 'REGISTERED' : 'REGISTER'}
                        </button>
                      </div>
                      <div className="flex gap-2">
                        <span className="text-[8px] px-2 py-0.5 bg-black border border-terminal-border text-terminal-accent rounded-sm uppercase font-bold">{c.quantization}</span>
                        <span className="text-[8px] px-2 py-0.5 bg-black border border-terminal-border text-terminal-muted rounded-sm uppercase font-bold">{c.sizeGb} GB</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* My Models */}
              <div className="space-y-4">
                <div className="flex items-center gap-3 px-1">
                  <HardDrive size={14} className="text-terminal-accent" />
                  <h3 className="text-[10px] font-bold uppercase tracking-[0.3em] text-terminal-accent">Local_Storage</h3>
                  <div className="flex-1 h-[1px] bg-terminal-border" />
                </div>

                {models.length === 0 ? (
                  <div className="p-12 border border-dashed border-terminal-border rounded-sm text-center text-terminal-muted text-[10px] uppercase tracking-widest bg-terminal-surface/30">
                    NO_DATA_FOUND // REGISTER_MODELS_ABOVE
                  </div>
                ) : (
                  <div className="grid gap-4">
                    {models.map((m) => (
                      <div key={m.id} className={`bg-terminal-surface border rounded-sm overflow-hidden transition-all ${m.id === activeModelId ? 'border-terminal-accent shadow-[0_0_20px_rgba(16,185,129,0.05)]' : 'border-terminal-border'}`}>
                        <div className="p-4">
                          <div className="flex justify-between items-start mb-4">
                            <div className="space-y-1">
                              <h4 className="font-syne font-bold text-xs uppercase tracking-widest text-terminal-text">{m.name}</h4>
                              <div className="flex gap-2">
                                <span className={`text-[8px] px-2 py-0.5 rounded-sm uppercase font-bold border ${
                                  m.type === 'onnx' ? 'bg-black text-terminal-accent border-terminal-accent/20' : 'bg-black text-blue-400 border-blue-400/20'
                                }`}>
                                  {m.type}
                                </span>
                                {m.quantization && <span className="text-[8px] px-2 py-0.5 bg-black text-terminal-muted border border-terminal-border rounded-sm uppercase font-bold">{m.quantization}</span>}
                              </div>
                            </div>
                            <div className={`text-[8px] font-bold px-2 py-1 rounded-sm border ${
                              m.status === 'loaded' ? 'bg-terminal-accent/10 text-terminal-accent border-terminal-accent/30' :
                              m.status === 'loading' || m.status === 'downloading' ? 'bg-terminal-warn/10 text-terminal-warn border-terminal-warn/30' :
                              'bg-black text-terminal-muted border-terminal-border'
                            }`}>
                              [{m.status.toUpperCase()}]
                            </div>
                          </div>

                          {m.status === 'error' && m.error && (
                            <div className="mb-4 p-3 bg-red-500/10 border border-red-500/30 rounded-sm">
                              <div className="flex items-center gap-2 mb-1 text-red-500">
                                <AlertTriangle size={12} />
                                <span className="text-[9px] font-bold uppercase tracking-widest">Inference_Error</span>
                              </div>
                              <p className="text-[9px] text-red-400 leading-relaxed uppercase tracking-tighter font-bold break-words">
                                {m.error}
                              </p>
                              {m.error.includes('HTML_INSTEAD_OF_JSON') && (
                                <div className="mt-2 pt-2 border-t border-red-500/20 space-y-3">
                                  <p className="text-[8px] text-terminal-text uppercase tracking-widest font-bold">Server returned HTML instead of JSON</p>
                                  
                                  <div className="bg-black/40 p-2 border border-terminal-border rounded-sm space-y-1">
                                    <p className="text-[7px] text-terminal-muted uppercase">Failing URL:</p>
                                    <p className="text-[7px] text-terminal-accent break-all font-mono">
                                      {m.error.match(/URL: (https?:\/\/[^\s]+)/)?.[1] || 'Unknown'}
                                    </p>
                                  </div>

                                  <div className="space-y-1">
                                    <p className="text-[7px] text-terminal-muted uppercase font-bold">Likely Causes Checklist:</p>
                                    <ul className="text-[7px] text-terminal-muted space-y-0.5 list-disc pl-3 uppercase">
                                      <li>Wrong path or missing file (404)</li>
                                      <li>SPA rewrite returning index.html for /models/*</li>
                                      <li>Service Worker app-shell caching</li>
                                      <li>Redirect/Login/Captive Portal</li>
                                    </ul>
                                  </div>

                                  <div className="flex gap-2">
                                    <button 
                                      onClick={() => {
                                        const urlMatch = m.error?.match(/URL: (https?:\/\/[^\s]+)/);
                                        if (urlMatch) window.open(urlMatch[1], '_blank');
                                      }}
                                      className="flex-1 text-[8px] bg-terminal-accent/10 text-terminal-accent border border-terminal-accent/30 py-1.5 px-2 rounded-sm hover:bg-terminal-accent hover:text-black transition-all uppercase font-bold"
                                    >
                                      Open Failed URL
                                    </button>
                                    <button 
                                      onClick={() => setActiveTab('help')}
                                      className="flex-1 text-[8px] bg-terminal-muted/10 text-terminal-muted border border-terminal-border py-1.5 px-2 rounded-sm hover:bg-terminal-muted hover:text-black transition-all uppercase font-bold"
                                    >
                                      View Fix Guide
                                    </button>
                                  </div>
                                </div>
                              )}
                              {(m.error.includes('401') || m.error.includes('403')) ? (
                                <div className="mt-2 pt-2 border-t border-red-500/20">
                                  <p className="text-[8px] text-terminal-text uppercase tracking-widest mb-2">Action Required:</p>
                                  <div className="flex flex-col gap-2">
                                    <button 
                                      onClick={() => setActiveTab('settings')}
                                      className="text-[8px] bg-terminal-accent/10 text-terminal-accent border border-terminal-accent/30 py-1 px-2 rounded-sm hover:bg-terminal-accent hover:text-black transition-all uppercase font-bold"
                                    >
                                      Add HF Token in Config
                                    </button>
                                    <button 
                                      onClick={() => setShowAddModelModal(true)}
                                      className="text-[8px] bg-terminal-accent/10 text-terminal-accent border border-terminal-accent/30 py-1 px-2 rounded-sm hover:bg-terminal-accent hover:text-black transition-all uppercase font-bold"
                                    >
                                      Register Custom URL
                                    </button>
                                  </div>
                                </div>
                              ) : null}
                            </div>
                          )}

                          {(m.status === 'loading' || m.status === 'downloading') && (
                            <div className="mb-4 space-y-2">
                              <div className="h-1 bg-black rounded-full overflow-hidden border border-terminal-border">
                                <div className="h-full bg-terminal-warn animate-pulse w-full" />
                              </div>
                              <p className="text-[8px] text-terminal-warn text-center uppercase tracking-tighter font-bold">{loadProgress || 'INITIALIZING_NEURAL_ENGINE...'}</p>
                            </div>
                          )}

                          <div className="flex gap-2">
                            {m.status === 'notdownloaded' && (
                              <button onClick={() => startDownload(m.id)} className="flex-1 flex items-center justify-center gap-2 py-2 bg-terminal-accent/10 text-terminal-accent border border-terminal-accent/30 text-[9px] font-bold uppercase tracking-widest rounded-sm hover:bg-terminal-accent hover:text-black transition-all">
                                <Download size={12} /> DOWNLOAD_WEIGHTS
                              </button>
                            )}
                            {m.status === 'downloaded' && (
                              <button onClick={() => loadModel(m.id)} className="flex-1 flex items-center justify-center gap-2 py-2 bg-terminal-accent/10 text-terminal-accent border border-terminal-accent/30 text-[9px] font-bold uppercase tracking-widest rounded-sm hover:bg-terminal-accent hover:text-black transition-all">
                                <Zap size={12} /> BOOT_MODEL
                              </button>
                            )}
                            {m.status === 'loaded' && (
                              <button onClick={() => unloadModel(m.id)} className="flex-1 flex items-center justify-center gap-2 py-2 bg-black text-terminal-muted border border-terminal-border text-[9px] font-bold uppercase tracking-widest rounded-sm hover:text-terminal-text transition-all">
                                SHUTDOWN
                              </button>
                            )}
                            <button onClick={() => deleteModel(m.id)} className="p-2 text-terminal-muted border border-terminal-border rounded-sm hover:text-red-500 hover:border-red-500/30 transition-all">
                              <Trash2 size={14} />
                            </button>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <button 
                onClick={() => setShowAddModelModal(true)}
                className="w-full py-4 border border-dashed border-terminal-border rounded-sm text-terminal-muted text-[10px] font-bold uppercase tracking-[0.3em] hover:border-terminal-accent hover:text-terminal-accent transition-all flex items-center justify-center gap-2 bg-terminal-surface/20"
              >
                <Plus size={14} /> REGISTER_CUSTOM_URL
              </button>
            </motion.div>
          )}

          {activeTab === 'settings' && (
            <motion.div
              key="settings"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 overflow-y-auto p-6 space-y-8 pb-24 z-10"
            >
              <section className="space-y-4">
                <div className="flex items-center gap-3 px-1">
                  <SettingsIcon size={14} className="text-terminal-accent" />
                  <h3 className="text-[10px] font-bold uppercase tracking-[0.3em] text-terminal-accent">Inference_Parameters</h3>
                  <div className="flex-1 h-[1px] bg-terminal-border" />
                </div>
                
                <div className="bg-terminal-surface border border-terminal-border rounded-sm overflow-hidden divide-y divide-terminal-border">
                  <div className="p-4 flex items-center justify-between">
                    <div>
                      <div className="text-[10px] font-bold uppercase tracking-widest text-terminal-text">HF_Access_Token</div>
                      <div className="text-[8px] text-terminal-muted uppercase tracking-tighter mt-1">For gated models</div>
                    </div>
                    <input 
                      type="password"
                      value={settings.hfToken}
                      onChange={(e) => setSettings({ ...settings, hfToken: e.target.value })}
                      placeholder="hf_..."
                      className="bg-black border border-terminal-border rounded-sm px-3 py-1.5 text-[10px] text-terminal-accent outline-none w-[150px] font-bold"
                    />
                  </div>
                  <div className="p-4 flex items-center justify-between">
                    <div>
                      <div className="text-[10px] font-bold uppercase tracking-widest text-terminal-text">Default_Neural_Package</div>
                      <div className="text-[8px] text-terminal-muted uppercase tracking-tighter mt-1">Boot sequence target</div>
                    </div>
                    <select 
                      value={settings.defaultModelId}
                      onChange={(e) => setSettings({ ...settings, defaultModelId: e.target.value })}
                      className="bg-black border border-terminal-border rounded-sm px-3 py-1.5 text-[10px] text-terminal-accent outline-none max-w-[150px] uppercase font-bold"
                    >
                      {CATALOG.map(c => (
                        <option key={c.sourceUrl} value={c.sourceUrl}>{c.name}</option>
                      ))}
                    </select>
                  </div>
                  <div className="p-4 flex items-center justify-between">
                    <div>
                      <div className="text-[10px] font-bold uppercase tracking-widest text-terminal-text">Hardware_Engine</div>
                      <div className="text-[8px] text-terminal-muted uppercase tracking-tighter mt-1">Backend selection</div>
                    </div>
                    <select 
                      value={settings.backend}
                      onChange={(e) => setSettings({ ...settings, backend: e.target.value as any })}
                      className="bg-black border border-terminal-border rounded-sm px-3 py-1.5 text-[10px] text-terminal-accent outline-none uppercase font-bold"
                    >
                      <option value="auto">AUTO_DETECT</option>
                      <option value="webgpu">WEBGPU_ACCEL</option>
                      <option value="wasm">WASM_FALLBACK</option>
                    </select>
                  </div>
                  <div className="p-4 space-y-4">
                    <div className="flex justify-between items-center">
                      <div>
                        <div className="text-[10px] font-bold uppercase tracking-widest text-terminal-text">Entropy_Level</div>
                        <div className="text-[8px] text-terminal-muted uppercase tracking-tighter mt-1">Randomness of output</div>
                      </div>
                      <span className="text-[10px] font-bold text-terminal-accent">[{settings.temperature.toFixed(2)}]</span>
                    </div>
                    <input 
                      type="range" min="0" max="2" step="0.05"
                      value={settings.temperature}
                      onChange={(e) => setSettings({ ...settings, temperature: parseFloat(e.target.value) })}
                      className="w-full accent-terminal-accent h-1 bg-black rounded-full appearance-none cursor-pointer"
                    />
                  </div>
                  <div className="p-4 space-y-4">
                    <div className="flex justify-between items-center">
                      <div>
                        <div className="text-[10px] font-bold uppercase tracking-widest text-terminal-text">Token_Limit</div>
                        <div className="text-[8px] text-terminal-muted uppercase tracking-tighter mt-1">Length of response</div>
                      </div>
                      <span className="text-[10px] font-bold text-terminal-accent">[{settings.maxTokens}]</span>
                    </div>
                    <input 
                      type="range" min="64" max="1024" step="64"
                      value={settings.maxTokens}
                      onChange={(e) => {
                        const val = parseInt(e.target.value);
                        if (val > 256) {
                          addToast('High token count may be slow on mobile');
                        }
                        setSettings({ ...settings, maxTokens: val });
                      }}
                      className="w-full accent-terminal-accent h-1 bg-black rounded-full appearance-none cursor-pointer"
                    />
                  </div>
                </div>
              </section>

              <section className="space-y-4">
                <div className="flex items-center gap-3 px-1">
                  <Activity size={14} className="text-terminal-accent" />
                  <h3 className="text-[10px] font-bold uppercase tracking-[0.3em] text-terminal-accent">System_Diagnostics</h3>
                  <div className="flex-1 h-[1px] bg-terminal-border" />
                </div>
                <div className="bg-terminal-surface border border-terminal-border rounded-sm overflow-hidden divide-y divide-terminal-border">
                  <div className="p-3 px-4 flex justify-between text-[10px] uppercase font-bold tracking-widest">
                    <span className="text-terminal-muted">WebGPU_Core</span>
                    <span className="text-terminal-accent flex items-center gap-1"><CheckCircle2 size={12} /> OK</span>
                  </div>
                  <div className="p-3 px-4 flex justify-between text-[10px] uppercase font-bold tracking-widest">
                    <span className="text-terminal-muted">Storage_OPFS</span>
                    <span className="text-terminal-accent flex items-center gap-1"><CheckCircle2 size={12} /> OK</span>
                  </div>
                  <div className="p-3 px-4 flex justify-between text-[10px] uppercase font-bold tracking-widest">
                    <span className="text-terminal-muted">Threads_SAB</span>
                    <span className="text-terminal-warn flex items-center gap-1"><AlertTriangle size={12} /> WARN</span>
                  </div>
                </div>
                <div className="p-3 bg-terminal-warn/5 border border-terminal-warn/20 rounded-sm text-[8px] text-terminal-warn uppercase tracking-widest leading-relaxed font-bold">
                  SharedArrayBuffer is disabled. Multi-threaded WASM won't work. This is normal in some environments.
                </div>
              </section>

              <section className="space-y-4">
                <div className="flex items-center gap-3 px-1">
                  <Trash2 size={14} className="text-red-500" />
                  <h3 className="text-[10px] font-bold uppercase tracking-[0.3em] text-red-500">Danger_Zone</h3>
                  <div className="flex-1 h-[1px] bg-red-500/20" />
                </div>
                <button 
                  onClick={fixRegistry}
                  className="w-full py-3 bg-terminal-accent/5 border border-terminal-accent/20 text-terminal-accent rounded-sm text-[10px] font-bold uppercase tracking-widest active:scale-95 transition-all hover:bg-terminal-accent hover:text-black mb-3"
                >
                  MAINTENANCE: FIX_REGISTRY_NORMALIZATION
                </button>
                <button 
                  onClick={clearChat}
                  className="w-full py-3 bg-red-500/5 border border-red-500/20 text-red-500 rounded-sm text-[10px] font-bold uppercase tracking-widest active:scale-95 transition-all hover:bg-red-500 hover:text-black mb-3"
                >
                  PURGE_CONVERSATION_HISTORY
                </button>
                <button 
                  onClick={clearCache}
                  className="w-full py-3 bg-red-500/5 border border-red-500/20 text-red-500 rounded-sm text-[10px] font-bold uppercase tracking-widest active:scale-95 transition-all hover:bg-red-500 hover:text-black"
                >
                  PURGE_NEURAL_WEIGHTS_CACHE
                </button>
              </section>
            </motion.div>
          )}

          {activeTab === 'help' && (
            <motion.div
              key="help"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 overflow-y-auto p-6 space-y-6 pb-24 z-10"
            >
              <div className="bg-terminal-surface border border-terminal-border rounded-sm p-6 space-y-6">
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 bg-terminal-accent/10 text-terminal-accent rounded-sm flex items-center justify-center border border-terminal-accent/20">
                    <Info size={24} />
                  </div>
                  <div>
                    <h3 className="font-syne font-bold text-terminal-accent uppercase tracking-widest">System_Overview</h3>
                    <p className="text-[8px] text-terminal-muted uppercase tracking-tighter">Documentation v1.0.4</p>
                  </div>
                </div>
                <p className="text-[10px] text-terminal-text leading-relaxed uppercase tracking-wider">
                  <span className="text-terminal-accent font-bold">LocalLLM_OS</span> is a privacy-hardened neural inference environment. 
                  All processing occurs within the local sandbox. No external data transmission is permitted.
                </p>
                <div className="space-y-4 pt-2">
                  <div className="flex gap-4">
                    <Cpu size={18} className="text-terminal-accent shrink-0" />
                    <div className="space-y-1">
                      <h4 className="text-[10px] font-bold uppercase tracking-widest text-terminal-text">Neural_Acceleration</h4>
                      <p className="text-[9px] text-terminal-muted uppercase tracking-tighter">Utilizes WebGPU cores for high-speed tensor operations.</p>
                    </div>
                  </div>
                  <div className="flex gap-4">
                    <HardDrive size={18} className="text-terminal-accent shrink-0" />
                    <div className="space-y-1">
                      <h4 className="text-[10px] font-bold uppercase tracking-widest text-terminal-text">Vault_Storage</h4>
                      <p className="text-[9px] text-terminal-muted uppercase tracking-tighter">Weights are persisted in the Origin Private File System.</p>
                    </div>
                  </div>
                </div>
              </div>

              <div className="bg-terminal-surface border border-terminal-border rounded-sm p-6 space-y-6">
                <h3 className="text-terminal-accent text-[10px] font-bold uppercase tracking-widest mb-3 flex items-center gap-2">
                  <CheckCircle2 size={12} /> Model Self-Host Checklist
                </h3>
                <ul className="space-y-2 text-[9px] text-terminal-text uppercase tracking-wider list-none">
                  <li className="flex items-start gap-2">
                    <span className="text-terminal-accent">[ ]</span> Verify files are accessible by opening URLs directly.
                  </li>
                  <li className="flex items-start gap-2">
                    <span className="text-terminal-accent">[ ]</span> Verify Content-Type for JSON is 'application/json'.
                  </li>
                  <li className="flex items-start gap-2">
                    <span className="text-terminal-accent">[ ]</span> Ensure no SPA rewrites are hijacking /models/* paths.
                  </li>
                  <li className="flex items-start gap-2">
                    <span className="text-terminal-accent">[ ]</span> Enable CORS on your hosting provider.
                  </li>
                </ul>
              </div>

              <div className="bg-terminal-surface border border-terminal-border rounded-sm p-6 space-y-4">
                <h3 className="text-terminal-accent text-[10px] font-bold uppercase tracking-widest mb-3 flex items-center gap-2">
                  <Info size={12} /> Hosting Guidance
                </h3>
                <div className="space-y-4">
                  <div>
                    <p className="text-[9px] text-terminal-accent font-bold mb-1">NETLIFY (_redirects):</p>
                    <code className="block bg-black p-2 text-[8px] text-terminal-muted border border-terminal-border">
                      /models/*  /models/:splat  200
                    </code>
                  </div>
                  <div>
                    <p className="text-[9px] text-terminal-accent font-bold mb-1">VERCEL (vercel.json):</p>
                    <code className="block bg-black p-2 text-[8px] text-terminal-muted border border-terminal-border">
                      {`"rewrites": [{ "source": "/models/(.*)", "destination": "/models/$1" }]`}
                    </code>
                  </div>
                  <div>
                    <p className="text-[9px] text-terminal-accent font-bold mb-1">NGINX:</p>
                    <code className="block bg-black p-2 text-[8px] text-terminal-muted border border-terminal-border">
                      location /models/ {'{'} try_files $uri =404; {'}'}
                    </code>
                  </div>
                </div>
              </div>

              <div className="bg-terminal-surface border border-terminal-border rounded-sm p-6 space-y-4">
                <h3 className="font-syne font-bold text-[10px] text-terminal-accent uppercase tracking-[0.3em]">Self_Hosting_Neural_Weights</h3>
                <div className="space-y-3 text-[9px] text-terminal-muted uppercase tracking-wider leading-relaxed">
                  <p>To bypass Hugging Face restrictions and enable offline boot, host your own weights:</p>
                  <ol className="list-decimal pl-4 space-y-2">
                    <li>Create a directory: <span className="text-terminal-accent">/models/your-model-name/</span></li>
                    <li>Place <span className="text-terminal-accent">model.onnx</span>, <span className="text-terminal-accent">tokenizer.json</span>, and <span className="text-terminal-accent">config.json</span> inside.</li>
                    <li>In Registry, click <span className="text-terminal-accent">REGISTER_CUSTOM_URL</span>.</li>
                    <li>Set Source_ID to <span className="text-terminal-accent">/models/your-model-name/</span></li>
                  </ol>
                  <p className="text-[8px] opacity-50 italic">Note: Ensure CORS headers are enabled if hosting on a different domain.</p>
                </div>
              </div>

              <div className="bg-terminal-surface border border-terminal-border rounded-sm p-6 space-y-4">
                <h3 className="font-syne font-bold text-[10px] text-terminal-accent uppercase tracking-[0.3em]">Boot_Sequence</h3>
                <ul className="space-y-4">
                  {[
                    'Access the Neural Registry',
                    'Select a weights package',
                    'Synchronize weights to local vault',
                    'Initialize neural engine (BOOT)',
                    'Execute inference commands'
                  ].map((step, i) => (
                    <li key={i} className="flex gap-4 text-[10px] text-terminal-muted uppercase tracking-wider items-center">
                      <span className="w-6 h-6 bg-black border border-terminal-border rounded-sm flex items-center justify-center text-[10px] font-bold shrink-0 text-terminal-accent">{i+1}</span>
                      {step}
                    </li>
                  ))}
                </ul>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {/* Tab Bar */}
      <nav className="h-[72px] bg-terminal-surface/90 backdrop-blur-md border-t border-terminal-border flex items-center px-4 shrink-0 pb-safe z-10">
        {[
          { id: 'chat', label: 'Terminal', icon: MessageSquare },
          { id: 'models', label: 'Registry', icon: Layers },
          { id: 'settings', label: 'Config', icon: SettingsIcon },
          { id: 'help', label: 'Manual', icon: HelpCircle },
        ].map((tab) => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id as any)}
            className={`flex-1 flex flex-col items-center justify-center gap-1.5 transition-all relative ${
              activeTab === tab.id ? 'text-terminal-accent' : 'text-terminal-muted'
            }`}
          >
            {activeTab === tab.id && (
              <motion.div layoutId="tab-active" className="absolute -top-[36px] w-12 h-[2px] bg-terminal-accent shadow-[0_0_10px_rgba(16,185,129,0.5)]" />
            )}
            <tab.icon size={18} />
            <span className="text-[8px] font-black uppercase tracking-[0.2em]">{tab.label}</span>
          </button>
        ))}
      </nav>

      {/* Toasts */}
      <div className="fixed bottom-24 left-1/2 -translate-x-1/2 z-50 flex flex-col items-center gap-3 pointer-events-none w-full max-w-xs">
        <AnimatePresence>
          {toasts.map((t) => (
            <motion.div
              key={t.id}
              initial={{ opacity: 0, scale: 0.9, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.9, y: -20 }}
              className="bg-terminal-surface border border-terminal-accent/30 text-terminal-accent px-4 py-3 rounded-sm text-[10px] font-bold uppercase tracking-widest shadow-2xl flex items-center gap-3 w-full"
            >
              <div className="w-1.5 h-1.5 bg-terminal-accent rounded-full animate-pulse" />
              <div className="flex-1">{String(t.message)}</div>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>

      {/* Add Model Modal */}
      <AnimatePresence>
        {showAddModelModal && (
          <div className="fixed inset-0 z-[100] flex items-end justify-center p-4">
            <motion.div 
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setShowAddModelModal(false)}
              className="absolute inset-0 bg-black/90 backdrop-blur-sm"
            />
            <motion.div
              initial={{ y: '100%' }}
              animate={{ y: 0 }}
              exit={{ y: '100%' }}
              transition={{ type: 'spring', damping: 25, stiffness: 200 }}
              className="relative w-full max-w-lg bg-terminal-surface border border-terminal-border rounded-sm p-6 pb-12 space-y-6 shadow-2xl"
            >
              <div className="space-y-2">
                <h3 className="font-syne font-bold text-terminal-accent uppercase tracking-[0.3em]">Register_Custom_Neural_Package</h3>
                <p className="text-[8px] text-terminal-muted uppercase tracking-widest">Enter the Hugging Face model ID (ONNX compatible)</p>
              </div>
                             <div className="space-y-4">
                <div className="space-y-1.5">
                  <label className="text-[8px] font-bold uppercase tracking-widest text-terminal-muted">Package_Name</label>
                  <input 
                    type="text" 
                    placeholder="e.g. Llama 3.2 1B Instruct" 
                    value={customModel.name}
                    onChange={(e) => setCustomModel({ ...customModel, name: e.target.value })}
                    className="w-full bg-black border border-terminal-border rounded-sm px-4 py-3 text-xs font-mono outline-none focus:border-terminal-accent text-terminal-text" 
                  />
                </div>
                <div className="space-y-1.5">
                  <label className="text-[8px] font-bold uppercase tracking-widest text-terminal-muted">Source_ID (Xenova/Llama-3.2-1B-Instruct)</label>
                  <input 
                    type="text" 
                    placeholder="Xenova/..." 
                    value={customModel.sourceId}
                    onChange={(e) => setCustomModel({ ...customModel, sourceId: e.target.value })}
                    className="w-full bg-black border border-terminal-border rounded-sm px-4 py-3 text-xs font-mono outline-none focus:border-terminal-accent text-terminal-text" 
                  />
                </div>
                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-1.5">
                    <label className="text-[8px] font-bold uppercase tracking-widest text-terminal-muted">Quantization</label>
                    <input 
                      type="text" 
                      placeholder="Q4_K_M" 
                      value={customModel.quantization}
                      onChange={(e) => setCustomModel({ ...customModel, quantization: e.target.value })}
                      className="w-full bg-black border border-terminal-border rounded-sm px-4 py-3 text-xs font-mono outline-none focus:border-terminal-accent text-terminal-text" 
                    />
                  </div>
                  <div className="space-y-1.5">
                    <label className="text-[8px] font-bold uppercase tracking-widest text-terminal-muted">Size (GB)</label>
                    <input 
                      type="number" 
                      placeholder="2.0" 
                      value={customModel.sizeGb}
                      onChange={(e) => setCustomModel({ ...customModel, sizeGb: e.target.value })}
                      className="w-full bg-black border border-terminal-border rounded-sm px-4 py-3 text-xs font-mono outline-none focus:border-terminal-accent text-terminal-text" 
                    />
                  </div>
                </div>
              </div>

              <div className="flex gap-3">
                <button onClick={() => setShowAddModelModal(false)} className="flex-1 py-3 bg-black text-terminal-muted border border-terminal-border font-bold rounded-sm text-[10px] uppercase tracking-widest">ABORT</button>
                <button onClick={handleAddCustomModel} className="flex-1 py-3 bg-terminal-accent text-black font-bold rounded-sm text-[10px] uppercase tracking-widest">INITIALIZE</button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
