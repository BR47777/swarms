import { useEffect, useMemo, useRef, useState } from "react";
import {
  A2uiSurface,
  type ReactCatalogComponent
} from "@a2ui/react/v0_9";
import { basicCatalog } from "@a2ui/web_core/v0_9/basic_catalog";
import {
  A2uiMessageSchema,
  type A2uiMessage,
  MessageProcessor,
  type ActionPayload,
  type SurfaceModel
} from "@a2ui/web_core/v0_9";

type Settings = {
  tenantId: string;
  agentId: string;
  apiKey: string;
  openaiKey: string;
  nebiusKey: string;
  adkNebiusKey: string;
  wakuUrl: string;
  wakuKey: string;
  goModelUrl: string;
  goModelKey: string;
  redisUrl: string;
  milvusUri: string;
  milvusToken: string;
  autoLoopUrl: string;
  autoLoopKey: string;
};

type IntegrationName =
  | "google-adk"
  | "waku-memory"
  | "gomodel"
  | "redis"
  | "milvus"
  | "agent-autoloop";

const MODULES: Array<{
  id: IntegrationName;
  title: string;
  category: string;
  summary: string;
  steps: string[];
  demoTask: string;
}> = [
  {
    id: "google-adk",
    title: "Google ADK 2.16",
    category: "Agent runtime",
    summary:
      "Run a Nebius-backed ADK agent with per-request credentials, retry policy, and execution metrics.",
    steps: [
      "Provide a Nebius API key in Connectors.",
      "Submit a task to the ADK runtime.",
      "Review the response, token usage, and run time."
    ],
    demoTask:
      "Explain how ADK retry handling improves reliability in a multi-agent workflow."
  },
  {
    id: "waku-memory",
    title: "Waku Memory",
    category: "Persistent memory",
    summary:
      "Discover Waku MCP tools and retrieve authorized shared agent memory.",
    steps: [
      "Configure the Waku MCP endpoint and API key.",
      "Search memory with this tenant and agent identity.",
      "Inspect the MCP tool and returned evidence."
    ],
    demoTask:
      "Find relevant project decisions and summarize the most recent one."
  },
  {
    id: "gomodel",
    title: "GoModel Gateway",
    category: "Model routing",
    summary:
      "Send a model request through the configured gateway and inspect its response and usage.",
    steps: [
      "Configure the gateway URL and API key.",
      "Route a task through the gateway.",
      "Review the provider response and execution record."
    ],
    demoTask:
      "Summarize how a model gateway can route and fail over requests."
  },
  {
    id: "redis",
    title: "Redis Session State",
    category: "Short-term memory",
    summary:
      "Read tenant- and agent-namespaced execution state without exposing connection details.",
    steps: [
      "Provide a Redis connection URL.",
      "Choose a key to inspect.",
      "Review the scoped value returned by Redis."
    ],
    demoTask: "agent-paradise-demo"
  },
  {
    id: "milvus",
    title: "Milvus Vector Memory",
    category: "Semantic retrieval",
    summary:
      "Search a Milvus collection with an explicit query vector and tenant/agent filters.",
    steps: [
      "Configure the Milvus URI and token.",
      "Provide a vector matching the collection schema.",
      "Review nearest-neighbor results and metadata."
    ],
    demoTask: "Retrieve semantically related agent memories."
  },
  {
    id: "agent-autoloop",
    title: "Agent Autoloop",
    category: "Autonomous execution",
    summary:
      "Send an event into Agent Autoloop so its configured rules can schedule and execute work.",
    steps: [
      "Configure the Agent Autoloop hub URL and API key.",
      "Emit a uniquely identified event.",
      "Review the hub acknowledgment and continue execution there."
    ],
    demoTask:
      "Demonstrate an event-triggered follow-up task from Agent Paradise."
  }
];

type Provider = "openai" | "nebius";

type ProviderCheck = {
  valid: boolean;
  message: string;
};

type ProviderChecks = Partial<Record<Provider, ProviderCheck>>;

type ProviderValidationResponse = Record<Provider, ProviderCheck>;

type AgentReport = {
  tenant_id?: string;
  agent_id?: string;
  classification?: string;
  model?: string;
  model_role?: string;
  route?: {
    provider?: string;
    region?: string;
    reason?: string;
    approved?: boolean;
  };
  decision?: {
    label?: string;
    noul?: number;
    confidence?: number;
    threshold?: number;
    provider?: string;
    error?: string;
  };
  verification?: {
    verified?: boolean;
    checks?: Record<string, boolean>;
  };
  approval_status?: string;
  usage?: Record<string, number>;
  latency_ms?: number;
  cost_usd?: number;
  output?: string;
  error?: string;
};

type RunResponse = {
  report?: AgentReport;
  [key: string]: unknown;
};

const SETTINGS_KEY = "bazai-ui-settings-v1";

function readSettings(): Settings {
  try {
    const saved = localStorage.getItem(SETTINGS_KEY);
    if (saved) {
      const parsed = JSON.parse(saved) as Partial<Settings>;
      return {
        tenantId: parsed.tenantId ?? "tenant-demo",
        agentId: parsed.agentId ?? "bazai-agent",
        apiKey: "",
        openaiKey: "",
        nebiusKey: "",
        adkNebiusKey: "",
        wakuUrl: "",
        wakuKey: "",
        goModelUrl: "",
        goModelKey: "",
        redisUrl: "",
        milvusUri: "",
        milvusToken: "",
        autoLoopUrl: "",
        autoLoopKey: ""
      };
    }
  } catch {
    // Ignore stale local settings; credentials are never restored.
  }
  return {
    tenantId: "tenant-demo",
    agentId: "bazai-agent",
    apiKey: "",
    openaiKey: "",
    nebiusKey: "",
    adkNebiusKey: "",
    wakuUrl: "",
    wakuKey: "",
    goModelUrl: "",
    goModelKey: "",
    redisUrl: "",
    milvusUri: "",
    milvusToken: "",
    autoLoopUrl: "",
    autoLoopKey: ""
  };
}

function updateMessage(
  surfaceId: string,
  path: string,
  value: unknown
): A2uiMessage {
  return {
    version: "v0.9",
    updateDataModel: { surfaceId, path, value }
  };
}

function statusLabel(status?: string) {
  if (!status) return "Ready";
  return status.replaceAll("_", " ");
}

export default function App() {
  const processorRef =
    useRef<MessageProcessor<ReactCatalogComponent> | null>(null);
  const settingsRef = useRef<Settings>(readSettings());
  const [settings, setSettings] = useState<Settings>(
    settingsRef.current
  );
  const [providerChecks, setProviderChecks] =
    useState<ProviderChecks>({});
  const providerChecksRef = useRef<ProviderChecks>({});
  const [providerValidating, setProviderValidating] =
    useState(false);
  const [providerValidationError, setProviderValidationError] =
    useState("");
  const [integrationName, setIntegrationName] =
    useState<IntegrationName>("google-adk");
  const [integrationTask, setIntegrationTask] = useState(
    MODULES[0].demoTask
  );
  const [integrationVector, setIntegrationVector] = useState("");
  const [integrationBusy, setIntegrationBusy] = useState(false);
  const [integrationOutput, setIntegrationOutput] = useState("");
  const [integrationError, setIntegrationError] = useState("");
  const [selectedProvider, setSelectedProvider] =
    useState<Provider>("openai");
  const selectedProviderRef = useRef<Provider>("openai");
  const [surfaces, setSurfaces] = useState<
    SurfaceModel<ReactCatalogComponent>[]
  >([]);
  const [report, setReport] = useState<AgentReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [apiError, setApiError] = useState("");
  const [health, setHealth] = useState("checking");
  const [activeSection, setActiveSection] = useState("workspace");

  const processor = useMemo(
    () =>
      new MessageProcessor<ReactCatalogComponent>(
        [basicCatalog],
        (action) =>
          processorRef.current
            ? handleAction(
                processorRef.current,
                action,
                settingsRef.current,
                selectedProviderRef.current,
                providerChecksRef.current,
                setReport,
                setBusy,
                setApiError
              )
            : undefined
      ),
    []
  );
  processorRef.current = processor;

  useEffect(() => {
    let active = true;
    const created = processor.onSurfaceCreated(() => {
      if (active) {
        setSurfaces(Array.from(processor.model.surfacesMap.values()));
      }
    });
    const deleted = processor.onSurfaceDeleted(() => {
      if (active) {
        setSurfaces(Array.from(processor.model.surfacesMap.values()));
      }
    });

    async function initialize() {
      try {
        const [surfaceResponse, healthResponse] = await Promise.all([
          fetch("/v1/ui/surface"),
          fetch("/v1/health")
        ]);
        if (!surfaceResponse.ok) {
          throw new Error("Could not load the BazAI workspace.");
        }
        const messages: A2uiMessage[] =
          A2uiMessageSchema.array().parse(
            await surfaceResponse.json()
          );
        if (active) {
          processor.processMessages(messages);
        }
        if (healthResponse.ok && active) {
          const result = await healthResponse.json();
          setHealth(result.status ?? "online");
        }
      } catch (error) {
        if (active) {
          setApiError(
            error instanceof Error
              ? error.message
              : "Could not initialize BazAI."
          );
          setHealth("offline");
        }
      }
    }

    void initialize();
    return () => {
      active = false;
      created.unsubscribe();
      deleted.unsubscribe();
    };
  }, [processor]);

  function updateSettings(next: Settings) {
    settingsRef.current = next;
    setSettings(next);
    localStorage.setItem(
      SETTINGS_KEY,
      JSON.stringify({
        tenantId: next.tenantId,
        agentId: next.agentId
      })
    );
  }

  function updateProviderChecks(next: ProviderChecks) {
    providerChecksRef.current = next;
    setProviderChecks(next);
  }

  function updateProviderCredential(
    provider: Provider,
    value: string
  ) {
    const next =
      provider === "openai"
        ? { ...settingsRef.current, openaiKey: value }
        : { ...settingsRef.current, nebiusKey: value };
    updateSettings(next);
    updateProviderChecks({
      ...providerChecksRef.current,
      [provider]: undefined
    });
  }

  function selectProvider(provider: Provider) {
    selectedProviderRef.current = provider;
    setSelectedProvider(provider);
  }

  async function validateProviderCredentials() {
    if (!settings.tenantId.trim() || !settings.agentId.trim()) {
      setProviderValidationError(
        "Set a tenant ID and agent ID before validating keys."
      );
      return;
    }

    setProviderValidating(true);
    setProviderValidationError("");
    const headers: Record<string, string> = {
      "X-Tenant-ID": settings.tenantId.trim(),
      "X-Agent-ID": settings.agentId.trim()
    };
    if (settings.apiKey) {
      headers.Authorization = `Bearer ${settings.apiKey}`;
    }
    if (settings.openaiKey.trim()) {
      headers["X-OpenAI-Api-Key"] = settings.openaiKey.trim();
    }
    if (settings.nebiusKey.trim()) {
      headers["X-Nebius-Api-Key"] = settings.nebiusKey.trim();
    }

    try {
      const response = await fetch("/v1/providers/validate", {
        method: "POST",
        headers
      });
      if (!response.ok) {
        throw await responseError(response);
      }
      const result =
        (await response.json()) as ProviderValidationResponse;
      updateProviderChecks(result);
    } catch (error) {
      setProviderValidationError(
        error instanceof Error
          ? error.message
          : "Provider validation failed."
      );
    } finally {
      setProviderValidating(false);
    }
  }

  async function runIntegrationScenario() {
    if (!settings.tenantId.trim() || !settings.agentId.trim()) {
      setIntegrationError(
        "Set a tenant ID and agent ID before running a connector."
      );
      return;
    }
    if (!integrationTask.trim()) {
      setIntegrationError("Enter a task for the connector.");
      return;
    }

    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      "X-Tenant-ID": settings.tenantId.trim(),
      "X-Agent-ID": settings.agentId.trim()
    };
    if (settings.apiKey) {
      headers.Authorization = `Bearer ${settings.apiKey}`;
    }

    const credentialHeaders: Partial<Record<IntegrationName, string>> = {
      "google-adk": settings.adkNebiusKey
        ? "X-Nebius-Api-Key"
        : undefined,
      "waku-memory": settings.wakuKey
        ? "X-Waku-Api-Key"
        : undefined,
      gomodel: settings.goModelKey
        ? "X-GoModel-Api-Key"
        : undefined,
      redis: settings.redisUrl ? "X-Redis-Url" : undefined,
      milvus: settings.milvusToken
        ? "X-Milvus-Token"
        : undefined,
      "agent-autoloop": settings.autoLoopKey
        ? "X-Agent-Autoloop-Api-Key"
        : undefined
    };
    const credentialValues: Partial<Record<IntegrationName, string>> = {
      "google-adk": settings.adkNebiusKey,
      "waku-memory": settings.wakuKey,
      gomodel: settings.goModelKey,
      redis: settings.redisUrl,
      milvus: settings.milvusToken,
      "agent-autoloop": settings.autoLoopKey
    };
    const headerName = credentialHeaders[integrationName];
    const credentialValue = credentialValues[integrationName]?.trim();
    if (headerName && credentialValue) {
      headers[headerName] = credentialValue;
    }
    if (integrationName === "waku-memory" && settings.wakuUrl.trim()) {
      headers["X-Waku-Url"] = settings.wakuUrl.trim();
    }
    if (integrationName === "gomodel") {
      if (settings.goModelUrl.trim()) {
        headers["X-GoModel-Url"] = settings.goModelUrl.trim();
      }
    }
    if (integrationName === "milvus") {
      if (settings.milvusUri.trim()) {
        headers["X-Milvus-Uri"] = settings.milvusUri.trim();
      }
    }
    if (integrationName === "agent-autoloop") {
      if (settings.autoLoopUrl.trim()) {
        headers["X-Agent-Autoloop-Url"] =
          settings.autoLoopUrl.trim();
      }
    }

    const context: Record<string, unknown> = {
      tenant_id: settings.tenantId.trim(),
      agent_id: settings.agentId.trim()
    };
    if (integrationName === "waku-memory") {
      context.operation = "search";
    } else if (integrationName === "redis") {
      context.operation = "get";
      context.key = integrationTask.trim();
    } else if (integrationName === "milvus") {
      context.operation = "search";
      try {
        context.vector = JSON.parse(integrationVector);
      } catch {
        setIntegrationError("Milvus vector must be valid JSON.");
        return;
      }
    } else if (integrationName === "agent-autoloop") {
      context.operation = "event";
      context.event_type = "agent.paradise.task";
      context.event_id = crypto.randomUUID();
    }

    setIntegrationBusy(true);
    setIntegrationError("");
    setIntegrationOutput("");
    try {
      const registration = await fetch("/v1/agents/register", {
        method: "POST",
        headers,
        body: JSON.stringify({
          agent_id: settings.agentId.trim(),
          role: "connector-operator",
          allowed_tools: [],
          permissions: [
            `integration:${integrationName}:execute`
          ]
        })
      });
      if (!registration.ok) {
        throw await responseError(registration);
      }

      const response = await fetch(
        "/v1/integrations/scenarios/run",
        {
          method: "POST",
          headers,
          body: JSON.stringify({
            scenario: integrationName,
            task: integrationTask.trim(),
            context
          })
        }
      );
      if (!response.ok) {
        throw await responseError(response);
      }
      setIntegrationOutput(
        JSON.stringify(await response.json(), null, 2)
      );
    } catch (error) {
      setIntegrationError(
        error instanceof Error
          ? error.message
          : "Connector execution failed."
      );
    } finally {
      setIntegrationBusy(false);
    }
  }

  const reportItems = report?.verification?.checks
    ? Object.entries(report.verification.checks)
    : [];
  const totalTokens = report?.usage
    ? Object.entries(report.usage).find(
        ([key]) => key.includes("total")
      )?.[1]
    : undefined;
  const activeModule = MODULES.find(
    (module) => module.id === integrationName
  )!;
  const connectorConfigured: Record<IntegrationName, boolean> = {
    "google-adk": Boolean(settings.adkNebiusKey.trim()),
    "waku-memory": Boolean(
      settings.wakuUrl.trim() && settings.wakuKey.trim()
    ),
    gomodel: Boolean(
      settings.goModelUrl.trim() && settings.goModelKey.trim()
    ),
    redis: Boolean(settings.redisUrl.trim()),
    milvus: Boolean(
      settings.milvusUri.trim() && settings.milvusToken.trim()
    ),
    "agent-autoloop": Boolean(
      settings.autoLoopUrl.trim() && settings.autoLoopKey.trim()
    )
  };

  return (
    <div className="app-frame">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">B</div>
          <div>
            <strong>BazAI</strong>
            <span>INTELLIGENCE PLATFORM</span>
          </div>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav className="main-nav" aria-label="Main navigation">
          <button
            className={activeSection === "workspace" ? "selected" : ""}
            onClick={() => setActiveSection("workspace")}
          >
            <span className="nav-icon">⌘</span> Agent workspace
          </button>
          <button
            className={activeSection === "runs" ? "selected" : ""}
            onClick={() => setActiveSection("runs")}
          >
            <span className="nav-icon">◷</span> Run overview
          </button>
          <button
            className={activeSection === "modules" ? "selected" : ""}
            onClick={() => setActiveSection("modules")}
          >
            <span className="nav-icon">▦</span> Modules
          </button>
          <button
            className={activeSection === "governance" ? "selected" : ""}
            onClick={() => setActiveSection("governance")}
          >
            <span className="nav-icon">◇</span> Governance
          </button>
          <button
            className={activeSection === "settings" ? "selected" : ""}
            onClick={() => setActiveSection("settings")}
          >
            <span className="nav-icon">⚙</span> Connection
          </button>
        </nav>
        <div className="sidebar-bottom">
          <div className="environment-card">
            <span className={`health-dot ${health}`} />
            <div>
              <strong>Control plane</strong>
              <span>{statusLabel(health)}</span>
            </div>
          </div>
          <div className="user-chip">
            <div className="avatar">BA</div>
            <div>
              <strong>{settings.agentId || "Agent"}</strong>
              <span>{settings.tenantId || "No tenant"}</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>BAZAI</span>
            <span className="crumb-slash">/</span>
            <strong>
              {activeSection === "workspace"
                ? "Agent workspace"
                : statusLabel(activeSection)}
            </strong>
          </div>
          <div className="topbar-meta">
            <span className="secure-label">
              <span>◆</span> GOVERNED SESSION
            </span>
            <span className="topbar-divider" />
            <span className={`health-inline ${health}`}>
              {health}
            </span>
          </div>
        </header>

        <div className="content-wrap">
          {activeSection === "modules" ? (
            <section className="modules-view">
              <p className="eyebrow">Integration showcase</p>
              <h1>Agent Paradise modules</h1>
              <p className="intro">
                A guided, runnable walkthrough for every connected
                capability. Select a module to present its role,
                setup flow, and live experience.
              </p>
              <div
                className="module-tabs"
                role="tablist"
                aria-label="Integration modules"
              >
                {MODULES.map((module) => (
                  <button
                    key={module.id}
                    className={
                      integrationName === module.id
                        ? "module-tab selected"
                        : "module-tab"
                    }
                    role="tab"
                    aria-selected={integrationName === module.id}
                    onClick={() => {
                      setIntegrationName(module.id);
                      setIntegrationTask(module.demoTask);
                      setIntegrationError("");
                      setIntegrationOutput("");
                    }}
                  >
                    {module.title}
                  </button>
                ))}
              </div>
              <div className="module-showcase">
                <div className="module-main">
                  <div className="module-heading">
                    <div>
                      <p className="eyebrow">{activeModule.category}</p>
                      <h2>{activeModule.title}</h2>
                    </div>
                    <span
                      className={
                        connectorConfigured[integrationName]
                          ? "module-status ready"
                          : "module-status"
                      }
                    >
                      {connectorConfigured[integrationName]
                        ? "CREDENTIALS READY"
                        : "SETUP REQUIRED"}
                    </span>
                  </div>
                  <p className="module-summary">
                    {activeModule.summary}
                  </p>
                  <div className="module-walkthrough">
                    <p className="eyebrow">Module walkthrough</p>
                    {activeModule.steps.map((step, index) => (
                      <div className="walkthrough-step" key={step}>
                        <span>{String(index + 1).padStart(2, "0")}</span>
                        <p>{step}</p>
                      </div>
                    ))}
                  </div>
                  <label className="module-task">
                    Live demo task
                    <textarea
                      value={integrationTask}
                      onChange={(event) =>
                        setIntegrationTask(event.target.value)
                      }
                      rows={3}
                    />
                  </label>
                  {integrationName === "milvus" && (
                    <label className="module-task">
                      Query vector (JSON array)
                      <input
                        value={integrationVector}
                        onChange={(event) =>
                          setIntegrationVector(event.target.value)
                        }
                        placeholder="[0.1, 0.2, ...] matching the collection dimension"
                      />
                    </label>
                  )}
                  <div className="module-actions">
                    <button
                      className="validate-button"
                      onClick={() => setActiveSection("settings")}
                    >
                      Configure connector
                    </button>
                    <button
                      className="primary-button"
                      disabled={
                        integrationBusy ||
                        !connectorConfigured[integrationName]
                      }
                      onClick={() =>
                        void runIntegrationScenario()
                      }
                    >
                      {integrationBusy
                        ? "Running module…"
                        : "Run live walkthrough"}
                    </button>
                  </div>
                  {!connectorConfigured[integrationName] && (
                    <p className="module-note">
                      Add this module’s connection details in
                      Connection before running the live walkthrough.
                    </p>
                  )}
                  {integrationError && (
                    <div className="error-banner" role="alert">
                      {integrationError}
                    </div>
                  )}
                  {integrationOutput && (
                    <pre className="connector-output">
                      {integrationOutput}
                    </pre>
                  )}
                </div>
                <aside className="module-rail">
                  <p className="eyebrow">Presentation flow</p>
                  <div className="rail-item active">
                    <span>01</span>
                    <div>
                      <strong>What it does</strong>
                      <small>Capability and role</small>
                    </div>
                  </div>
                  <div className="rail-item">
                    <span>02</span>
                    <div>
                      <strong>Connect securely</strong>
                      <small>Credentials remain transient</small>
                    </div>
                  </div>
                  <div className="rail-item">
                    <span>03</span>
                    <div>
                      <strong>Run the experience</strong>
                      <small>Real connector execution</small>
                    </div>
                  </div>
                  <div className="rail-callout">
                    <strong>Demo-ready</strong>
                    <p>
                      Each tab is a self-contained walkthrough with
                      credential status and live results.
                    </p>
                  </div>
                </aside>
              </div>
            </section>
          ) : activeSection === "settings" ? (
            <section className="settings-view">
              <p className="eyebrow">Workspace setup</p>
              <h1>Connect your agent identity</h1>
              <p className="intro">
                Provider credentials are validated by the control plane
                and held only in this page's memory. They are never
                written to browser storage. Use HTTPS in production.
              </p>
              <div className="settings-card">
                <label>
                  Tenant ID
                  <input
                    value={settings.tenantId}
                    onChange={(event) =>
                      updateSettings({
                        ...settings,
                        tenantId: event.target.value
                      })
                    }
                    autoComplete="organization"
                  />
                </label>
                <label>
                  Agent ID
                  <input
                    value={settings.agentId}
                    onChange={(event) =>
                      updateSettings({
                        ...settings,
                        agentId: event.target.value
                      })
                    }
                    autoComplete="username"
                  />
                </label>
                <label>
                  Control-plane API key
                  <input
                    type="password"
                    value={settings.apiKey}
                    onChange={(event) =>
                      updateSettings({
                        ...settings,
                        apiKey: event.target.value
                      })
                    }
                    autoComplete="off"
                    placeholder="Optional when server auth is disabled"
                  />
                  <small>
                    Held in page memory only; never saved in browser
                    storage.
                  </small>
                </label>
                <label>
                  OpenAI API key
                  <input
                    type="password"
                    value={settings.openaiKey}
                    onChange={(event) =>
                      updateProviderCredential(
                        "openai",
                        event.target.value
                      )
                    }
                    autoComplete="new-password"
                    placeholder="sk-..."
                  />
                </label>
                <ProviderStatus
                  name="OpenAI"
                  check={providerChecks.openai}
                />
                <label>
                  Nebius API key
                  <input
                    type="password"
                    value={settings.nebiusKey}
                    onChange={(event) =>
                      updateProviderCredential(
                        "nebius",
                        event.target.value
                      )
                    }
                    autoComplete="new-password"
                    placeholder="Nebius API key"
                  />
                </label>
                <ProviderStatus
                  name="Nebius"
                  check={providerChecks.nebius}
                />
                <button
                  className="validate-button"
                  disabled={providerValidating}
                  onClick={() =>
                    void validateProviderCredentials()
                  }
                >
                  {providerValidating
                    ? "Validating provider keys…"
                    : "Validate provider keys"}
                </button>
                {providerValidationError && (
                  <div className="error-banner" role="alert">
                    {providerValidationError}
                  </div>
                )}
                <h2>Integration connectors</h2>
                <p className="muted">
                  Connector credentials stay in this page’s memory
                  and are sent only with each HTTPS request.
                </p>
                <label>
                  Connector
                  <select
                    value={integrationName}
                    onChange={(event) =>
                      setIntegrationName(
                        event.target.value as IntegrationName
                      )
                    }
                  >
                    <option value="google-adk">Google ADK 2.16</option>
                    <option value="waku-memory">Waku Memory</option>
                    <option value="gomodel">GoModel gateway</option>
                    <option value="redis">Redis session state</option>
                    <option value="milvus">Milvus vector memory</option>
                    <option value="agent-autoloop">
                      Agent Autoloop
                    </option>
                  </select>
                </label>
                {integrationName === "google-adk" && (
                  <label>
                    Nebius API key for Google ADK
                    <input
                      type="password"
                      value={settings.adkNebiusKey}
                      onChange={(event) =>
                        updateSettings({
                          ...settings,
                          adkNebiusKey: event.target.value
                        })
                      }
                      autoComplete="new-password"
                      placeholder="Nebius API key"
                    />
                    <small>
                      Separate from the model provider key; held in
                      page memory and sent only with this connector.
                    </small>
                  </label>
                )}
                {integrationName === "waku-memory" && (
                  <>
                    <label>
                      Waku MCP URL
                      <input
                        value={settings.wakuUrl}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            wakuUrl: event.target.value
                          })
                        }
                        placeholder="https://..."
                      />
                    </label>
                    <label>
                      Waku API key
                      <input
                        type="password"
                        value={settings.wakuKey}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            wakuKey: event.target.value
                          })
                        }
                        autoComplete="new-password"
                      />
                    </label>
                  </>
                )}
                {integrationName === "gomodel" && (
                  <>
                    <label>
                      GoModel gateway URL
                      <input
                        value={settings.goModelUrl}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            goModelUrl: event.target.value
                          })
                        }
                        placeholder="https://..."
                      />
                    </label>
                    <label>
                      GoModel API key
                      <input
                        type="password"
                        value={settings.goModelKey}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            goModelKey: event.target.value
                          })
                        }
                        autoComplete="new-password"
                      />
                    </label>
                  </>
                )}
                {integrationName === "redis" && (
                  <label>
                    Redis connection URL
                    <input
                      type="password"
                      value={settings.redisUrl}
                      onChange={(event) =>
                        updateSettings({
                          ...settings,
                          redisUrl: event.target.value
                        })
                      }
                      autoComplete="new-password"
                      placeholder="rediss://..."
                    />
                  </label>
                )}
                {integrationName === "milvus" && (
                  <>
                    <label>
                      Milvus URI
                      <input
                        value={settings.milvusUri}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            milvusUri: event.target.value
                          })
                        }
                        placeholder="https://..."
                      />
                    </label>
                    <label>
                      Milvus token
                      <input
                        type="password"
                        value={settings.milvusToken}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            milvusToken: event.target.value
                          })
                        }
                        autoComplete="new-password"
                      />
                    </label>
                    <label>
                      Query vector (JSON array)
                      <input
                        value={integrationVector}
                        onChange={(event) =>
                          setIntegrationVector(event.target.value)
                        }
                        placeholder="[0.1, 0.2, ...]"
                      />
                    </label>
                  </>
                )}
                {integrationName === "agent-autoloop" && (
                  <>
                    <label>
                      Agent Autoloop URL
                      <input
                        value={settings.autoLoopUrl}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            autoLoopUrl: event.target.value
                          })
                        }
                        placeholder="http://127.0.0.1:..."
                      />
                    </label>
                    <label>
                      Agent Autoloop API key
                      <input
                        type="password"
                        value={settings.autoLoopKey}
                        onChange={(event) =>
                          updateSettings({
                            ...settings,
                            autoLoopKey: event.target.value
                          })
                        }
                        autoComplete="new-password"
                      />
                    </label>
                  </>
                )}
                <label>
                  Connector task / query
                  <input
                    value={integrationTask}
                    onChange={(event) =>
                      setIntegrationTask(event.target.value)
                    }
                    placeholder="Enter a safe test query or task"
                  />
                </label>
                <button
                  className="validate-button"
                  disabled={integrationBusy}
                  onClick={() => void runIntegrationScenario()}
                >
                  {integrationBusy
                    ? "Running connector…"
                    : "Run connector"}
                </button>
                {integrationError && (
                  <div className="error-banner" role="alert">
                    {integrationError}
                  </div>
                )}
                {integrationOutput && (
                  <pre className="connector-output">
                    {integrationOutput}
                  </pre>
                )}
              </div>
            </section>
          ) : activeSection === "governance" ? (
            <section className="settings-view">
              <p className="eyebrow">Policy layer</p>
              <h1>Governance, made visible</h1>
              <p className="intro">
                Every run passes through identity, classification,
                provider routing, tool permissions, and deterministic
                verification before results are reported.
              </p>
              <div className="tier-grid">
                {[
                  ["T0", "Public", "Nebius or approved hosted route"],
                  ["T1", "Internal", "Approved enterprise route"],
                  ["T2", "Confidential", "Restricted enterprise route"],
                  ["T3", "Restricted", "Private route only"]
                ].map(([tier, title, description]) => (
                  <div className="tier-card" key={tier}>
                    <span className={`tier-tag ${tier.toLowerCase()}`}>
                      {tier}
                    </span>
                    <strong>{title}</strong>
                    <small>{description}</small>
                  </div>
                ))}
              </div>
            </section>
          ) : activeSection === "runs" ? (
            <section className="settings-view">
              <p className="eyebrow">Execution evidence</p>
              <h1>Latest run</h1>
              <p className="intro">
                Results are kept in this browser session. Persistent
                run history is not enabled in the current development
                store.
              </p>
              {report ? (
                <RunReport
                  report={report}
                  reportItems={reportItems}
                  totalTokens={totalTokens}
                />
              ) : (
                <div className="empty-state">
                  Run a task to see its route, usage, approval, and
                  verification evidence here.
                </div>
              )}
            </section>
          ) : (
            <>
              <section className="hero">
                <div>
                  <p className="eyebrow">CONTROL PLANE · AGENT RUNTIME</p>
                  <h1>Put your agents to work.</h1>
                  <p className="intro">
                    Bring a task. BazAI governs context, model access,
                    and verification from start to finish.
                  </p>
                </div>
                <div className="hero-badge">
                  <span className="pulse-ring" />
                  <span>POLICY ENFORCED</span>
                </div>
              </section>

              <section className="workspace-grid">
                <div className="primary-column">
                  <div className="panel a2ui-panel">
                    <div className="panel-kicker">
                      <span className="step-number">01</span>
                      <span>DEFINE YOUR RUN</span>
                    </div>
                    <div className="a2ui-form">
                      {surfaces.map((surface) => (
                        <A2uiSurface
                          key={surface.id}
                          surface={surface}
                        />
                      ))}
                    </div>
                    <div className="provider-picker">
                      <label htmlFor="model-provider">
                        Provider for public tasks
                      </label>
                      <select
                        id="model-provider"
                        value={selectedProvider}
                        onChange={(event) => {
                          const value = event.target.value;
                          if (value === "openai" || value === "nebius") {
                            selectProvider(value);
                          }
                        }}
                      >
                        <option value="openai">OpenAI (primary)</option>
                        <option value="nebius">
                          Nebius (secondary)
                        </option>
                      </select>
                      <small>
                        Nebius is used as a fallback if the OpenAI
                        public route fails. Higher-sensitivity tasks
                        remain on an approved enterprise route.
                      </small>
                      <ProviderStatus
                        name={
                          selectedProvider === "openai"
                            ? "OpenAI"
                            : "Nebius"
                        }
                        check={providerChecks[selectedProvider]}
                      />
                    </div>
                    {busy && (
                      <div className="running-state" role="status">
                        <span className="spinner" />
                        <div>
                          <strong>Agent run in progress</strong>
                          <span>
                            Applying context, route, and verification
                            policies…
                          </span>
                        </div>
                      </div>
                    )}
                    {apiError && (
                      <div className="error-banner" role="alert">
                        {apiError}
                      </div>
                    )}
                  </div>

                  {report && (
                    <RunReport
                      report={report}
                      reportItems={reportItems}
                      totalTokens={totalTokens}
                    />
                  )}
                </div>

                <aside className="right-rail">
                  <div className="panel identity-panel">
                    <div className="panel-heading">
                      <div>
                        <span className="eyebrow">IDENTITY</span>
                        <h2>Run scope</h2>
                      </div>
                      <span className="shield-icon">◆</span>
                    </div>
                    <div className="identity-row">
                      <span>Tenant</span>
                      <strong>{settings.tenantId || "Not set"}</strong>
                    </div>
                    <div className="identity-row">
                      <span>Agent</span>
                      <strong>{settings.agentId || "Not set"}</strong>
                    </div>
                    <button
                      className="text-button"
                      onClick={() => setActiveSection("settings")}
                    >
                      Configure identity <span>→</span>
                    </button>
                  </div>

                  <div className="panel route-panel">
                    <div className="panel-heading">
                      <div>
                        <span className="eyebrow">MODEL ROUTING</span>
                        <h2>Provider policy</h2>
                      </div>
                      <span className="route-icon">⌁</span>
                    </div>
                    <div className="provider-item">
                      <span className="provider-led primary" />
                      <div>
                        <strong>OpenAI</strong>
                        <span>Default public T0 route</span>
                      </div>
                    </div>
                    <div className="provider-item">
                      <span className="provider-led secondary" />
                      <div>
                        <strong>Nebius · GLM-5.4</strong>
                        <span>Secondary public T0 fallback</span>
                      </div>
                    </div>
                    <div className="provider-item">
                      <span className="provider-led enterprise" />
                      <div>
                        <strong>Enterprise gateway</strong>
                        <span>Required for T1-T3 routes</span>
                      </div>
                    </div>
                    <div className="policy-note">
                      <span>i</span>
                      Restricted context never falls back to public
                      providers.
                    </div>
                  </div>

                  <div className="panel checklist-panel">
                    <span className="eyebrow">TRUST PIPELINE</span>
                    <h2>Every run is checked</h2>
                    <ul>
                      <li><span>✓</span> Tenant and agent scope</li>
                      <li><span>✓</span> Context classification</li>
                      <li><span>✓</span> Approved model route</li>
                      <li><span>✓</span> Tool permission checks</li>
                      <li><span>✓</span> Evidence-based verification</li>
                    </ul>
                  </div>
                </aside>
              </section>
            </>
          )}
        </div>
      </main>
    </div>
  );
}

function RunReport({
  report,
  reportItems,
  totalTokens
}: {
  report: AgentReport;
  reportItems: [string, boolean][];
  totalTokens?: number;
}) {
  return (
    <section className="panel report-panel" aria-live="polite">
      <div className="report-header">
        <div>
          <p className="eyebrow">EXECUTION REPORT</p>
          <h2>
            {report.verification?.verified
              ? "Verified completion"
              : "Run needs attention"}
          </h2>
        </div>
        <span
          className={`result-pill ${
            report.verification?.verified ? "good" : "warning"
          }`}
        >
          {report.verification?.verified ? "VERIFIED" : "REVIEW"}
        </span>
      </div>

      {report.output && (
        <div className="answer-block">
          <span className="eyebrow">AGENT RESPONSE</span>
          <p>{report.output}</p>
        </div>
      )}
      {report.error && (
        <div className="error-banner" role="alert">
          {report.error}
        </div>
      )}

      <div className="metrics-grid">
        <Metric
          label="Classification"
          value={report.classification ?? "—"}
        />
        <Metric
          label="Provider"
          value={report.route?.provider ?? "—"}
        />
        <Metric
          label="Model"
          value={report.model ?? "—"}
        />
        <Metric
          label="Approval"
          value={statusLabel(report.approval_status)}
        />
        <Metric
          label="Tokens"
          value={totalTokens?.toLocaleString() ?? "Not reported"}
        />
        <Metric
          label="Latency"
          value={
            typeof report.latency_ms === "number"
              ? `${Math.round(report.latency_ms)} ms`
              : "Not reported"
          }
        />
        <Metric
          label="Cost"
          value={
            typeof report.cost_usd === "number"
              ? `$${report.cost_usd.toFixed(5)}`
              : "Not reported"
          }
        />
        <Metric
          label="Decision provider"
          value={report.decision?.provider ?? "—"}
        />
      </div>

      {report.decision && (
        <div className="decision-evidence">
          <div>
            <span className="eyebrow">DECISION SIGNAL</span>
            <strong>
              {report.decision.label ?? "Unavailable"}
            </strong>
          </div>
          <div>
            <span>Probability</span>
            <strong>
              {typeof report.decision.noul === "number"
                ? `${(report.decision.noul * 100).toFixed(1)}%`
                : "—"}
            </strong>
          </div>
          <div>
            <span>Confidence</span>
            <strong>
              {typeof report.decision.confidence === "number"
                ? `${(report.decision.confidence * 100).toFixed(1)}%`
                : report.decision.error ?? "—"}
            </strong>
          </div>
        </div>
      )}

      <div className="verification-list">
        <span className="eyebrow">VERIFICATION CHECKS</span>
        {reportItems.length > 0 ? (
          reportItems.map(([name, passed]) => (
            <div className="verification-row" key={name}>
              <span className={passed ? "check-ok" : "check-fail"}>
                {passed ? "✓" : "×"}
              </span>
              <span>{name.replaceAll("_", " ")}</span>
              <strong>{passed ? "PASS" : "REVIEW"}</strong>
            </div>
          ))
        ) : (
          <p className="muted">No verification checks were reported.</p>
        )}
      </div>
    </section>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong title={value}>{value}</strong>
    </div>
  );
}

function ProviderStatus({
  name,
  check
}: {
  name: string;
  check?: ProviderCheck;
}) {
  return (
    <div
      className={`provider-status ${
        check?.valid ? "valid" : check ? "invalid" : ""
      }`}
      role="status"
    >
      <span>{name}</span>
      <strong>
        {check?.message ?? "Not validated"}
      </strong>
    </div>
  );
}

async function handleAction(
  processor: MessageProcessor<ReactCatalogComponent>,
  action: ActionPayload,
  settings: Settings,
  provider: Provider,
  providerChecks: ProviderChecks,
  setReport: (report: AgentReport | null) => void,
  setBusy: (busy: boolean) => void,
  setApiError: (message: string) => void
) {
  if (action.name !== "run_agent_task") return;
  const values = action.context as Record<string, unknown>;
  const task = String(values.task ?? "").trim();
  const modelRole =
    String(values.model_role ?? "fast").toLowerCase() === "reasoning"
      ? "reasoning"
      : "fast";
  const decisionQuestion = String(
    values.decision_question ?? ""
  ).trim();
  const decisionInput = String(values.decision_input ?? "").trim();
  const surfaceId = action.surfaceId;

  if (!settings.tenantId.trim() || !settings.agentId.trim()) {
    setApiError("Set a tenant ID and agent ID in Connection settings.");
    return;
  }
  if (!task) {
    setApiError("Enter a task before starting the agent.");
    return;
  }
  if (!providerChecks[provider]?.valid) {
    setApiError(
      `Validate the ${provider === "openai" ? "OpenAI" : "Nebius"} key before running the agent.`
    );
    return;
  }

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "X-Tenant-ID": settings.tenantId.trim(),
    "X-Agent-ID": settings.agentId.trim()
  };
  if (settings.apiKey) {
    headers.Authorization = `Bearer ${settings.apiKey}`;
  }

  setBusy(true);
  setApiError("");
  setReport(null);
  processor.processMessages([
    updateMessage(surfaceId, "/status", "Registering agent…"),
    updateMessage(surfaceId, "/error", "")
  ]);

  try {
    const registration = await fetch("/v1/agents/register", {
      method: "POST",
      headers,
      body: JSON.stringify({
        agent_id: settings.agentId.trim(),
        role: "enterprise-agent",
        allowed_tools: ["read_enterprise_policy"]
      })
    });
    if (!registration.ok) {
      throw await responseError(registration);
    }

    processor.processMessages([
      updateMessage(surfaceId, "/status", "Running governed workflow…")
    ]);
    const body: Record<string, unknown> = {
      task,
      model_role: modelRole,
      context_items: []
    };
    if (decisionQuestion) {
      body.decision_request = {
        input: decisionInput || task,
        instructions: decisionQuestion
      };
    }

    const response = await fetch("/v1/workflows/langgraph/run", {
      method: "POST",
      headers: {
        ...headers,
        "X-Model-Provider": provider,
        ...(provider === "openai" && settings.openaiKey.trim()
          ? {
              "X-OpenAI-Api-Key": settings.openaiKey.trim()
            }
          : {}),
        ...(provider === "nebius" && settings.nebiusKey.trim()
          ? {
              "X-Nebius-Api-Key": settings.nebiusKey.trim()
            }
          : {}),
        ...(provider === "openai" &&
        providerChecks.nebius?.valid &&
        settings.nebiusKey.trim()
          ? {
              "X-Nebius-Api-Key": settings.nebiusKey.trim()
            }
          : {})
      },
      body: JSON.stringify(body)
    });
    if (!response.ok) {
      throw await responseError(response);
    }

    const result = (await response.json()) as RunResponse;
    const report = (result.report ?? result) as AgentReport;
    setReport(report);
    processor.processMessages([
      updateMessage(surfaceId, "/status", "Run complete"),
      updateMessage(surfaceId, "/error", "")
    ]);
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : "The BazAI request failed.";
    setApiError(message);
    processor.processMessages([
      updateMessage(surfaceId, "/status", "Run failed"),
      updateMessage(surfaceId, "/error", message)
    ]);
  } finally {
    setBusy(false);
  }
}

async function responseError(response: Response) {
  let detail = `Request failed (${response.status}).`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    // Keep a useful status message when the server returns no JSON.
  }
  return new Error(detail);
}
