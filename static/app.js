const state = {
  token: "",
  catalog: [],
  status: { status: "idle" },
  family: "All",
  query: "",
  modelPort: 8000,
  expandedModels: new Set(),
  collapsedActiveModels: new Set(),
  activeModelId: null,
  selectedProfiles: {},
  profileOptions: {},
  profileVision: {},
  profileMtp: {},
  profileGeneration: {},
  performanceDefaults: {},
  performanceOptions: {},
  performanceExpanded: new Set(),
  cacheTypes: [],
  services: {},
  servicesEnabled: true,
  vaneEnabled: true,
  hasCustomServices: false,
  resources: {},
  localFilePicker: false,
  serverBuilds: [],
};

const el = (id) => document.getElementById(id);
const SERVER_STATUS_ICON = '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="3.5" y="4" width="17" height="6" rx="2" stroke="currentColor" stroke-width="1.8"/><rect x="3.5" y="14" width="17" height="6" rx="2" stroke="currentColor" stroke-width="1.8"/><circle cx="7" cy="7" r="1" fill="currentColor"/><circle cx="7" cy="17" r="1" fill="currentColor"/><path d="M11 7h6M11 17h6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>';
let toastTimer;
let currentPresetDraft = null;
let currentRemoveModel = null;
let currentGroupModel = null;
let currentPresetMatch = null; // the chosen preset source ({kind, profiles}) used for field guidance, or null
let currentPresetMatchKey = "";
let presetMatchResult = null; // {match, possible, cards} from /api/preset-library/match
let presetChoices = [];
let selectedPresetChoiceKey = "none";
let addModelIdentityAutofill = {name: "", family: ""};
let addModelBuildAutofill = "default";
let addModelMtpAutofill = false;
let currentGuideTab = "advisor";
// Quant types only PrismML's llama.cpp fork can load (stock llama.cpp rejects them).
const PRISM_ONLY_QUANT = /(?:^|[-_.])(?:PTQ1_0|PQ2_0)(?:[-_.]|\.gguf$|$)/i;
const PRISM_ONLY_FILE = /(?:^|[^a-z0-9])(?:PTQ1_0|PQ2_0)(?![a-z0-9])/i;   // a card's quant label, e.g. "PTQ1_0 (ternary)"

function serverBuildLabel(buildId) {
  const build = state.serverBuilds.find((item) => item.id === buildId);
  return build ? build.label : buildId;
}

function fillServerBuildSelect(select, selectedId) {
  const builds = state.serverBuilds.length ? state.serverBuilds : [{id: "default", label: "Default (Settings)", available: true}];
  select.replaceChildren(...builds.map((build) => {
    const option = document.createElement("option");
    option.value = build.id;
    option.textContent = build.available ? build.label : `${build.label} (missing)`;
    if (build.note) option.title = build.note;
    return option;
  }));
  select.value = builds.some((build) => build.id === selectedId) ? selectedId : "default";
}

// Builds with `only_files` in config.json (such as NVIDIA's Dory build) serve only the GGUFs whose file name matches.
function buildReservedFor(build, filename) {
  if (!build.only_files) return false;
  try {
    return new RegExp(build.only_files, "i").test(filename);
  } catch {
    return false; // a pattern only Python understands; the server still checks it
  }
}

function suggestServerBuild(path) {
  const select = el("add-model-build");
  const filename = path.split(/[\\/]/).pop() || "";
  const prism = state.serverBuilds.find((build) => build.id === "prismml");
  const reserved = state.serverBuilds.find((build) => buildReservedFor(build, filename));
  const suggestion = reserved ? reserved.id : prism && PRISM_ONLY_QUANT.test(filename) ? prism.id : "default";
  if (select.value === addModelBuildAutofill) {
    select.value = suggestion;
    addModelBuildAutofill = suggestion;
  }
}

async function changeModelBuild(model, buildId) {
  try {
    const result = await request("/api/models/build", {
      method: "POST",
      body: JSON.stringify({id: model.id, server_build: buildId}),
    });
    state.catalog = result.catalog;
    renderCatalog();
    toast(`${model.name} now launches with ${buildId === "strata" ? "the Strata engine" : serverBuildLabel(buildId)}`);
  } catch (error) {
    toast(error.message, true);
    renderCatalog();
  }
}

async function changeModelTray(model, visible, input) {
  input.disabled = true;
  try {
    const result = await request("/api/models/tray", {
      method: "POST",
      body: JSON.stringify({id: model.id, visible}),
    });
    state.catalog = result.catalog;
    renderCatalog();
    toast(visible ? `${model.name} now appears in the tray menu` : `${model.name} hidden from the tray menu`);
  } catch (error) {
    toast(error.message, true);
    renderCatalog();
  }
}

const OPTION_FIELDS = [
  { name: "context", label: "Context", integer: true, min: 512, max: 1010000, step: 1 },
  { name: "temperature", label: "Temperature", min: 0, max: 5, step: 0.01 },
  { name: "top_p", label: "Top P", min: 0, max: 1, step: 0.01 },
  { name: "top_k", label: "Top K", integer: true, min: 0, max: 1000, step: 1 },
  { name: "min_p", label: "Min P", min: 0, max: 1, step: 0.01 },
  { name: "presence_penalty", label: "Presence", min: -2, max: 2, step: 0.05 },
  { name: "repeat_penalty", label: "Repeat", min: 0, max: 5, step: 0.05 },
];

function toast(message, isError = false) {
  const node = el("toast");
  node.textContent = message;
  node.classList.toggle("error", isError);
  node.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove("show"), 3600);
}

async function request(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (options.body) headers["Content-Type"] = "application/json";
  if (state.token && options.method === "POST") headers["X-Launcher-Token"] = state.token;
  const response = await fetch(path, { ...options, headers, cache: "no-store" });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function updateHeroRowLayout() {
  const heroRow = document.querySelector(".hero-button-row");
  if (!heroRow) return;
  const visibleDirect = Array.from(heroRow.children).filter(
    (node) => !node.classList.contains("hidden") && !node.classList.contains("settings-cog") && !node.classList.contains("custom-services-host")
  ).length;
  const visibleCustom = el("custom-services-host")?.querySelectorAll(":scope > .service-launcher").length || 0;
  const totalCards = visibleDirect + visibleCustom;
  heroRow.classList.toggle("two-rows", totalCards > 4);
  if (totalCards > 4) {
    heroRow.classList.add("app-cards-3");
  }
}

function renderCustomServices() {
  const host = el("custom-services-host");
  if (!host) return;
  const customList = Object.values(state.services || {}).filter((svc) => svc && svc.custom);
  if (!customList.length) {
    if (host.innerHTML) host.innerHTML = "";
    updateHeroRowLayout();
    return;
  }
  const groups = new Map();
  for (const svc of customList) {
    const groupName = svc.group || svc.name;
    if (!groups.has(groupName)) groups.set(groupName, []);
    groups.get(groupName).push(svc);
  }
  const expandedIds = new Set(
    Array.from(host.querySelectorAll(".service-launcher.expanded")).map((node) => node.id)
  );
  const serviceLabel = (svc) => (svc?.live
    ? svc.managed
      ? "Connected · managed"
      : svc.control_note === "Status only"
        ? "Connected"
        : "Connected · external"
    : "Disconnected");

  host.innerHTML = Array.from(groups.entries()).map(([groupName, items], idx) => {
    const launcherId = `custom-service-launcher-${idx}`;
    const summaryId = `custom-service-summary-${idx}`;
    const primary = items[0];
    const anyLive = items.some((item) => item.live);
    const liveCount = items.filter((item) => item.live).length;
    const summaryState = items.length > 1
      ? anyLive ? `${liveCount}/${items.length} online` : "Disconnected"
      : serviceLabel(primary);
    const mainLinkHref = primary.open_url || "#";
    const mainTag = primary.open_url
      ? `<a class="service-main-link" href="${escapeHtml(mainLinkHref)}" target="_blank" rel="noreferrer" title="Open ${escapeHtml(groupName)}">`
      : `<div class="service-main-link">`;
    const mainClose = primary.open_url ? `</a>` : `</div>`;
    const isExpanded = expandedIds.has(launcherId);
    const rowsHtml = items.map((svc) => {
      const openBtn = svc.open_url
        ? `<a class="button service-open-link" href="${escapeHtml(svc.open_url)}" target="_blank" rel="noreferrer">Open</a>`
        : "";
      const hasControls = svc.control_note !== "Status only";
      const ctrlBtns = hasControls
        ? `<button class="button secondary service-action" type="button" data-service="${escapeHtml(svc.id)}" data-action="start">Start</button>
           <button class="button secondary service-action" type="button" data-service="${escapeHtml(svc.id)}" data-action="stop">Stop</button>
           <button class="button secondary service-action" type="button" data-service="${escapeHtml(svc.id)}" data-action="restart">Restart</button>`
        : "";
      return `
        <div class="service-control-row">
          <span class="connection-dot ${svc.live ? "online" : ""}"></span>
          <div class="service-control-copy">
            <strong>${escapeHtml(svc.row_label || svc.name)}</strong>
            <small id="custom-service-state-${escapeHtml(svc.id)}">${escapeHtml(serviceLabel(svc))}</small>
          </div>
          <div class="service-control-actions">
            ${openBtn}${ctrlBtns}
          </div>
        </div>
      `;
    }).join("");
    return `
      <div class="service-launcher${isExpanded ? " expanded" : ""}" id="${launcherId}">
        <div class="connection-card service-card service-split">
          ${mainTag}
            <span class="connection-dot ${anyLive ? "online" : ""}"></span>
            <span class="service-summary-copy">
              <small>${escapeHtml(groupName.toUpperCase())}</small>
              <strong>${escapeHtml(summaryState)}</strong>
            </span>
            <span class="service-caret" aria-hidden="true">⌄</span>
          ${mainClose}
          <button class="service-menu-toggle" id="${summaryId}" type="button" aria-expanded="${isExpanded ? "true" : "false"}" aria-label="Open ${escapeHtml(groupName)} controls" title="${escapeHtml(groupName)} controls">
            <span class="service-caret" aria-hidden="true">&#8964;</span>
          </button>
        </div>
        <div class="services-panel">${rowsHtml}</div>
      </div>
    `;
  }).join("");

  host.querySelectorAll(".service-menu-toggle").forEach((btn) => {
    const launcher = btn.closest(".service-launcher");
    btn.addEventListener("click", () => toggleServiceLauncher(launcher.id, btn.id));
  });
  host.querySelectorAll(".service-action").forEach((btn) => {
    btn.addEventListener("click", () => controlExternalService(btn));
  });
  updateHeroRowLayout();
}

function renderServices() {
  const openwebui = state.services.openwebui;
  const openterminal = state.services.openterminal;
  const librechat = state.services.librechat;
  const setServiceState = (dotId, labelId, service) => {
    const live = Boolean(service?.live);
    el(dotId).classList.toggle("online", live);
    el(labelId).textContent = live
      ? service?.managed
        ? "Connected · managed"
        : service?.control_note === "Status only"
          ? "Connected"
          : "Connected · external"
      : "Disconnected";
  };
  setServiceState("openwebui-dot", "openwebui-state", openwebui);
  setServiceState("openwebui-detail-dot", "openwebui-detail-state", openwebui);
  setServiceState("openterminal-dot", "openterminal-state", openterminal);
  setServiceState("librechat-dot", "librechat-state", librechat);
  setServiceState("librechat-detail-dot", "librechat-detail-state", librechat);
  setServiceState("vane-dot", "vane-state", state.services.vane);
  if (openwebui?.open_url) el("openwebui-link").href = openwebui.open_url;
  if (openwebui?.open_url) el("openwebui-direct-link").href = openwebui.open_url;
  if (librechat?.open_url) el("librechat-link").href = librechat.open_url;
  if (librechat?.open_url) el("librechat-direct-link").href = librechat.open_url;
  if (state.services.vane?.open_url) el("vane-link").href = state.services.vane.open_url;
  renderCustomServices();
  document.querySelectorAll(".service-action").forEach((button) => {
    const service = state.services[button.dataset.service];
    const permission = `can_${button.dataset.action}`;
    button.disabled = !Boolean(service?.[permission]);
    button.title = service?.control_note || "";
  });
}

function formatMemory(mib) {
  if (!Number.isFinite(mib)) return "unavailable";
  return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GB` : `${Math.round(mib)} MB`;
}

function renderResources() {
  const vram = state.resources.vram;
  const ram = state.resources.ram;
  const updateMeter = (valueId, barId, trackId, resource) => {
    const percent = resource ? Math.max(0, Math.min(100, Number(resource.percent) || 0)) : 0;
    el(valueId).textContent = resource
      ? `${formatMemory(resource.used_mib)} / ${formatMemory(resource.total_mib)} · ${percent}%`
      : "Unavailable";
    el(barId).style.width = `${percent}%`;
    el(trackId).setAttribute("aria-valuenow", String(percent));
  };
  updateMeter("resource-vram", "resource-vram-bar", "resource-vram-track", vram);
  updateMeter("resource-ram", "resource-ram-bar", "resource-ram-track", ram);
}

async function refreshResources() {
  try {
    state.resources = await request("/api/resources");
  } catch (error) {
    state.resources = {};
  }
  renderResources();
}

async function refreshServices() {
  if (!state.servicesEnabled && !state.vaneEnabled && !state.hasCustomServices) return;
  try {
    state.services = await request("/api/services");
  } catch (error) {
    state.services = {};
  }
  renderServices();
}

async function controlExternalService(button) {
  const serviceId = button.dataset.service;
  const action = button.dataset.action;
  document.querySelectorAll(".service-action").forEach((item) => { item.disabled = true; });
  const labelId = {
    openwebui: "openwebui-detail-state",
    openterminal: "openterminal-state",
    librechat: "librechat-detail-state",
  }[serviceId] || `custom-service-state-${serviceId}`;
  const progress = { start: "Starting…", stop: "Stopping…", restart: "Restarting…" };
  if (el(labelId)) el(labelId).textContent = progress[action] || "Working…";
  try {
    const result = await request(`/api/services/${serviceId}/${action}`, { method: "POST", body: "{}" });
    state.services[serviceId] = result;
    renderServices();
    toast(`${result.name} ${action} complete`);
    setTimeout(refreshServices, 1200);
    setTimeout(refreshServices, 4000);
  } catch (error) {
    toast(error.message, true);
    await refreshServices();
  }
}

function familyFor(item) {
  return item.family || "Other";
}

function modelMarkForFamily(family) {
  const value = String(family || "").trim();
  if (/qwen|agentcpm/i.test(value)) return "Q";
  const match = value.match(/[a-z0-9]/i);
  return match ? match[0].toUpperCase() : "M";
}

function modeIcon(mode) {
  if (mode.includes("Image")) return "◈";
  if (mode.includes("Coding")) return "</>";
  if (mode.includes("Reasoning")) return "R";
  if (mode.includes("Thinking")) return "T";
  if (mode.includes("Instruct")) return "I";
  return "Q";
}

function presetOptions(profile, reset = false) {
  if (reset || !state.profileOptions[profile.id]) {
    state.profileOptions[profile.id] = Object.fromEntries(
      OPTION_FIELDS.map(({ name }) => [name, String(profile.recommended[name])]),
    );
  }
  return state.profileOptions[profile.id];
}

function visionFor(profile, reset = false) {
  if (reset || !(profile.id in state.profileVision)) {
    state.profileVision[profile.id] = Boolean(profile.vision);
  }
  return state.profileVision[profile.id];
}

function mtpFor(profile, reset = false) {
  if (reset || !(profile.id in state.profileMtp)) {
    state.profileMtp[profile.id] = Boolean(profile.mtp);
  }
  return state.profileMtp[profile.id];
}

function optionsDifferFromPreset(profile) {
  const values = presetOptions(profile);
  return generationDiffersFromPreset(profile)
    || visionFor(profile) !== Boolean(profile.vision)
    || (Boolean(profile.mtp_supported) && mtpFor(profile) !== Boolean(profile.mtp))
    || OPTION_FIELDS.some(({ name }) => Number(values[name]) !== Number(profile.recommended[name]));
}

function parsedOptions(profile, controls) {
  const values = presetOptions(profile);
  const options = { vision: visionFor(profile) };
  if (profile.mtp_supported) options.mtp = mtpFor(profile);
  for (const field of OPTION_FIELDS) {
    const input = controls.querySelector(`[name="${field.name}"]`);
    if (!input.reportValidity()) return null;
    const raw = values[field.name].trim();
    if (!raw) {
      toast(`${field.label} is required`, true);
      input.focus();
      return null;
    }
    options[field.name] = field.integer ? Number.parseInt(raw, 10) : Number.parseFloat(raw);
  }
  return options;
}

function generationFor(profile, reset = false) {
  if (reset || !state.profileGeneration[profile.id]) {
    state.profileGeneration[profile.id] = Object.fromEntries(
      Object.entries(profile.generation).map(([name, value]) => [name, String(value)]),
    );
  }
  return state.profileGeneration[profile.id];
}

function generationDiffersFromPreset(profile) {
  const values = generationFor(profile);
  return Object.entries(profile.generation).some(([name, value]) => values[name] !== String(value));
}

function parsedGeneration(profile, controls) {
  const values = generationFor(profile);
  const options = {};
  for (const name of ["n_predict", "reasoning_budget"]) {
    const input = controls.querySelector(`[name="${name}"]`);
    if (!input.reportValidity()) return null;
    options[name] = Number.parseInt(values[name], 10);
  }
  options.reasoning = values.reasoning;
  options.reasoning_preserve = values.reasoning_preserve;
  return options;
}

function performancePreset(profile) {
  return { ...state.performanceDefaults, ...(profile.performance || {}) };
}

function performanceFor(profile, reset = false) {
  if (reset || !state.performanceOptions[profile.id]) {
    state.performanceOptions[profile.id] = Object.fromEntries(
      Object.entries(performancePreset(profile)).map(([name, value]) => [name, String(value)]),
    );
  }
  return state.performanceOptions[profile.id];
}

function performanceDiffersFromPreset(profile) {
  const values = performanceFor(profile);
  return Object.entries(performancePreset(profile)).some(([name, value]) => values[name] !== String(value));
}

function parsedPerformance(profile, controls) {
  const values = performanceFor(profile);
  const integerFields = new Set(["batch_size", "ubatch_size", "parallel", "fit_target"]);
  const options = {};
  for (const [name, rawValue] of Object.entries(values)) {
    const input = controls.querySelector(`[name="${name}"]`);
    if (input && !input.reportValidity()) return null;
    const value = rawValue.trim();
    if (!value) {
      toast(`${name.replaceAll("_", " ")} is required`, true);
      input?.focus();
      return null;
    }
    if (integerFields.has(name)) options[name] = Number.parseInt(value, 10);
    else if (name === "gpu_layers") options[name] = value === "auto" ? "auto" : Number.parseInt(value, 10);
    else options[name] = value;
  }
  if (options.ubatch_size > options.batch_size) {
    toast("Ubatch cannot be greater than batch", true);
    controls.querySelector('[name="ubatch_size"]')?.focus();
    return null;
  }
  return options;
}

function renderFilters() {
  const families = ["All", ...new Set(state.catalog.map(familyFor))];
  el("filters").replaceChildren(...families.map((family) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `filter-button${state.family === family ? " active" : ""}`;
    button.textContent = family;
    button.addEventListener("click", () => {
      state.family = family;
      renderFilters();
      renderCatalog();
    });
    return button;
  }));
}

function modelsFromCatalog() {
  const models = new Map();
  state.catalog.forEach((profile) => {
    if (!models.has(profile.model_id)) {
      models.set(profile.model_id, {
        id: profile.model_id,
        name: profile.group,
        family: familyFor(profile),
        quant: profile.quant,
        projector: profile.projector,
        ple: profile.ple,
        source: profile.source,
        serverBuild: profile.server_build || "default",
        hasStrata: false,
        engine: profile.model_engine || "llama.cpp",
        strataAvailable: Boolean(profile.strata_available),
        trayVisible: profile.tray_visible !== false,
        file: profile.model_file || "",
        settingsNote: profile.settings_note || "",
        profiles: [],
      });
    }
    models.get(profile.model_id).profiles.push(profile);
    if (profile.engine === "strata") models.get(profile.model_id).hasStrata = true;
  });
  return [...models.values()];
}

function modelMatches(model) {
  if (state.family !== "All" && model.family !== state.family) return false;
  const profileText = model.profiles.map((profile) => `${profile.name} ${profile.mode}`).join(" ");
  const haystack = `${model.name} ${model.family} ${model.quant} ${profileText}`.toLowerCase();
  return haystack.includes(state.query.toLowerCase());
}

function renderCatalog() {
  const activeModelId = state.status.status === "running" ? (state.status.model_id || null) : null;
  if (activeModelId !== state.activeModelId) {
    if (activeModelId) state.collapsedActiveModels.delete(activeModelId);
    state.activeModelId = activeModelId;
  }
  const visible = modelsFromCatalog().filter(modelMatches);
  const root = el("catalog");
  if (!visible.length) {
    if (!state.catalog.length) {
      root.innerHTML = `
        <div class="empty-card">
          <p>No models registered yet. Use the Easy Setup Wizard to pick a recommended model or import existing GGUF / Strata models.</p>
          <div class="empty-actions">
            <button class="button" type="button" id="empty-wizard-button">Easy Setup Wizard</button>
            <button class="button secondary" type="button" id="empty-guide-button">Setup &amp; Quant Guide</button>
            <button class="button secondary" type="button" id="empty-add-button">+ Add a model</button>
          </div>
        </div>`;
      root.querySelector("#empty-wizard-button")?.addEventListener("click", openEasyWizard);
      root.querySelector("#empty-guide-button")?.addEventListener("click", openSetupGuide);
      root.querySelector("#empty-add-button")?.addEventListener("click", openAddModel);
    } else {
      root.innerHTML = '<div class="empty-card">No model matches that filter.</div>';
    }
    return;
  }

  const families = new Map();
  visible.forEach((model) => {
    if (!families.has(model.family)) families.set(model.family, []);
    families.get(model.family).push(model);
  });

  root.replaceChildren(...[...families.entries()].map(([family, models]) => {
    const section = document.createElement("section");
    const heading = document.createElement("div");
    heading.className = "group-heading";
    heading.innerHTML = `<h3>${escapeHtml(family)}</h3><span>${models.length} ${models.length === 1 ? "model" : "models"}</span>`;
    const grid = document.createElement("div");
    grid.className = "model-grid";
    models.forEach((model) => grid.appendChild(modelCard(model)));
    section.append(heading, grid);
    return section;
  }));
}

function modelCard(model) {
  const running = state.status.status === "running";
  const activeProfile = running ? model.profiles.find((profile) => profile.id === state.status.id) : null;
  const active = Boolean(activeProfile);
  // Show the profiles of the engine chosen in the card's build menu (the running profile's engine while it runs).
  const viewEngine = activeProfile ? (activeProfile.engine || "llama.cpp") : model.engine;
  const engineProfiles = model.profiles.filter((profile) => (profile.engine || "llama.cpp") === viewEngine);
  const shownProfiles = engineProfiles.length ? engineProfiles : model.profiles;
  const selectedId = activeProfile?.id || state.selectedProfiles[model.id] || shownProfiles[0].id;
  const selected = shownProfiles.find((profile) => profile.id === selectedId) || shownProfiles[0];
  state.selectedProfiles[model.id] = selected.id;
  if (active) state.expandedModels.delete(model.id);
  const expanded = active ? !state.collapsedActiveModels.has(model.id) : state.expandedModels.has(model.id);
  const card = document.createElement("article");
  card.className = `model-card model-summary-card${expanded ? " expanded" : ""}${active ? " active" : ""}`;

  const summary = document.createElement("button");
  summary.type = "button";
  summary.className = "model-card-summary";
  summary.setAttribute("aria-expanded", String(expanded));
  summary.innerHTML = `
    <span class="model-identity">
      <span class="model-mark">${escapeHtml(modelMarkForFamily(model.family))}</span>
      <span class="model-copy">
        <strong>${escapeHtml(model.name)}</strong>
        <small>${escapeHtml(model.quant)} · ${shownProfiles.length} ${shownProfiles.length === 1 ? "profile" : "profiles"}${model.strataAvailable ? ` · ${viewEngine === "strata" ? "Strata" : "llama.cpp"}` : ""}</small>
      </span>
    </span>
    <span class="model-summary-meta">
      ${model.serverBuild !== "default" ? `<span class="badge build-badge" title="${escapeHtml(serverBuildLabel(model.serverBuild))}">${escapeHtml(model.serverBuild.toUpperCase())}</span>` : ""}
      ${model.hasStrata ? '<span class="badge strata-badge" title="Has profiles that run on the Strata engine">STRATA</span>' : ""}
      ${model.ple ? '<span class="badge ple-badge" title="Separate N-gram / PLE shard attached">PLE</span>' : ""}
      ${model.trayVisible ? "" : '<span class="badge tray-badge" title="Hidden from the Windows tray Launch menu">NO TRAY</span>'}
      ${model.source === "user" ? '<span class="badge user-badge">USER</span>' : ""}
      ${model.profiles.some((profile) => profile.vision) ? '<span class="badge vision">VISION</span>' : ""}
      <span class="expand-caret" aria-hidden="true">⌄</span>
    </span>`;
  summary.addEventListener("click", () => {
    if (active) {
      if (state.collapsedActiveModels.has(model.id)) {
        state.collapsedActiveModels.delete(model.id);
      } else {
        state.collapsedActiveModels.add(model.id);
      }
    } else if (state.expandedModels.has(model.id)) {
      state.expandedModels.delete(model.id);
    } else {
      state.expandedModels.clear();
      state.expandedModels.add(model.id);
    }
    renderCatalog();
  });
  card.appendChild(summary);

  if (!expanded) return card;

  const panel = document.createElement("div");
  panel.className = "profile-panel";
  const toggles = document.createElement("div");
  toggles.className = "profile-toggle-row";
  toggles.setAttribute("aria-label", `${model.name} profiles`);
  shownProfiles.forEach((profile) => {
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = `profile-toggle${profile.id === selected.id ? " selected" : ""}`;
    toggle.setAttribute("aria-pressed", String(profile.id === selected.id));
    toggle.innerHTML = `<span>${escapeHtml(modeIcon(profile.mode))}</span>${escapeHtml(profile.name.split(/\s+[\u2014-]\s+/).at(-1))}`;
    if (profile.engine === "strata") {
      toggle.classList.add("strata-profile");
    }
    toggle.addEventListener("click", () => {
      state.selectedProfiles[model.id] = profile.id;
      presetOptions(profile, true);
      visionFor(profile, true);
      mtpFor(profile, true);
      generationFor(profile, true);
      performanceFor(profile, true);
      renderCatalog();
    });
    toggles.appendChild(toggle);
  });

  const projectorControl = document.createElement("div");
  projectorControl.className = `projector-control${visionFor(selected) ? " enabled" : ""}`;
  projectorControl.innerHTML = `
    <div class="projector-copy">
      <span class="section-label">IMAGE PROJECTOR</span>
      <strong title="${escapeHtml(model.projector || "No projector configured")}">${escapeHtml(model.projector || "No projector configured")}</strong>
    </div>`;
  const visionSwitch = document.createElement("label");
  visionSwitch.className = "vision-switch";
  const visionInput = document.createElement("input");
  visionInput.type = "checkbox";
  visionInput.checked = visionFor(selected);
  visionInput.disabled = running || !model.projector;
  visionInput.setAttribute("aria-label", "Enable image input");
  const switchTrack = document.createElement("span");
  switchTrack.className = "switch-track";
  const visionLabel = document.createElement("em");
  visionLabel.textContent = visionInput.checked ? "Image on" : "Image off";
  visionSwitch.append(visionInput, switchTrack, visionLabel);
  visionInput.addEventListener("change", () => {
    state.profileVision[selected.id] = visionInput.checked;
    renderCatalog();
  });
  projectorControl.appendChild(visionSwitch);

  let mtpControl = null;
  if (selected.mtp_supported) {
    mtpControl = document.createElement("div");
    mtpControl.className = `projector-control mtp-control${mtpFor(selected) ? " enabled" : ""}`;
    mtpControl.innerHTML = `
      <div class="projector-copy">
        <span class="section-label">SPECULATIVE DECODING</span>
        ${selected.engine === "strata"
          ? '<strong title="Strata\'s prepared MTP drafter. About 0.5 GB of VRAM; roughly +20% decode speed.">Strata MTP drafter</strong>'
          : '<strong title="Uses the model\'s built-in multi-token-prediction head to draft tokens. Needs a little extra VRAM.">MTP draft head (--spec-type draft-mtp)</strong>'}
      </div>`;
    const mtpSwitch = document.createElement("label");
    mtpSwitch.className = "vision-switch";
    const mtpInput = document.createElement("input");
    mtpInput.type = "checkbox";
    mtpInput.checked = mtpFor(selected);
    mtpInput.disabled = running;
    mtpInput.setAttribute("aria-label", "Enable MTP speculative decoding");
    const mtpTrack = document.createElement("span");
    mtpTrack.className = "switch-track";
    const mtpLabel = document.createElement("em");
    mtpLabel.textContent = mtpInput.checked ? "MTP on" : "MTP off";
    mtpSwitch.append(mtpInput, mtpTrack, mtpLabel);
    mtpInput.addEventListener("change", () => {
      state.profileMtp[selected.id] = mtpInput.checked;
      renderCatalog();
    });
    mtpControl.appendChild(mtpSwitch);
  }

  const values = presetOptions(selected);
  const settings = document.createElement("div");
  settings.className = "inline-settings";
  const settingsHeader = document.createElement("div");
  settingsHeader.className = "inline-settings-header";
  settingsHeader.innerHTML = `
    <div>
      <span class="section-label">LAUNCH SETTINGS</span>
      <small>${visionFor(selected) ? "Image input enabled" : "Text only"} · edit any value before launch</small>
    </div>`;
  const presetState = document.createElement("span");
  presetState.className = "preset-state";
  const updatePresetState = () => {
    const changed = optionsDifferFromPreset(selected);
    presetState.textContent = changed ? "Edited" : `${selected.name.split(/\s+[\u2014-]\s+/).at(-1)} preset`;
    presetState.classList.toggle("edited", changed);
  };
  updatePresetState();
  settingsHeader.appendChild(presetState);

  const controls = document.createElement("div");
  controls.className = "inline-settings-grid";
  OPTION_FIELDS.forEach((field) => {
    const label = document.createElement("label");
    label.textContent = field.label;
    const input = document.createElement("input");
    input.name = field.name;
    input.type = "number";
    input.min = String(field.min);
    input.max = String(field.max);
    input.step = String(field.step);
    input.required = true;
    input.disabled = running;
    input.value = values[field.name];
    input.addEventListener("input", () => {
      values[field.name] = input.value;
      updatePresetState();
    });
    label.appendChild(input);
    controls.appendChild(label);
  });
  settings.append(settingsHeader, controls);

  const generationValues = generationFor(selected);
  const generationPanel = document.createElement("div");
  generationPanel.className = "generation-settings";
  generationPanel.innerHTML = `
    <div class="generation-settings-header">
      <span class="section-label">REASONING &amp; OUTPUT</span>
      <small>Reasoning history support depends on the model's chat template.</small>
    </div>`;
  const generationControls = document.createElement("div");
  generationControls.className = "generation-settings-grid";
  const addGenerationNumber = (name, labelText, min, max) => {
    const label = document.createElement("label");
    label.textContent = labelText;
    const input = document.createElement("input");
    input.name = name;
    input.type = "number";
    input.min = String(min);
    input.max = String(max);
    input.step = "1";
    input.required = true;
    input.disabled = running;
    input.value = generationValues[name];
    input.addEventListener("input", () => {
      generationValues[name] = input.value;
      updatePresetState();
    });
    label.appendChild(input);
    generationControls.appendChild(label);
  };
  const addGenerationSelect = (name, labelText, choices) => {
    const label = document.createElement("label");
    label.textContent = labelText;
    const select = document.createElement("select");
    select.name = name;
    select.disabled = running;
    choices.forEach(([value, text]) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      select.appendChild(option);
    });
    select.value = generationValues[name];
    select.addEventListener("change", () => {
      generationValues[name] = select.value;
      updatePresetState();
    });
    label.appendChild(select);
    generationControls.appendChild(label);
  };
  addGenerationNumber("n_predict", "Output tokens (-1 = unlimited)", -1, 1010000);
  addGenerationSelect("reasoning", "Reasoning mode", [["auto", "Template default"], ["on", "On"], ["off", "Off"]]);
  addGenerationNumber("reasoning_budget", "Reasoning budget (-1 = unlimited)", -1, 1010000);
  addGenerationSelect("reasoning_preserve", "Reasoning in history", [["auto", "Template default"], ["on", "Preserve thoughts"], ["off", "Final answers only"]]);
  generationPanel.appendChild(generationControls);

  const performanceValues = performanceFor(selected);
  const performancePanel = document.createElement("details");
  performancePanel.className = "performance-panel";
  performancePanel.open = state.performanceExpanded.has(model.id);
  performancePanel.addEventListener("toggle", () => {
    if (performancePanel.open) state.performanceExpanded.add(model.id);
    else state.performanceExpanded.delete(model.id);
  });
  const performanceSummary = document.createElement("summary");
  performanceSummary.innerHTML = `
    <span>
      <span class="section-label">PERFORMANCE</span>
      <small class="performance-overview"></small>
    </span>`;
  const performanceState = document.createElement("span");
  performanceState.className = "preset-state performance-state";
  performanceSummary.appendChild(performanceState);
  const performanceControls = document.createElement("div");
  performanceControls.className = "performance-grid";

  const updatePerformanceState = () => {
    const edited = performanceDiffersFromPreset(selected);
    performanceState.textContent = edited ? "Edited" : (selected.performance ? "Saved preset" : "Server defaults");
    performanceState.classList.toggle("edited", edited);
    performanceSummary.querySelector(".performance-overview").textContent =
      `K ${performanceValues.cache_type_k} · V ${performanceValues.cache_type_v} · ${performanceValues.batch_size}/${performanceValues.ubatch_size} batch · ${performanceValues.parallel} slot${performanceValues.parallel === "1" ? "" : "s"}`;
  };

  const addSelect = (name, labelText, choices) => {
    const label = document.createElement("label");
    label.textContent = labelText;
    const select = document.createElement("select");
    select.name = name;
    select.disabled = running;
    choices.forEach((choice) => {
      const option = document.createElement("option");
      option.value = choice;
      option.textContent = choice;
      select.appendChild(option);
    });
    select.value = performanceValues[name];
    select.addEventListener("change", () => {
      performanceValues[name] = select.value;
      updatePerformanceState();
    });
    label.appendChild(select);
    performanceControls.appendChild(label);
  };

  const addNumber = (name, labelText, min, max) => {
    const label = document.createElement("label");
    label.textContent = labelText;
    const input = document.createElement("input");
    input.name = name;
    input.type = "number";
    input.min = String(min);
    input.max = String(max);
    input.step = "1";
    input.required = true;
    input.disabled = running;
    input.value = performanceValues[name];
    input.addEventListener("input", () => {
      performanceValues[name] = input.value;
      updatePerformanceState();
    });
    label.appendChild(input);
    performanceControls.appendChild(label);
    return input;
  };

  addSelect("cache_type_k", "K cache", state.cacheTypes);
  addSelect("cache_type_v", "V cache", state.cacheTypes);
  addNumber("batch_size", "Batch", 1, 131072);
  addNumber("ubatch_size", "Ubatch", 1, 131072);
  addNumber("parallel", "Parallel slots", 1, 64);

  const fitField = document.createElement("div");
  fitField.className = "performance-toggle-field";
  fitField.innerHTML = '<span>Fit to VRAM</span>';
  const fitSwitch = document.createElement("label");
  fitSwitch.className = "vision-switch compact-switch";
  const fitInput = document.createElement("input");
  fitInput.name = "fit";
  fitInput.type = "checkbox";
  fitInput.checked = performanceValues.fit === "on";
  fitInput.disabled = running;
  fitInput.setAttribute("aria-label", "Fit model to VRAM");
  const fitTrack = document.createElement("span");
  fitTrack.className = "switch-track";
  const fitLabel = document.createElement("em");
  fitLabel.textContent = fitInput.checked ? "On" : "Off";
  fitSwitch.append(fitInput, fitTrack, fitLabel);
  fitField.appendChild(fitSwitch);
  performanceControls.appendChild(fitField);
  const fitTargetInput = addNumber("fit_target", "Fit target MiB", 0, 65536);
  fitTargetInput.disabled = running || !fitInput.checked;
  fitInput.addEventListener("change", () => {
    performanceValues.fit = fitInput.checked ? "on" : "off";
    fitLabel.textContent = fitInput.checked ? "On" : "Off";
    fitTargetInput.disabled = running || !fitInput.checked;
    updatePerformanceState();
  });

  addSelect("flash_attention", "Flash attention", ["on", "off", "auto"]);
  const gpuField = document.createElement("label");
  gpuField.textContent = "GPU layers";
  const gpuInput = document.createElement("input");
  gpuInput.name = "gpu_layers";
  gpuInput.type = "text";
  gpuInput.pattern = "(?:auto|[0-9]{1,4})";
  gpuInput.title = "Enter auto or a whole number from 0 to 1000";
  gpuInput.required = true;
  gpuInput.disabled = running;
  gpuInput.value = performanceValues.gpu_layers;
  gpuInput.addEventListener("input", () => {
    performanceValues.gpu_layers = gpuInput.value.trim().toLowerCase();
    updatePerformanceState();
  });
  gpuField.appendChild(gpuInput);
  performanceControls.appendChild(gpuField);

  const performanceActions = document.createElement("div");
  performanceActions.className = "performance-actions";
  const performanceNote = document.createElement("small");
  performanceNote.textContent = "Reset performance values to this preset's saved defaults.";
  const performanceButtons = document.createElement("div");
  const performanceResetButton = document.createElement("button");
  performanceResetButton.type = "button";
  performanceResetButton.className = "button secondary performance-action-button";
  performanceResetButton.textContent = "Reset";
  performanceResetButton.disabled = running;
  performanceResetButton.addEventListener("click", () => {
    performanceFor(selected, true);
    renderCatalog();
  });
  performanceButtons.appendChild(performanceResetButton);
  performanceActions.append(performanceNote, performanceButtons);
  performanceControls.appendChild(performanceActions);
  updatePerformanceState();
  performancePanel.append(performanceSummary, performanceControls);
  let strataPanel = null;
  if (selected.engine === "strata") {
    // llama.cpp's batch / KV / GPU-layer settings do not apply to Strata; show the engine's own settings instead.
    performancePanel.hidden = true;
    const tuning = selected.strata || {};
    strataPanel = document.createElement("div");
    strataPanel.className = "projector-control strata-control enabled";
    strataPanel.innerHTML = `
      <div class="projector-copy">
        <span class="section-label">ENGINE</span>
        <strong>Strata · KV ${escapeHtml(String(tuning.kv || "int8"))} · ${escapeHtml(String(tuning.kv_resident || 16384))} tokens resident in VRAM · prefill ${escapeHtml(String(tuning.prefill || 4096))} · effort ${escapeHtml(String(tuning.effort || "high"))}</strong>
        <small>Served by Strata's own server on the model port. Context and sampling above apply; output tokens and reasoning history are left to the client.</small>
      </div>`;
  }

  const selection = document.createElement("div");
  selection.className = "selected-profile-summary";
  selection.innerHTML = `
    <div>
      <span class="section-label">SELECTED PROFILE</span>
      <strong>${escapeHtml(selected.name.split(/\s+[\u2014-]\s+/).at(-1))}</strong>
      <small>${visionFor(selected) ? "Image input enabled" : "Text only"}${selected.mtp_supported && mtpFor(selected) ? " · MTP on" : ""} · ${escapeHtml(selected.mode)}</small>
    </div>`;

  if (model.settingsNote) {
    const note = document.createElement("small");
    note.className = "settings-note";
    note.textContent = model.settingsNote;
    selection.appendChild(note);
  }

  const actions = document.createElement("div");
  actions.className = "card-actions";
  const groupModelButton = document.createElement("button");
  groupModelButton.type = "button";
  groupModelButton.className = "button secondary launch-button group-model-button";
  groupModelButton.textContent = "Change group";
  groupModelButton.disabled = running;
  groupModelButton.addEventListener("click", () => openGroupModel(model));
  actions.appendChild(groupModelButton);
  if (state.serverBuilds.length > 1 || model.serverBuild !== "default" || model.strataAvailable) {
    const buildSelect = document.createElement("select");
    buildSelect.className = "build-select";
    buildSelect.setAttribute("aria-label", `${model.name} engine or llama.cpp build`);
    buildSelect.title = "Engine used to launch this model: a llama.cpp build, or Strata";
    fillServerBuildSelect(buildSelect, model.serverBuild);
    if (model.strataAvailable) {
      const strataOption = document.createElement("option");
      strataOption.value = "strata";
      strataOption.textContent = "Strata engine";
      strataOption.title = "Strata's own server, from this card's prepared Strata files";
      buildSelect.appendChild(strataOption);
      if (viewEngine === "strata") buildSelect.value = "strata";
    }
    // Grey out choices this card has no profiles for: Strata without Strata profiles, every llama.cpp build when
    // the card only has Strata profiles, and a special build (PrismML, or one with `only_files`) the card's file does not need.
    const hasLlamaProfiles = model.profiles.some((profile) => (profile.engine || "llama.cpp") === "llama.cpp");
    const prismOnly = PRISM_ONLY_FILE.test(model.quant || "");
    const reservedBuild = state.serverBuilds.find((build) => buildReservedFor(build, model.file));
    [...buildSelect.options].forEach((option) => {
      let reason = "";
      if (option.value === "strata") {
        if (!model.hasStrata) reason = "this card has no Strata profiles";
      } else if (!hasLlamaProfiles) {
        reason = "this card has no llama.cpp profiles";
      } else if (reservedBuild) {
        if (option.value !== reservedBuild.id) reason = `this model needs the ${reservedBuild.label} build`;
      } else if (option.value === "default" && prismOnly) {
        reason = "this file needs the PrismML build";
      } else if (option.value !== "default" && option.value !== model.serverBuild && !(option.value === "prismml" && prismOnly)) {
        reason = "not needed for this file";
      }
      if (reason && option.value !== buildSelect.value) {
        option.disabled = true;
        option.title = `Unavailable: ${reason}`;
      }
    });
    buildSelect.disabled = running;
    buildSelect.addEventListener("change", () => changeModelBuild(model, buildSelect.value));
    actions.appendChild(buildSelect);
  }
  const traySwitch = document.createElement("label");
  traySwitch.className = "vision-switch compact-switch tray-switch";
  traySwitch.title = "Show this model in the Windows tray's Launch model menu";
  const trayInput = document.createElement("input");
  trayInput.type = "checkbox";
  trayInput.checked = model.trayVisible;
  trayInput.setAttribute("aria-label", `Show ${model.name} in the tray menu`);
  const trayTrack = document.createElement("span");
  trayTrack.className = "switch-track";
  const trayLabel = document.createElement("em");
  trayLabel.textContent = trayInput.checked ? "In tray" : "No tray";
  traySwitch.append(trayInput, trayTrack, trayLabel);
  trayInput.addEventListener("change", () => changeModelTray(model, trayInput.checked, trayInput));
  actions.appendChild(traySwitch);
  const removeModelButton = document.createElement("button");
  removeModelButton.type = "button";
  removeModelButton.className = "button secondary launch-button remove-model-button";
  removeModelButton.textContent = "Remove model";
  removeModelButton.disabled = running;
  removeModelButton.addEventListener("click", () => openRemoveModel(model));
  actions.appendChild(removeModelButton);
  const savePresetButton = document.createElement("button");
  savePresetButton.type = "button";
  savePresetButton.className = "button secondary launch-button preset-save-button";
  savePresetButton.textContent = "Save preset";
  savePresetButton.disabled = running;
  savePresetButton.addEventListener("click", () => {
    const launchOptions = parsedOptions(selected, controls);
    if (!launchOptions) return;
    const generation = parsedGeneration(selected, generationControls);
    if (!generation) return;
    const performance = parsedPerformance(selected, performanceControls);
    if (!performance) return;
    const sampling = Object.fromEntries(
      OPTION_FIELDS.filter(({ name }) => name !== "context").map(({ name }) => [name, launchOptions[name]]),
    );
    openPresetSave({
      id: selected.id,
      modelId: model.id,
      label: selected.name.split(/\s+[\u2014-]\s+/).at(-1),
      settings: {
        vision: launchOptions.vision,
        ...(selected.mtp_supported ? { mtp: launchOptions.mtp } : {}),
        context: launchOptions.context,
        sampling,
        generation,
        performance,
      },
    });
  });
  actions.appendChild(savePresetButton);
  const launchButton = document.createElement("button");
  const activeSelection = active && selected.id === state.status.id;
  launchButton.type = "button";
  launchButton.className = activeSelection
    ? "button danger launch-button model-stop-button"
    : "button launch-button";
  launchButton.textContent = activeSelection ? "Stop" : "Launch";
  launchButton.disabled = running && !activeSelection;
  if (activeSelection) {
    launchButton.addEventListener("click", stopModel);
  } else {
    launchButton.addEventListener("click", () => {
      const options = parsedOptions(selected, controls);
      if (!options) return;
      const generation = parsedGeneration(selected, generationControls);
      if (!generation) return;
      const performance = parsedPerformance(selected, performanceControls);
      if (!performance) return;
      Object.assign(options, generation, performance);
      launch(selected.id, optionsDifferFromPreset(selected) || performanceDiffersFromPreset(selected) ? options : null);
    });
  }
  actions.appendChild(launchButton);

  const stateLabel = document.createElement("span");
  stateLabel.className = `state-label${active ? " live" : ""}`;
  stateLabel.textContent = active ? "● Live" : "Ready";
  panel.append(toggles, projectorControl, ...(mtpControl ? [mtpControl] : []), ...(strataPanel ? [strataPanel] : []), settings, generationPanel, performancePanel, selection, actions, stateLabel);
  card.appendChild(panel);
  return card;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;",
  }[char]));
}

function renderStatus(renderCards = true) {
  const running = state.status.status === "running";
  const apiPort = Number(state.status.external ? (state.status.port || 0) : (state.status.port || state.modelPort));
  el("now-panel").classList.toggle("running", running);
  el("restart-button").classList.toggle("hidden", !running || Boolean(state.status.external));
  el("stop-button").classList.toggle("hidden", !running);
  el("api-link").classList.toggle("hidden", !running || !apiPort);
  if (running) {
    const minutes = Math.floor((state.status.elapsed_seconds || 0) / 60);
    const seconds = (state.status.elapsed_seconds || 0) % 60;
    el("now-title").textContent = state.status.name;
    const customLabel = Object.keys(state.status.custom_options || {}).length ? " · custom settings" : "";
    el("now-detail").textContent = `${state.status.mode}${customLabel} · PID ${state.status.pid} · ${minutes}:${String(seconds).padStart(2, "0")} elapsed`;
    const activeProfile = state.catalog.find((profile) => profile.model_id === state.status.model_id);
    if (activeProfile) el("now-icon").textContent = modelMarkForFamily(familyFor(activeProfile));
    else el("now-icon").innerHTML = SERVER_STATUS_ICON;
    const apiHost = location.hostname || "127.0.0.1";
    if (apiPort) el("api-link").href = `http://${apiHost}:${apiPort}/`;
  } else {
    el("now-title").textContent = "No model running";
    const last = state.status.last;
    el("now-detail").textContent = last
      ? `Last: ${last.name} · ${last.status}${Number.isInteger(last.return_code) ? ` (${last.return_code})` : ""}`
      : `Select a launcher below to start llama-server on port ${state.modelPort}.`;
    el("now-icon").innerHTML = SERVER_STATUS_ICON;
  }
  if (renderCards) renderCatalog();
}

async function launch(id, options = null) {
  try {
    const body = options ? { id, options } : { id };
    state.status = await request("/api/launch", { method: "POST", body: JSON.stringify(body) });
    renderStatus();
    await refreshLog();
    toast(options ? "Custom model launch started" : "Model launch started");
    return true;
  } catch (error) {
    toast(error.message, true);
    return false;
  }
}

function openPresetSave(draft) {
  currentPresetDraft = draft;
  el("preset-current-name").textContent = draft.label;
  el("preset-new-name").value = `${draft.label} copy`;
  el("preset-save-modal").classList.remove("hidden");
  el("preset-new-name").focus();
  el("preset-new-name").select();
}

function closePresetSave() {
  currentPresetDraft = null;
  el("preset-save-modal").classList.add("hidden");
  el("preset-new-name").value = "";
}

async function savePreset(action) {
  if (!currentPresetDraft) return;
  const newName = el("preset-new-name").value.trim();
  if (action === "new" && !newName) {
    toast("Enter a name for the new preset", true);
    el("preset-new-name").focus();
    return;
  }
  el("preset-overwrite").disabled = true;
  el("preset-save-new").disabled = true;
  try {
    const draft = currentPresetDraft;
    const result = await request("/api/profiles", {
      method: "POST",
      body: JSON.stringify({
        id: draft.id,
        action,
        name: action === "new" ? newName : undefined,
        settings: draft.settings,
      }),
    });
    state.catalog = result.catalog;
    state.selectedProfiles[draft.modelId] = result.profile.id;
    delete state.profileOptions[result.profile.id];
    delete state.profileVision[result.profile.id];
    delete state.profileMtp[result.profile.id];
    delete state.profileGeneration[result.profile.id];
    delete state.performanceOptions[result.profile.id];
    closePresetSave();
    renderCatalog();
    toast(action === "new" ? `Created preset ${newName}` : `Overwrote preset ${draft.label}`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    el("preset-overwrite").disabled = false;
    el("preset-save-new").disabled = false;
  }
}

function openRemoveModel(model) {
  currentRemoveModel = model;
  el("remove-model-name").textContent = model.name;
  el("remove-model-modal").classList.remove("hidden");
  el("remove-model-confirm").focus();
}

function closeRemoveModel() {
  currentRemoveModel = null;
  el("remove-model-modal").classList.add("hidden");
}

async function confirmRemoveModel() {
  if (!currentRemoveModel) return;
  const model = currentRemoveModel;
  el("remove-model-confirm").disabled = true;
  try {
    const result = await request("/api/models/remove", {
      method: "POST",
      body: JSON.stringify({ id: model.id }),
    });
    state.catalog = result.catalog;
    state.expandedModels.delete(model.id);
    delete state.selectedProfiles[model.id];
    model.profiles.forEach((profile) => {
      delete state.profileOptions[profile.id];
      delete state.profileVision[profile.id];
      delete state.profileGeneration[profile.id];
      delete state.performanceOptions[profile.id];
    });
    closeRemoveModel();
    renderFilters();
    renderCatalog();
    toast(`${model.name} removed from the launcher; model files were not deleted`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    el("remove-model-confirm").disabled = false;
  }
}

function openGroupModel(model) {
  currentGroupModel = model;
  el("group-model-name").textContent = model.name;
  el("group-model-input").value = model.family;
  el("group-model-modal").classList.remove("hidden");
  el("group-model-input").focus();
  el("group-model-input").select();
}

function closeGroupModel() {
  currentGroupModel = null;
  el("group-model-modal").classList.add("hidden");
}

async function saveModelGroup(event) {
  event.preventDefault();
  if (!currentGroupModel) return;
  const group = el("group-model-input").value.trim();
  if (!group) {
    toast("Enter a group name", true);
    return;
  }
  el("group-model-submit").disabled = true;
  try {
    const model = currentGroupModel;
    const result = await request("/api/models/group", {
      method: "POST",
      body: JSON.stringify({ id: model.id, group }),
    });
    state.catalog = result.catalog;
    state.family = "All";
    closeGroupModel();
    renderFilters();
    renderCatalog();
    toast(`${model.name} moved to ${group}`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    el("group-model-submit").disabled = false;
  }
}

function openAddModel() {
  addModelIdentityAutofill = {name: "", family: ""};
  addModelBuildAutofill = "default";
  addModelMtpAutofill = false;
  clearPresetMatch();
  clearGgufInspect();
  el("add-model-form").reset();
  fillServerBuildSelect(el("add-model-build"), "default");
  el("add-model-form").elements.namedItem("family").value = "Custom";
  el("add-model-form").elements.namedItem("quant").value = "Custom";
  el("add-model-form").elements.namedItem("profile_name").value = "Default";
  el("add-model-form").elements.namedItem("context").value = "32768";
  el("add-model-form").elements.namedItem("temperature").value = "0.8";
  el("add-model-form").elements.namedItem("top_p").value = "0.95";
  el("add-model-form").elements.namedItem("top_k").value = "40";
  el("add-model-form").elements.namedItem("min_p").value = "0.05";
  el("add-model-form").elements.namedItem("presence_penalty").value = "0";
  el("add-model-form").elements.namedItem("repeat_penalty").value = "1";
  el("add-model-modal").classList.remove("hidden");
  el("add-model-form").elements.namedItem("name").focus();
}

function closeAddModel() {
  el("add-model-modal").classList.add("hidden");
  el("add-model-form").reset();
  addModelIdentityAutofill = {name: "", family: ""};
  addModelBuildAutofill = "default";
  addModelMtpAutofill = false;
  clearPresetMatch();
  clearGgufInspect();
}

function updateFilePickerAvailability() {
  const available = state.localFilePicker;
  for (const id of ["browse-model-gguf", "browse-projector-gguf", "browse-ple-gguf"]) {
    const button = el(id);
    if (!button) continue;
    button.disabled = !available;
    button.title = available
      ? "Choose a GGUF file on this computer"
      : "Available only when Launchpad is opened on its host computer";
  }
}

async function browseForGguf(kind) {
  const pickerFields = {
    model: { field: "model_path", button: "browse-model-gguf" },
    projector: { field: "mmproj_path", button: "browse-projector-gguf" },
    ple: { field: "ple_path", button: "browse-ple-gguf" },
  };
  const target = pickerFields[kind];
  if (!target) return;
  const form = el("add-model-form");
  const input = form.elements.namedItem(target.field);
  const button = el(target.button);
  const modelPath = form.elements.namedItem("model_path").value.trim();
  const initialPath = input.value.trim() || (kind !== "model" ? modelPath : "");
  button.disabled = true;
  try {
    const result = await request("/api/file-picker", {
      method: "POST",
      body: JSON.stringify({kind, initial_path: initialPath}),
    });
    if (!result.path) return;
    input.value = result.path;
    input.dispatchEvent(new Event("change", {bubbles: true}));
    input.focus();
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = !state.localFilePicker;
  }
}

function modelNameFromGgufPath(path) {
  const filename = path.split(/[\\/]/).pop() || "";
  let stem = filename.replace(/\.gguf$/i, "");
  stem = stem.replace(/[-_.]\d{5}-of-\d{5}$/i, "");
  stem = stem.replace(/[-_.](?:UD[-_.])?(?:(?:IQ|Q|TQ|PTQ|PQ)\d+(?:[-_.][A-Z0-9]+)*|(?:BF|F|FP)\d+|MXFP\d+)$/i, "");
  stem = stem.replace(/[-_.]GGUF$/i, "");
  let name = stem.replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim();
  if (!name) return "";

  name = name
    .replace(/^qwen\s*/i, "Qwen ")
    .replace(/^gemma\b/i, "Gemma")
    .replace(/^deepseek\b/i, "DeepSeek")
    .replace(/^minicpm\s*(\d+(?:\.\d+)?)/i, "MiniCPM$1")
    .replace(/^minicpm\b/i, "MiniCPM")
    .replace(/^minimax\b/i, "MiniMax")
    .replace(/^mistral\b/i, "Mistral")
    .replace(/^smollm\s*(\d+(?:\.\d+)?)/i, "SmolLM$1")
    .replace(/^tinyllama\b/i, "TinyLlama")
    .replace(/^llama\b/i, "Llama")
    .replace(/^lfm\s*(\d+(?:\.\d+)?)/i, "LFM$1")
    .replace(/^glm\s*/i, "GLM ")
    .replace(/^gpt\s+oss\b/i, "GPT-OSS")
    .replace(/^phi\b/i, "Phi")
    .replace(/^pixtral\b/i, "Pixtral")
    .replace(/^llava\b/i, "LLaVA")
    .replace(/^nemotron\b/i, "Nemotron")
    .replace(/^granite\b/i, "Granite")
    .replace(/^falcon\b/i, "Falcon")
    .replace(/^command\b/i, "Command")
    .replace(/\s+/g, " ")
    .trim();
  return name;
}

function modelFamilyFromName(name) {
  const rules = [
    [/^Qwen\s+(\d+(?:\.\d+)?)/i, (match) => `Qwen ${match[1]}`],
    [/^Gemma\s+(\d+(?:\.\d+)?)/i, (match) => `Gemma ${match[1]}`],
    [/^MiniCPM\s*(\d+(?:\.\d+)?)/i, (match) => `MiniCPM${match[1]}`],
    [/^LFM\s*(\d+(?:\.\d+)?)/i, (match) => `LFM${match[1]}`],
    [/^DeepSeek\s+([RV]\d+(?:\.\d+)?)/i, (match) => `DeepSeek ${match[1].toUpperCase()}`],
    [/^GLM\s+(\d+(?:\.\d+)?)/i, (match) => `GLM ${match[1]}`],
    [/^Phi\s+(\d+(?:\.\d+)?)/i, (match) => `Phi ${match[1]}`],
    [/^(?:Meta\s+)?Llama\s+(\d+(?:\.\d+)?)/i, (match) => `Llama ${match[1]}`],
    [/^Granite\s+(\d+(?:\.\d+)?)/i, (match) => `Granite ${match[1]}`],
    [/^SmolLM\s*(\d+(?:\.\d+)?)/i, (match) => `SmolLM${match[1]}`],
    [/^MiniMax\s+(M\d+(?:\.\d+)?)/i, (match) => `MiniMax ${match[1].toUpperCase()}`],
    [/^Mistral\s+(Small|Nemo|Large|Medium|7B)/i, (match) => `Mistral ${match[1]}`],
    [/^Command\s+(R(?:7B|\+)?)/i, (match) => `Command ${match[1].toUpperCase()}`],
    [/^GPT-OSS\b/i, () => "GPT-OSS"],
    [/^TinyLlama\b/i, () => "TinyLlama"],
    [/^LLaVA\b/i, () => "LLaVA"],
  ];
  for (const [pattern, format] of rules) {
    const match = name.match(pattern);
    if (match) return format(match);
  }

  const words = name.split(/\s+/).filter(Boolean);
  const sizeIndex = words.findIndex((word) => /^(?:\d+(?:\.\d+)?[BMT]|A\d+B|\d+X\d+B)$/i.test(word));
  const end = sizeIndex > 0 ? sizeIndex : Math.min(words.length, 2);
  return words.slice(0, Math.max(1, end)).join(" ");
}

function autofillModelIdentity(path) {
  const name = modelNameFromGgufPath(path);
  if (!name) return;
  const family = modelFamilyFromName(name);
  const form = el("add-model-form");
  const suggestions = {name, family};
  for (const [fieldName, suggestion] of Object.entries(suggestions)) {
    if (!suggestion) continue;
    const field = form.elements.namedItem(fieldName);
    const current = field.value.trim();
    const previous = addModelIdentityAutofill[fieldName];
    const isDefault = fieldName === "family" && current === "Custom";
    if (!current || isDefault || current === previous) {
      field.value = suggestion;
      addModelIdentityAutofill[fieldName] = suggestion;
    }
  }
}

async function handleModelPathChange() {
  const path = el("add-model-form").elements.namedItem("model_path").value.trim();
  autofillModelIdentity(path);
  suggestServerBuild(path);
  await Promise.all([refreshPresetMatch(), refreshGgufInspect()]);
}

function clearGgufInspect() {
  const box = el("add-model-fit-preview");
  if (!box) return;
  box.className = "fit-preview hidden";
  box.innerHTML = "";
}

function renderGgufInspect(info) {
  const box = el("add-model-fit-preview");
  if (!box) return;
  const warn = info.needs_ple || info.fit_status === "tight_or_large";
  const fitLabels = {
    full_gpu: "Fits in VRAM",
    offload: "VRAM + RAM offload",
    ram_only: "RAM only",
    tight_or_large: "Tight / verify memory",
  };
  const pillClass = info.fit_status === "offload"
    ? "offload"
    : info.fit_status === "tight_or_large" || info.needs_ple
      ? "warn"
      : "";
  const chips = [
    `<span class="fit-chip">Core ${escapeHtml(info.core_gib)} GiB</span>`,
    `<span class="fit-chip">Shards ${info.found_shards.length}/${info.shard_count}</span>`,
    info.architecture ? `<span class="fit-chip">Arch: ${escapeHtml(info.architecture)}</span>` : "",
    info.context_length ? `<span class="fit-chip">Max ctx: ${Number(info.context_length).toLocaleString()}</span>` : "",
    info.has_mtp ? '<span class="fit-chip">MTP head detected</span>' : "",
    info.ple_bytes ? `<span class="fit-chip">PLE shard: ${(info.ple_bytes / (1024 ** 3)).toFixed(1)} GiB</span>` : "",
  ].filter(Boolean).join("");
  const pleHint = info.needs_ple
    ? `<p>Missing split shards (${escapeHtml(info.missing_shards.join(", "))}). For GSQ-RCO models, attach the shared N-gram GGUF in <strong>N-gram / PLE shard GGUF path</strong> above.</p>`
    : "";
  box.className = `fit-preview${warn ? " warn" : ""}`;
  box.innerHTML = `
    <div class="fit-preview-top">
      <strong>System Fit &amp; GGUF Inspection</strong>
      <span class="fit-status-pill ${pillClass}">${escapeHtml(fitLabels[info.fit_status] || info.fit_status)}</span>
    </div>
    <p>${escapeHtml(info.fit_message)}</p>
    ${pleHint}
    <div class="fit-meta-chips">${chips}</div>`;
}

async function refreshGgufInspect() {
  const form = el("add-model-form");
  const modelPath = form.elements.namedItem("model_path").value.trim();
  const mmprojPath = form.elements.namedItem("mmproj_path").value.trim();
  const plePath = form.elements.namedItem("ple_path").value.trim();
  if (!modelPath) {
    clearGgufInspect();
    return;
  }
  try {
    const info = await request(
      `/api/inspect-gguf?model_path=${encodeURIComponent(modelPath)}&mmproj_path=${encodeURIComponent(mmprojPath)}&ple_path=${encodeURIComponent(plePath)}`,
    );
    if (form.elements.namedItem("model_path").value.trim() !== modelPath) return;
    renderGgufInspect(info);
    const mtpBox = form.elements.namedItem("mtp_supported");
    if (info.has_mtp && !mtpBox.checked && !addModelMtpAutofill) {
      mtpBox.checked = true;
      addModelMtpAutofill = true;
    }
  } catch (error) {
    const box = el("add-model-fit-preview");
    if (!box) return;
    box.className = "fit-preview warn";
    box.innerHTML = `<div class="fit-preview-top"><strong>GGUF Inspection</strong><span class="fit-status-pill warn">Unavailable</span></div><p>${escapeHtml(error.message)}</p>`;
  }
}

function presetMatchKey() {
  const form = el("add-model-form");
  const path = form.elements.namedItem("model_path").value.trim();
  const name = form.elements.namedItem("name").value.trim();
  const projector = form.elements.namedItem("mmproj_path").value.trim();
  return `${path}\n${name}\n${projector}`;
}

function clearPresetMatch() {
  currentPresetMatch = null;
  currentPresetMatchKey = "";
  presetMatchResult = null;
  presetChoices = [];
  selectedPresetChoiceKey = "none";
  el("preset-match").classList.add("hidden");
  el("preset-match").classList.remove("possible");
  el("preset-match-choices").replaceChildren();
  el("preset-match-profiles").replaceChildren();
  clearPresetFieldGuidance();
}

function presetMatchHasSuggestions(result) {
  return Boolean(result && (result.match || result.possible?.length || result.cards?.length));
}

function selectedPresetChoice() {
  return presetChoices.find((choice) => choice.key === selectedPresetChoiceKey) || presetChoices.find((choice) => choice.kind === "none") || null;
}

const PRESET_GUIDANCE_FIELDS = [
  "profile_name",
  "reasoning",
  "context",
  "temperature",
  "top_p",
  "top_k",
  "min_p",
  "presence_penalty",
  "repeat_penalty",
  "vision",
  "no_mmap",
];

const PRESET_FIELD_STATES = {
  preset: {
    label: "From preset",
    title: "Every imported profile supplies this setting, so the visible value is replaced.",
  },
  manual: {
    label: "Your value",
    title: "The imported profiles do not replace this setting; the visible value is used.",
  },
  fallback: {
    label: "Fallback",
    title: "Some imported profiles omit this setting; the visible value fills those gaps.",
  },
  ignored: {
    label: "Ignored",
    title: "Imported profiles supply their own names, so this visible value is not used.",
  },
};

function clearPresetFieldGuidance() {
  const form = el("add-model-form");
  for (const fieldName of PRESET_GUIDANCE_FIELDS) {
    const field = form.elements.namedItem(fieldName);
    const label = field?.closest("label");
    if (!label) continue;
    label.classList.remove(
      "preset-guided-field",
      "preset-field-preset",
      "preset-field-manual",
      "preset-field-fallback",
      "preset-field-ignored",
    );
    label.querySelector(":scope > .preset-field-badge")?.remove();
  }
  el("preset-field-guidance").classList.add("hidden");
  el("preset-field-guidance").replaceChildren();
}

function setPresetFieldState(fieldName, state) {
  const field = el("add-model-form").elements.namedItem(fieldName);
  const label = field?.closest("label");
  const stateInfo = PRESET_FIELD_STATES[state];
  if (!label || !stateInfo) return;
  label.classList.add("preset-guided-field", `preset-field-${state}`);
  const badge = document.createElement("span");
  badge.className = `preset-field-badge ${state}`;
  badge.textContent = stateInfo.label;
  badge.title = stateInfo.title;
  if (field.type === "checkbox") label.append(badge);
  else label.insertBefore(badge, field);
}

function presetCoverageState(fieldName, profiles) {
  const supplied = profiles.filter((profile) => {
    if (fieldName === "reasoning") return profile.reasoning != null;
    if (fieldName === "context") return profile.context != null;
    return Object.prototype.hasOwnProperty.call(profile.sampling || {}, fieldName);
  }).length;
  if (supplied === profiles.length) return "preset";
  if (supplied === 0) return "manual";
  return "fallback";
}

function updatePresetFieldGuidance() {
  clearPresetFieldGuidance();
  // Guidance only matters when there was something to choose from.
  if (!presetChoices.some((choice) => choice.kind !== "none")) return;

  const profiles = currentPresetMatch?.profiles || [];
  const fromCard = currentPresetMatch?.kind === "card";
  const summary = el("preset-field-guidance");
  const heading = document.createElement("strong");
  const detail = document.createElement("p");
  if (!profiles.length) {
    for (const fieldName of PRESET_GUIDANCE_FIELDS) setPresetFieldState(fieldName, "manual");
    heading.textContent = "No preset applied — these are your manual profile values";
    detail.textContent = "The visible profile name, reasoning, context, sampling, vision, and memory-mapping choices will be used as entered.";
  } else if (fromCard) {
    setPresetFieldState("profile_name", "ignored");
    for (const fieldName of ["vision", "no_mmap"]) setPresetFieldState(fieldName, "manual");
    for (const fieldName of ["context", "reasoning", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"]) {
      setPresetFieldState(fieldName, presetCoverageState(fieldName, profiles));
    }
    heading.textContent = "Copying another card's profiles — highlighted controls show what will be saved";
    detail.textContent = "Each copied profile keeps its own context, sampling, reasoning, and performance settings (KV cache, batch, fit). Image profiles are skipped when there is no projector, and MTP is kept only if this model has an MTP head.";
  } else {
    setPresetFieldState("profile_name", "ignored");
    for (const fieldName of ["vision", "no_mmap"]) setPresetFieldState(fieldName, "manual");
    for (const fieldName of ["context", "reasoning", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"]) {
      setPresetFieldState(fieldName, presetCoverageState(fieldName, profiles));
    }
    heading.textContent = "Preset import is on — highlighted controls show what will be saved";
    detail.textContent = "From preset replaces the visible value. Your value remains manual. Fallback fills only profiles that omit a setting. Ignored is not saved. Model details above, vision, and memory mapping always remain yours, and so does context unless it is marked From preset.";
  }
  summary.replaceChildren(heading, detail);
  summary.classList.remove("hidden");
}

function presetSettingText(profile) {
  const labels = {
    temperature: "temp",
    top_p: "top-p",
    top_k: "top-k",
    min_p: "min-p",
    presence_penalty: "presence",
    repeat_penalty: "repeat",
    n_predict: "output",
  };
  const values = {...profile.sampling, ...profile.generation};
  const settings = Object.entries(values).map(([key, value]) => `${labels[key] || key} ${value}`);
  if (profile.context) settings.unshift(`ctx ${Number(profile.context).toLocaleString()}`);
  if (profile.reasoning) settings.push(`reasoning ${profile.reasoning}`);
  return settings.join(" · ");
}

function presetProfileItem(title, detailText) {
  const item = document.createElement("div");
  item.className = "preset-match-profile";
  const name = document.createElement("strong");
  name.textContent = title;
  const detail = document.createElement("small");
  detail.textContent = detailText;
  item.append(name, detail);
  return item;
}

function cardProfileText(profile) {
  const parts = [];
  if (profile.context) parts.push(`ctx ${Number(profile.context).toLocaleString()}`);
  if (profile.performance) {
    const perf = profile.performance;
    parts.push(`KV ${perf.cache_type_k}/${perf.cache_type_v}`, `batch ${perf.batch_size}/${perf.ubatch_size}`);
    if (perf.fit === "off") parts.push(`fit off, ngl ${perf.gpu_layers}`);
  }
  if (profile.vision) parts.push("image");
  if (profile.mtp) parts.push("MTP");
  const sampling = presetSettingText({sampling: profile.sampling, generation: {}, reasoning: profile.reasoning});
  return [parts.join(" · "), sampling].filter(Boolean).join(" · ");
}

function presetChoiceProfiles(choice) {
  if (!choice) return [];
  if (choice.kind === "card") return choice.card.profiles.map((profile) => ({...profile, sampling: profile.sampling || {}}));
  if (choice.kind === "exact" || choice.kind === "library") return choice.entry.profiles;
  return [];
}

function buildPresetChoices(result) {
  const choices = [];
  const match = result?.match;
  if (match && match.profiles.length) {
    const isReference = match.preset_status === "reference";
    choices.push({
      key: "exact",
      kind: "exact",
      entry: match,
      badge: "Exact match",
      title: `Import ${match.profiles.length} ${isReference ? "creator-reference" : "creator-recommended"} ${match.profiles.length === 1 ? "profile" : "profiles"} — ${match.name}`,
      detail: "Fields marked From preset replace the visible value. Fallback fields use it only when a profile omits that setting.",
    });
  }
  for (const entry of result?.possible || []) {
    choices.push({
      key: `library:${entry.id}`,
      kind: "library",
      entry,
      badge: "Possible match",
      title: entry.profiles.length
        ? `${entry.name} — import ${entry.profiles.length} creator ${entry.profiles.length === 1 ? "profile" : "profiles"}`
        : `${entry.name} — record the creator source only`,
      detail: (entry.reasons || []).join(" · "),
    });
  }
  for (const card of result?.cards || []) {
    const sameFile = (card.reasons || [])[0]?.startsWith("this exact file");
    choices.push({
      key: `card:${card.id}`,
      kind: "card",
      card,
      badge: sameFile ? "Already registered" : "Your card",
      title: `Copy ${card.profiles.length} ${card.profiles.length === 1 ? "profile" : "profiles"} from “${card.name}”`,
      detail: `${(card.reasons || []).join(" · ")} · includes context, KV cache and batch settings${card.server_build !== "default" ? ` · uses the ${card.server_build} build` : ""}`,
    });
  }
  choices.push({
    key: "none",
    kind: "none",
    badge: "Manual",
    title: match && !match.profiles.length ? "Keep my manual values (creator source still recorded)" : "Don't apply a preset — use my manual values",
    detail: "The profile name, reasoning, context and sampling values below are saved as one profile.",
  });
  return choices;
}

function applyCardDefaultsToForm(card) {
  const form = el("add-model-form");
  const buildSelect = el("add-model-build");
  if (card.server_build && buildSelect.value === addModelBuildAutofill && [...buildSelect.options].some((option) => option.value === card.server_build)) {
    buildSelect.value = card.server_build;
    addModelBuildAutofill = card.server_build;
  }
  const family = form.elements.namedItem("family");
  const current = family.value.trim();
  if (card.family && (!current || current === "Custom" || current === addModelIdentityAutofill.family)) {
    family.value = card.family;
    addModelIdentityAutofill.family = card.family;
  }
}

function selectPresetChoice(key) {
  selectedPresetChoiceKey = key;
  const choice = selectedPresetChoice();
  currentPresetMatch = choice && choice.kind !== "none"
    ? {kind: choice.kind, profiles: presetChoiceProfiles(choice)}
    : null;
  if (choice?.kind === "card") applyCardDefaultsToForm(choice.card);
  renderPresetChoiceDetails();
  updatePresetFieldGuidance();
}

function renderPresetChoiceDetails() {
  const choice = selectedPresetChoice();
  for (const node of el("preset-match-choices").querySelectorAll(".preset-match-choice")) {
    const input = node.querySelector("input");
    const selected = input.value === selectedPresetChoiceKey;
    input.checked = selected;
    node.classList.toggle("selected", selected);
  }
  const source = el("preset-match-source");
  const sourceEntry = choice?.kind === "exact" || choice?.kind === "library"
    ? choice.entry
    : presetMatchResult?.match || null;
  source.classList.toggle("hidden", !sourceEntry);
  if (sourceEntry) {
    source.href = sourceEntry.source.url;
    source.title = `${sourceEntry.source.publisher} · checked ${sourceEntry.source.checked_at}`;
  }

  let items = [];
  if (choice?.kind === "card") {
    items = choice.card.profiles.map((profile) => presetProfileItem(profile.name, cardProfileText(profile)));
  } else if (choice?.kind === "exact" || choice?.kind === "library") {
    items = choice.entry.profiles.map((profile) => presetProfileItem(profile.name, presetSettingText(profile)));
    if (!items.length) items.push(presetProfileItem("No creator sampling preset published", "The visible manual values will be kept; the creator source will still be recorded."));
  } else if (presetMatchResult?.match && !presetMatchResult.match.profiles.length) {
    items.push(presetProfileItem("No creator sampling preset published", "The visible manual values will be kept; the creator source will still be recorded."));
  }
  el("preset-match-profiles").replaceChildren(...items);
  el("preset-match-note").textContent = choice?.kind === "card"
    ? "Copied profiles bring their own context. The context field above is not used."
    : currentPresetMatch?.profiles.some((profile) => profile.context)
      ? "These profiles bring their own context. The context field above is not used for them."
      : "Context is independent of model-card presets and remains at the selected value above.";
}

function renderPresetMatch(result, key) {
  presetMatchResult = result;
  currentPresetMatchKey = key;
  const panel = el("preset-match");
  if (!presetMatchHasSuggestions(result)) {
    presetChoices = [];
    selectedPresetChoiceKey = "none";
    currentPresetMatch = null;
    panel.classList.add("hidden");
    panel.classList.remove("possible");
    el("preset-match-choices").replaceChildren();
    el("preset-match-profiles").replaceChildren();
    clearPresetFieldGuidance();
    return;
  }
  const match = result.match;
  presetChoices = buildPresetChoices(result);
  // An exact creator match is pre-selected as before; a possible match is only ever applied if chosen.
  const defaultKey = presetChoices.some((choice) => choice.key === "exact") ? "exact" : "none";

  panel.classList.toggle("possible", !match);
  const isReference = match?.preset_status === "reference";
  el("preset-match-heading").textContent = match
    ? match.profiles.length
      ? isReference ? "CREATOR REFERENCE SETTINGS FOUND" : "CREATOR PRESETS FOUND"
      : "KNOWN MODEL FOUND"
    : "POSSIBLY A KNOWN MODEL";
  const suggestionCount = (result.possible?.length || 0) + (result.cards?.length || 0);
  el("preset-match-name").textContent = match
    ? match.name
    : `Not an exact match — looks similar to ${suggestionCount} known ${suggestionCount === 1 ? "model" : "models"}`;
  const question = el("preset-match-question");
  question.textContent = match
    ? ""
    : "This file doesn't match a preset exactly. Do you want to apply the presets of one of these similar models?";
  question.classList.toggle("hidden", Boolean(match));

  el("preset-match-choices").replaceChildren(...presetChoices.map((choice) => {
    const label = document.createElement("label");
    label.className = "preset-match-choice";
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "preset-choice";
    input.value = choice.key;
    input.addEventListener("change", () => selectPresetChoice(choice.key));
    const text = document.createElement("span");
    const title = document.createElement("strong");
    const badge = document.createElement("span");
    badge.className = "choice-kind";
    badge.textContent = choice.badge;
    title.append(badge, document.createTextNode(choice.title));
    const detail = document.createElement("small");
    detail.textContent = choice.detail;
    text.append(title, detail);
    label.append(input, text);
    return label;
  }));
  panel.classList.remove("hidden");
  selectPresetChoice(defaultKey);
}

async function refreshPresetMatch() {
  const form = el("add-model-form");
  const modelPath = form.elements.namedItem("model_path").value.trim();
  const name = form.elements.namedItem("name").value.trim();
  const mmprojPath = form.elements.namedItem("mmproj_path").value.trim();
  const key = `${modelPath}\n${name}\n${mmprojPath}`;
  if (!modelPath) {
    clearPresetMatch();
    return false;
  }
  try {
    const result = await request(`/api/preset-library/match?model_path=${encodeURIComponent(modelPath)}&name=${encodeURIComponent(name)}&mmproj_path=${encodeURIComponent(mmprojPath)}`);
    if (key !== presetMatchKey()) return false;
    // Keep the user's choice when only the display name changed and the same options came back.
    const previousKey = selectedPresetChoiceKey;
    renderPresetMatch(result, key);
    if (previousKey !== "none" && presetChoices.some((choice) => choice.key === previousKey)) selectPresetChoice(previousKey);
    return presetMatchHasSuggestions(result);
  } catch (error) {
    if (key === presetMatchKey()) clearPresetMatch();
    toast(error.message, true);
    return false;
  }
}

async function submitAddModel(event) {
  event.preventDefault();
  const formElement = el("add-model-form");
  const form = new FormData(formElement);
  const text = (name) => String(form.get(name) || "").trim();
  const payload = {
    name: text("name"),
    family: text("family"),
    model_path: text("model_path"),
    mmproj_path: text("mmproj_path"),
    ple_path: text("ple_path"),
    alias: text("alias"),
    quant: text("quant"),
    profile_name: text("profile_name"),
    reasoning: text("reasoning"),
    server_build: text("server_build") || "default",
    vision: formElement.elements.namedItem("vision").checked,
    no_mmap: formElement.elements.namedItem("no_mmap").checked,
    mtp_supported: formElement.elements.namedItem("mtp_supported").checked,
    defaults: {
      context: Number.parseInt(text("context"), 10),
      temperature: Number.parseFloat(text("temperature")),
      top_p: Number.parseFloat(text("top_p")),
      top_k: Number.parseInt(text("top_k"), 10),
      min_p: Number.parseFloat(text("min_p")),
      presence_penalty: Number.parseFloat(text("presence_penalty")),
      repeat_penalty: Number.parseFloat(text("repeat_penalty")),
    },
  };
  el("add-model-submit").disabled = true;
  try {
    if (currentPresetMatchKey !== presetMatchKey()) {
      const found = await refreshPresetMatch();
      if (found) {
        const match = presetMatchResult?.match;
        toast(match
          ? match.profiles.length
            ? match.preset_status === "reference"
              ? "Creator reference settings found — review the choice and submit again"
              : "Creator presets found — review the choice and submit again"
            : "Known model found — review the choice and submit again"
          : "Possibly a known model — choose whether to apply its presets, then submit again");
        return;
      }
    }
    const choice = selectedPresetChoice();
    const match = presetMatchResult?.match;
    if (choice?.kind === "exact") {
      payload.preset_id = choice.entry.id;
    } else if (choice?.kind === "library") {
      payload.preset_id = choice.entry.id;
      payload.preset_confirmed = true;
    } else if (choice?.kind === "card") {
      payload.copy_profiles_from = choice.card.id;
    } else if (match && !match.profiles.length) {
      payload.preset_id = match.id;
    }
    const result = await request("/api/models", {method: "POST", body: JSON.stringify(payload)});
    state.catalog = result.catalog;
    state.family = "All";
    renderFilters();
    renderCatalog();
    closeAddModel();
    const addedProfiles = result.catalog.filter((item) => item.model_id === result.model.model_id).length;
    const plural = addedProfiles === 1 ? "profile" : "profiles";
    let message = `${result.model.group} added to the registry`;
    if (choice?.kind === "card") message = `${result.model.group} added with ${addedProfiles} ${plural} copied from ${choice.card.name}`;
    else if ((choice?.kind === "exact" || choice?.kind === "library") && choice.entry.profiles.length) {
      message = `${result.model.group} added with ${addedProfiles} ${choice.entry.preset_status === "reference" ? "creator-reference" : "creator"} ${plural}${choice.kind === "library" ? ` from ${choice.entry.name}` : ""}`;
    } else if (payload.preset_id) message = `${result.model.group} added with creator source recorded and manual settings kept`;
    toast(message);
  } catch (error) {
    toast(error.message, true);
  } finally {
    el("add-model-submit").disabled = false;
  }
}

async function stopModel() {
  const stopButtons = [el("stop-button"), ...document.querySelectorAll(".model-stop-button")];
  stopButtons.forEach((button) => { button.disabled = true; });
  try {
    state.status = await request("/api/stop", { method: "POST", body: "{}" });
    renderStatus();
    await refreshLog();
    toast("Model server stopped");
  } catch (error) {
    toast(error.message, true);
  } finally {
    stopButtons.forEach((button) => { button.disabled = false; });
  }
}

async function restartModel() {
  const btn = el("restart-button");
  btn.disabled = true;
  try {
    state.status = await request("/api/restart", { method: "POST", body: "{}" });
    renderStatus();
    await refreshLog();
    toast("Active model restarted");
  } catch (error) {
    toast(error.message, true);
  } finally {
    btn.disabled = false;
  }
}

function formatGibFromMib(mib) {
  return Number.isFinite(mib) ? `${(mib / 1024).toFixed(1)} GiB` : "Not detected";
}

function switchGuideTab(tabName) {
  currentGuideTab = tabName;
  document.querySelectorAll(".guide-tab").forEach((tab) => {
    const active = tab.dataset.guideTab === tabName;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  el("guide-pane-advisor").classList.toggle("hidden", tabName !== "advisor");
  el("guide-pane-sources").classList.toggle("hidden", tabName !== "sources");
}

function renderAdvisorPayload(data) {
  const hw = data.hardware || {};
  const rec = data.recommendations || {};
  const guide = data.guide || {};
  const runtime = hw.runtime || {};
  const caps = [
    runtime.supports_load_mode ? "--load-mode" : "--no-mmap only",
    runtime.supports_ple ? "--ple" : null,
    runtime.supports_draft_mtp ? "draft-mtp" : null,
  ].filter(Boolean).join(" · ");
  const gpuText = hw.gpus?.length
    ? hw.gpus.map((gpu) => `${gpu.name} (${formatGibFromMib(gpu.total_mib)})`).join(" + ")
    : hw.devices?.length
      ? hw.devices.map((dev) => `${dev.id}: ${dev.description}`).join(" · ")
      : "No discrete GPU accelerator reported";

  el("advisor-hardware-strip").innerHTML = `
    <div class="advisor-stat-card">
      <small>Hardware tier</small>
      <strong>${escapeHtml(rec.tier || "Detected system")}</strong>
      <span>${escapeHtml(hw.cpu || "Unknown CPU")}</span>
    </div>
    <div class="advisor-stat-card">
      <small>GPU VRAM</small>
      <strong>${escapeHtml(formatGibFromMib(hw.vram_total_mib))}</strong>
      <span>${escapeHtml(gpuText)}</span>
    </div>
    <div class="advisor-stat-card">
      <small>System RAM</small>
      <strong>${escapeHtml(formatGibFromMib(hw.ram_total_mib))}</strong>
      <span>${hw.ram_avail_mib != null ? `${formatGibFromMib(hw.ram_avail_mib)} currently free` : ""}</span>
    </div>
    <div class="advisor-stat-card">
      <small>Default llama-server</small>
      <strong>${escapeHtml(runtime.version || "Configured executable")}</strong>
      <span>${escapeHtml(caps || "Capabilities unknown")}</span>
    </div>`;

  const best = rec.best_pick;
  const runnerUp = rec.runner_up;
  const bannerHtml = best
    ? `<div class="advisor-banner">
         <strong>Recommended starting quant: ${escapeHtml(best.quant)} (${escapeHtml(best.placement_label)})</strong>
         <p>Estimated ~${escapeHtml(best.estimated_weights_gib)} GiB weights + ~${escapeHtml(rec.estimated_kv_gib)} GiB KV cache = ~${escapeHtml(best.estimated_total_gib)} GiB total.${runnerUp ? ` Runner-up: ${escapeHtml(runnerUp.quant)} (${escapeHtml(runnerUp.placement_label)}).` : ""}</p>
       </div>`
    : `<div class="advisor-banner">
         <strong>No standard quant fits comfortably in memory</strong>
         <p>Lower total/active parameter size or context length above to see comfortable tiers.</p>
       </div>`;

  const rowsHtml = (rec.evaluations || []).map((item) => {
    const isBest = best && item.quant === best.quant;
    const isDimmed = item.placement === "too_large";
    const prismNote = item.runtime === "prismml" ? " · PrismML fork" : "";
    return `
      <div class="advisor-row${isBest ? " best" : ""}${isDimmed ? " dimmed" : ""}">
        <div>
          <strong>${escapeHtml(item.quant)}${escapeHtml(prismNote)}</strong>
          <small>${escapeHtml(item.quality)}</small>
        </div>
        <div>
          <strong>~${escapeHtml(item.estimated_total_gib)} GiB</strong>
          <small>${escapeHtml(item.estimated_weights_gib)} GiB wts</small>
        </div>
        <div><span class="advisor-placement ${escapeHtml(item.placement)}">${escapeHtml(item.placement_label)}</span></div>
        <div><small>${escapeHtml(item.speed_note)}</small></div>
      </div>`;
  }).join("");

  const picksHtml = (rec.starter_picks || []).map((pick) => {
    const badge = pick.evidence === "measured"
      ? '<span class="evidence-badge measured">Measured</span>'
      : '<span class="evidence-badge estimated">Estimated</span>';
    const speedLine = pick.expected_speed ? `<small class="advisor-speed">${escapeHtml(pick.expected_speed)}</small>` : "";
    return `
    <div class="advisor-pick-card">
      <div class="advisor-pick-top"><small>${escapeHtml(pick.use_case)}</small>${badge}</div>
      <strong>${escapeHtml(pick.model)}</strong>
      <p><strong>${escapeHtml(pick.quant)}</strong> — ${escapeHtml(pick.notes)}</p>
      ${speedLine}
    </div>`;
  }).join("");

  const tipsHtml = (rec.tips || []).map((tip) => `<li>${escapeHtml(tip)}</li>`).join("");

  el("advisor-recommendations").innerHTML = `
    ${bannerHtml}
    <div class="advisor-section">
      <span class="section-label">QUANTIZATION TIERS FOR THESE MODEL PARAMS</span>
      <div class="advisor-table">${rowsHtml}</div>
    </div>
    <div class="advisor-section">
      <span class="section-label">STARTER PICKS FOR YOUR SYSTEM</span>
      <div class="advisor-picks-grid">${picksHtml}</div>
    </div>
    <div class="advisor-section">
      <span class="section-label">OPTIMIZATION NOTES</span>
      <ul class="form-note">${tipsHtml}</ul>
    </div>`;

  const renderLinkCards = (items) => (items || []).map((item) => `
    <div class="sourcing-card">
      <div>
        <strong>${escapeHtml(item.name)}</strong>
        <p>${escapeHtml(item.summary)}</p>
      </div>
      <a class="button secondary" href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer">Open link ↗</a>
    </div>`).join("");

  const companionsHtml = (guide.companion_files || []).map((item) => `
    <div class="sourcing-card">
      <div>
        <strong>${escapeHtml(item.label)}</strong>
        <p>${escapeHtml(item.detail)}</p>
      </div>
    </div>`).join("");

  el("sourcing-guide-body").innerHTML = `
    <div class="advisor-section">
      <span class="section-label">1. INFERENCE RUNTIMES (LLAMA.CPP BUILDS)</span>
      <div class="sourcing-list">${renderLinkCards(guide.runtimes)}</div>
    </div>
    <div class="advisor-section">
      <span class="section-label">2. WHERE TO DOWNLOAD GGUF MODELS</span>
      <div class="sourcing-list">${renderLinkCards(guide.model_sources)}</div>
    </div>
    <div class="advisor-section">
      <span class="section-label">3. COMPANION FILES CHECKLIST</span>
      <div class="sourcing-list">${companionsHtml}</div>
    </div>`;
}

async function refreshAdvisor() {
  const paramsB = Number.parseFloat(el("advisor-params").value) || 9;
  const activeRaw = el("advisor-active").value.trim();
  const contextTokens = Number.parseInt(el("advisor-context").value, 10) || 32768;
  try {
    const query = `params_b=${encodeURIComponent(paramsB)}&active_params_b=${encodeURIComponent(activeRaw)}&context=${encodeURIComponent(contextTokens)}`;
    const payload = await request(`/api/advisor?${query}`);
    renderAdvisorPayload(payload);
  } catch (error) {
    toast(error.message, true);
  }
}

function openSetupGuide() {
  el("setup-guide-modal").classList.remove("hidden");
  switchGuideTab(currentGuideTab || "advisor");
  refreshAdvisor();
}

function closeSetupGuide() {
  el("setup-guide-modal").classList.add("hidden");
}

const wizardState = {
  step: 1,
  mode: "recommended",
  info: null,
  engine: "llama.cpp",
  discovered: null,
  profileOptions: [],
  createdModel: null,
};

function renderWizardStep() {
  const step = wizardState.step;
  document.querySelectorAll("#wizard-steps-bar .wizard-step").forEach((node) => {
    const num = Number(node.dataset.step);
    node.classList.toggle("active", num === step);
    node.classList.toggle("done", num < step);
  });
  for (let i = 1; i <= 4; i += 1) {
    el(`wizard-pane-${i}`)?.classList.toggle("hidden", step !== i);
  }
  el("wizard-pane-done")?.classList.toggle("hidden", step !== 5);
  el("wizard-footer-actions")?.classList.toggle("hidden", step === 5);
  el("wizard-back-btn")?.classList.toggle("hidden", step <= 1 || step === 5);
  el("wizard-next-btn")?.classList.toggle("hidden", step === 1 || step >= 4);
  el("wizard-create-btn")?.classList.toggle("hidden", step !== 4);

  if (step === 2) {
    const info = wizardState.info || {};
    const primary = (info.recommendations || {}).primary_pick || {};
    const hasNvidia = Boolean((info.hardware || {}).has_nvidia);
    const strataReady = Boolean((info.strata || {}).available);
    const supportsStrata = wizardState.mode === "existing" ? true : Boolean(primary.supports_strata);
    const strataRadio = el("wizard-engine-strata");
    const llamaRadio = el("wizard-engine-llama");
    const strataCard = el("wizard-engine-strata-card");
    const canOfferStrata = supportsStrata && hasNvidia;
    strataRadio.disabled = !canOfferStrata;
    strataCard.classList.toggle("disabled", !canOfferStrata);
    if (!canOfferStrata) {
      wizardState.engine = "llama.cpp";
      el("wizard-engine-strata-note").textContent = !hasNvidia
        ? "No NVIDIA GPU was detected — llama.cpp is the right choice here."
        : "This recommended model runs on llama.cpp.";
    } else if (strataReady) {
      el("wizard-engine-strata-note").textContent = "Strata detected on this PC! Runs Qwen 4 35B A3B GSQ-RCO with MTP at ~100 tok/s (measured on 8 GB RTX 3060 Ti).";
    } else {
      el("wizard-engine-strata-note").textContent = "Optional NVIDIA accelerator (MIT). Install Strata and point to its control folder below, or pick llama.cpp to start immediately.";
    }
    strataRadio.checked = wizardState.engine === "strata";
    llamaRadio.checked = wizardState.engine !== "strata";
    el("wizard-strata-config-box").classList.toggle("hidden", !canOfferStrata);
    el("wizard-strata-status").textContent = strataReady
      ? `Detected Strata control folder: ${info.strata.control_dir}`
      : "Strata is not configured yet (optional — you can still use llama.cpp).";
  }

  if (step === 3) {
    el("wizard-strata-data-row").classList.toggle("hidden", wizardState.engine !== "strata");
    renderWizardFilesReport();
  }

  if (step === 4) {
    renderWizardProfilesStep();
  }
}

function renderWizardStep1() {
  const info = wizardState.info;
  if (!info) return;
  const hw = info.hardware || {};
  const rec = info.recommendations || {};
  const disk = info.disk || {};
  const primary = rec.primary_pick || {};
  const vramText = hw.vram_total_mib ? `${(hw.vram_total_mib / 1024).toFixed(1)} GiB` : "None detected";
  const ramText = hw.ram_total_mib ? `${(hw.ram_total_mib / 1024).toFixed(1)} GiB` : "Unknown";
  const diskText = disk.free_gib != null ? `${disk.free_gib} GiB free (${disk.drive || ""})` : "Unknown";
  const strataText = info.strata?.available ? "Installed" : "Not configured (optional)";

  el("wizard-hw-strip").innerHTML = `
    <div class="advisor-hw-item"><small>HARDWARE CLASS</small><strong>${escapeHtml(rec.tier || "Detected")}</strong></div>
    <div class="advisor-hw-item"><small>GPU / VRAM</small><strong>${escapeHtml(vramText)}</strong></div>
    <div class="advisor-hw-item"><small>SYSTEM RAM</small><strong>${escapeHtml(ramText)}</strong></div>
    <div class="advisor-hw-item"><small>DISK FREE</small><strong>${escapeHtml(diskText)}</strong></div>
    <div class="advisor-hw-item"><small>STRATA ENGINE</small><strong>${escapeHtml(strataText)}</strong></div>`;

  const warnBox = el("wizard-disk-warning");
  if (rec.disk_warning) {
    warnBox.textContent = rec.disk_warning;
    warnBox.classList.remove("hidden");
  } else {
    warnBox.classList.add("hidden");
  }

  const strataModels = info.strata_models || [];
  const strataSec = el("wizard-strata-imports-section");
  if (strataModels.length) {
    strataSec.classList.remove("hidden");
    el("wizard-strata-imports").innerHTML = strataModels.map((item, idx) => `
      <div class="wizard-import-row">
        <div>
          <strong>${escapeHtml(item.name)}</strong>
          <small>${escapeHtml(item.quant)} · ${item.ready ? "Prepared files ready" : `Missing: ${escapeHtml((item.missing || []).join(", "))}`}${item.already_registered ? " · Already in Launchpad" : ""}</small>
        </div>
        <button class="button secondary wizard-strata-import-btn" type="button" data-idx="${idx}" ${item.ready ? "" : "disabled"}>
          ${item.already_registered ? "Import another copy" : "Import from Strata"}
        </button>
      </div>`).join("");
    el("wizard-strata-imports").querySelectorAll(".wizard-strata-import-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const chosen = strataModels[Number(btn.dataset.idx)];
        if (!chosen) return;
        if (chosen.control_dir) el("wizard-strata-control-input").value = chosen.control_dir;
        el("wizard-search-input").value = chosen.model_path || "";
        wizardState.mode = "strata-import";
        wizardState.engine = "strata";
        wizardState.discovered = {
          model_path: chosen.model_path,
          ple_path: chosen.ple_path,
          mmproj_path: chosen.mmproj_path,
          is_qwen4: chosen.is_qwen4,
          name: chosen.name,
          family: chosen.family,
          alias: chosen.alias,
          quant: chosen.quant,
          strata: { ...chosen.strata, ready: chosen.ready, missing: chosen.missing },
          missing_llama: [],
          missing_strata: chosen.missing || [],
          disk: info.disk,
        };
        wizardState.profileOptions = [
          { id: "strata_instruct_128k", label: "Everyday fast — Strata Instruct 128K (MTP)", detail: "Recommended daily profile: 128K context, direct answers, MTP on.", default: true },
          { id: "strata_thinking_128k", label: "Thinking / Coding — Strata Thinking 128K (MTP)", detail: "128K context with high reasoning effort and MTP on.", default: true },
          { id: "strata_compact_64k", label: "Compact 64K — Strata Instruct & Thinking 64K (MTP)", detail: "64K context variants for lighter RAM usage.", default: false },
          { id: "strata_vision_64k", label: "Pictures — Strata Image 64K (MTP)", detail: chosen.mmproj_path ? "Adds Instruct & Thinking 64K profiles with image input." : "Requires mmproj-BF16.gguf.", default: Boolean(chosen.mmproj_path), disabled: !chosen.mmproj_path },
          { id: "llama_fallback", label: "Also add llama.cpp fallback profiles (64K f16 & 128K q8_0)", detail: "Lets you switch engines on the card anytime.", default: true },
        ];
        wizardState.step = 4;
        renderWizardStep();
      });
    });
  } else {
    strataSec.classList.add("hidden");
  }

  const badge = primary.evidence === "measured"
    ? '<span class="evidence-badge measured">Measured</span>'
    : '<span class="evidence-badge estimated">Estimated</span>';
  const diskLine = primary.supports_strata
    ? `~${primary.disk_gb_llama} GB (llama.cpp) or ~${primary.disk_gb_strata} GB (with Strata prepared copy)`
    : `~${primary.disk_gb} GB`;
  const filesHtml = (primary.files || []).length
    ? `<ul class="wizard-file-links">${primary.files.map((f) => `
        <li><strong>${escapeHtml(f.label)}</strong> (${escapeHtml(String(f.size_gb))} GB${f.required ? "" : ", optional"}) — <a class="inline-link" href="${escapeHtml(f.url)}" target="_blank" rel="noopener noreferrer">Hugging Face &#8599;</a></li>`).join("")}</ul>`
    : "";

  el("wizard-primary-pick").innerHTML = `
    <div class="wizard-pick-head">
      <div>
        <strong>${escapeHtml(primary.model || "Local GGUF Model")}</strong>
        <span class="wizard-pick-quant">${escapeHtml(primary.quant || "")}</span>
      </div>
      ${badge}
    </div>
    <p>${escapeHtml(primary.why || "")}</p>
    <p class="form-note"><strong>Speed:</strong> ${escapeHtml(primary.expected_speed || "")}</p>
    <p class="form-note"><strong>Disk needed:</strong> ${escapeHtml(diskLine)} · <a class="inline-link" href="${escapeHtml(primary.url || "#")}" target="_blank" rel="noopener noreferrer">Model page on Hugging Face &#8599;</a></p>
    ${filesHtml}`;
}

function renderWizardFilesReport() {
  const disc = wizardState.discovered;
  const report = el("wizard-files-report");
  const prepBox = el("wizard-strata-prep-box");
  if (!disc) {
    report.innerHTML = '<p class="form-note">Pick a GGUF file or scan a folder above. Companion files (--ple n-gram shards, mmproj projectors, and Strata prepared files) are detected automatically.</p>';
    prepBox.classList.add("hidden");
    return;
  }
  const rows = [
    { label: "Main GGUF", ok: Boolean(disc.model_path), value: disc.model_path || "Not found yet" },
    { label: "N-gram / PLE (--ple)", ok: Boolean(disc.ple_path), optional: !disc.is_qwen4, value: disc.ple_path || (disc.is_qwen4 ? "Missing (required for Qwen 4 GSQ-RCO)" : "Not needed") },
    { label: "Vision projector (mmproj)", ok: Boolean(disc.mmproj_path), optional: true, value: disc.mmproj_path || "Not found (optional, only for pictures)" },
  ];
  if (wizardState.engine === "strata") {
    rows.push({
      label: "Strata prepared files",
      ok: Boolean(disc.strata?.ready),
      value: disc.strata?.ready
        ? `Ready (${disc.strata.model_name}${disc.strata.mtp_path ? " + MTP" : ""})`
        : `Not found yet (${(disc.strata?.missing || []).join("; ")})`,
    });
  }
  const diskText = disc.disk?.free_gib != null ? `Drive free space: ${disc.disk.free_gib} GiB on ${disc.disk.drive || disc.disk.path}` : "";
  report.innerHTML = `
    <div class="wizard-check-list">
      ${rows.map((r) => `
        <div class="wizard-check-item ${r.ok ? "ok" : (r.optional ? "opt" : "miss")}">
          <strong>${escapeHtml(r.label)}</strong>
          <span>${escapeHtml(r.value)}</span>
        </div>`).join("")}
    </div>
    ${diskText ? `<p class="form-note">${escapeHtml(diskText)}</p>` : ""}`;

  const needsPrep = wizardState.engine === "strata" && disc.is_qwen4 && !disc.strata?.ready && Boolean(wizardState.info?.strata?.available || el("wizard-strata-control-input").value.trim());
  prepBox.classList.toggle("hidden", !needsPrep);
}

function renderWizardProfilesStep() {
  const disc = wizardState.discovered || {};
  if (!el("wizard-card-name").value.trim() && disc.name) {
    el("wizard-card-name").value = disc.name;
  }
  const options = wizardState.profileOptions || [];
  el("wizard-profiles-list").innerHTML = options.map((opt) => `
    <label class="wizard-profile-check ${opt.disabled ? "disabled" : ""}">
      <input type="checkbox" name="wizard-profile" value="${escapeHtml(opt.id)}" ${opt.default && !opt.disabled ? "checked" : ""} ${opt.disabled ? "disabled" : ""}>
      <div>
        <strong>${escapeHtml(opt.label)}</strong>
        <small>${escapeHtml(opt.detail || "")}</small>
      </div>
    </label>`).join("");
}

async function openEasyWizard() {
  wizardState.step = 1;
  wizardState.mode = "recommended";
  wizardState.discovered = null;
  wizardState.profileOptions = [];
  wizardState.createdModel = null;
  el("wizard-card-name").value = "";
  el("wizard-strata-plan-output").classList.add("hidden");
  el("wizard-folder-models-section").classList.add("hidden");
  el("easy-wizard-modal").classList.remove("hidden");
  renderWizardStep();
  try {
    const info = await request("/api/wizard/state");
    wizardState.info = info;
    wizardState.engine = info.recommendations?.primary_pick?.recommended_engine || "llama.cpp";
    if (info.strata?.control_dir) el("wizard-strata-control-input").value = info.strata.control_dir;
    if (info.strata?.data_dir) el("wizard-strata-data-input").value = info.strata.data_dir;
    for (const id of ["wizard-strata-control-browse", "wizard-browse-gguf", "wizard-browse-folder", "wizard-browse-strata-data"]) {
      el(id)?.classList.toggle("hidden", !state.localFilePicker);
    }
    renderWizardStep1();
  } catch (error) {
    toast(error.message, true);
  }
}

function closeEasyWizard() {
  el("easy-wizard-modal").classList.add("hidden");
}

async function pickWizardPath(kind, inputId, afterPick) {
  try {
    const result = await request("/api/file-picker", {
      method: "POST",
      body: JSON.stringify({ kind, initial_path: el(inputId).value.trim() }),
    });
    if (result.path) {
      el(inputId).value = result.path;
      if (afterPick) await afterPick();
    }
  } catch (error) {
    toast(error.message, true);
  }
}

async function scanWizardFiles() {
  const searchPath = el("wizard-search-input").value.trim();
  const strataData = el("wizard-strata-data-input").value.trim();
  if (!searchPath && !strataData) {
    toast("Enter or browse to a model file or folder first", true);
    return;
  }
  try {
    const res = await request("/api/wizard/scan", {
      method: "POST",
      body: JSON.stringify({
        search_path: searchPath,
        strata_data_dir: strataData,
        preferred_model_id: wizardState.mode === "recommended" ? (wizardState.info?.recommendations?.primary_pick?.id || "") : "",
        engine: wizardState.engine,
      }),
    });
    wizardState.discovered = res.discovered;
    wizardState.profileOptions = res.profile_options || [];
    if (res.discovered?.name) el("wizard-card-name").value = res.discovered.name;
    const folderModels = res.folder_models || [];
    const folderSec = el("wizard-folder-models-section");
    if (folderModels.length > 1) {
      folderSec.classList.remove("hidden");
      el("wizard-folder-models").innerHTML = folderModels.map((m, idx) => `
        <div class="wizard-import-row">
          <div>
            <strong>${escapeHtml(m.name)}</strong>
            <small>${escapeHtml(m.quant)} · ${escapeHtml(String(m.size_gib))} GiB${m.ple_path ? " · +PLE" : ""}${m.mmproj_path ? " · +Vision" : ""}${m.already_registered ? " · Already added" : ""}</small>
          </div>
          <button class="button secondary wizard-pick-folder-model" type="button" data-idx="${idx}">Select</button>
        </div>`).join("");
      el("wizard-folder-models").querySelectorAll(".wizard-pick-folder-model").forEach((btn) => {
        btn.addEventListener("click", () => {
          const picked = folderModels[Number(btn.dataset.idx)];
          if (!picked) return;
          el("wizard-search-input").value = picked.model_path;
          scanWizardFiles();
        });
      });
    } else {
      folderSec.classList.add("hidden");
    }
    renderWizardFilesReport();
  } catch (error) {
    toast(error.message, true);
  }
}

async function saveWizardStrataConfig() {
  const controlDir = el("wizard-strata-control-input").value.trim();
  if (!controlDir) {
    toast("Choose Strata's control folder first", true);
    return;
  }
  try {
    const res = await request("/api/wizard/strata-config", {
      method: "POST",
      body: JSON.stringify({ control_dir: controlDir }),
    });
    if (wizardState.info) {
      wizardState.info.strata = res.strata;
      wizardState.info.strata_models = res.strata_models || [];
    }
    if (res.strata?.data_dir && !el("wizard-strata-data-input").value.trim()) {
      el("wizard-strata-data-input").value = res.strata.data_dir;
    }
    el("wizard-strata-status").textContent = `Saved Strata control folder: ${res.strata.control_dir}`;
    toast("Strata configured");
  } catch (error) {
    toast(error.message, true);
  }
}

async function previewWizardStrataPlan() {
  const out = el("wizard-strata-plan-output");
  out.classList.remove("hidden");
  out.textContent = "Running strata launch --plan --output json (read-only)…";
  try {
    const res = await request("/api/wizard/strata-plan", {
      method: "POST",
      body: JSON.stringify({
        control_dir: el("wizard-strata-control-input").value.trim(),
        data_dir: el("wizard-strata-data-input").value.trim(),
        model_path: wizardState.discovered?.model_path || el("wizard-search-input").value.trim(),
        vision: Boolean(wizardState.discovered?.mmproj_path),
      }),
    });
    out.textContent = res.plan ? JSON.stringify(res.plan, null, 2) : (res.raw_output || "Plan returned no output.");
  } catch (error) {
    out.textContent = `Plan failed: ${error.message}`;
  }
}

async function prepareWizardStrata() {
  if (!window.confirm(
    "Prepare this model with Strata now? Strata will download any missing files (~15–75 GB depending on what is already present), prepare the trunk/pack (~17.4 GB), and then stop its server automatically."
  )) {
    return;
  }
  const btn = el("wizard-strata-prepare-btn");
  btn.disabled = true;
  btn.textContent = "Preparing with Strata…";
  try {
    const res = await request("/api/wizard/strata-prepare", {
      method: "POST",
      body: JSON.stringify({
        control_dir: el("wizard-strata-control-input").value.trim(),
        data_dir: el("wizard-strata-data-input").value.trim(),
        model_path: wizardState.discovered?.model_path || el("wizard-search-input").value.trim(),
        vision: Boolean(wizardState.discovered?.mmproj_path),
      }),
    });
    wizardState.discovered = res.discovered;
    toast("Strata preparation complete");
    await scanWizardFiles();
  } catch (error) {
    toast(error.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Download / Prepare with Strata";
  }
}

async function createWizardModel() {
  const disc = wizardState.discovered;
  if (!disc || !disc.model_path) {
    toast("Locate a valid GGUF model file first", true);
    return;
  }
  const selected = [...document.querySelectorAll('#wizard-profiles-list input[name="wizard-profile"]:checked')].map((n) => n.value);
  const btn = el("wizard-create-btn");
  btn.disabled = true;
  btn.textContent = "Creating…";
  try {
    const res = await request("/api/wizard/create", {
      method: "POST",
      body: JSON.stringify({
        model_path: disc.model_path,
        engine: wizardState.engine === "strata" && disc.strata?.ready ? "strata" : "llama.cpp",
        strata_control_dir: el("wizard-strata-control-input").value.trim(),
        name: el("wizard-card-name").value.trim() || disc.name,
        family: disc.family,
        alias: disc.alias,
        quant: disc.quant,
        ple_path: disc.ple_path || "",
        mmproj_path: disc.mmproj_path || "",
        strata: disc.strata?.ready ? disc.strata : null,
        selected_profiles: selected,
        is_moe_offload: Boolean(disc.is_qwen4 || /a\d+b/i.test(disc.name || "")),
      }),
    });
    state.catalog = res.catalog;
    wizardState.createdModel = res.model;
    renderFilters();
    renderCatalog();
    el("wizard-done-summary").innerHTML = `
      <strong>Created ${escapeHtml(res.model.group || res.model.name)}</strong>
      <p>Added ${escapeHtml(String(res.created_profiles))} ready-made profile(s). Primary profile: <code>${escapeHtml(res.model.mode || res.model.name)}</code>.</p>`;
    wizardState.step = 5;
    renderWizardStep();
    toast("Model card created");
  } catch (error) {
    toast(error.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Create model card";
  }
}

async function pollStatus() {
  try {
    const previousStatus = state.status.status;
    const previousId = state.status.id;
    state.status = await request("/api/status");
    renderStatus(previousStatus !== state.status.status || previousId !== state.status.id);
    el("connection-dot").classList.add("online");
    el("connection-label").textContent = "Online";
  } catch (error) {
    el("connection-dot").classList.remove("online");
    el("connection-label").textContent = "Disconnected";
  }
}

async function refreshLog() {
  try {
    const result = await request("/api/log?lines=180");
    el("log-path").textContent = result.file || "No model log yet";
    el("log-output").textContent = result.log || "Model output will appear here after launch.";
    el("log-output").scrollTop = el("log-output").scrollHeight;
  } catch (error) {
    el("log-output").textContent = error.message;
  }
}

function toggleLogPanel() {
  const panel = el("log-panel");
  const toggle = el("log-toggle");
  const collapsed = panel.classList.toggle("collapsed");
  toggle.setAttribute("aria-expanded", String(!collapsed));
  toggle.setAttribute("aria-label", collapsed ? "Show recent output" : "Hide recent output");
}

async function openDesktopApp(button) {
  const label = button.querySelector("strong");
  const appName = button.dataset.appName || "The app";
  button.disabled = true;
  label.textContent = "Opening…";
  try {
    await request(`/api/apps/${button.dataset.app}/open`, { method: "POST", body: "{}" });
    toast(`${appName} is opening on the PC`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    setTimeout(() => {
      button.disabled = false;
      label.textContent = "Open on PC";
    }, 1500);
  }
}

async function initialize() {
  try {
    const session = await request("/api/session");
    state.token = session.token;
    state.modelPort = session.model_port;
    state.servicesEnabled = session.openwebui_enabled;
    el("goose-open").classList.toggle("hidden", !session.goose_available);
    el("opencode-open").classList.toggle("hidden", !session.opencode_available);
    el("swampnet-open").classList.toggle("hidden", !session.swampnet_available);
    const appCards = [session.goose_available, session.opencode_available, session.swampnet_available].filter(Boolean).length;
    document.querySelector(".hero-button-row")?.classList.toggle("app-cards-1", appCards === 1);
    document.querySelector(".hero-button-row")?.classList.toggle("app-cards-2", appCards === 2);
    document.querySelector(".hero-button-row")?.classList.toggle("app-cards-3", appCards === 3);
    el("service-launcher").classList.toggle("hidden", !state.servicesEnabled);
    el("librechat-launcher").classList.toggle("hidden", !state.servicesEnabled);
    el("openwebui-link").href = session.openwebui_url;
    el("openwebui-direct-link").href = session.openwebui_url;
    el("librechat-link").href = session.librechat_url;
    el("librechat-direct-link").href = session.librechat_url;
    state.vaneEnabled = session.vane_enabled;
    state.hasCustomServices = Boolean(session.has_custom_services);
    el("vane-link").classList.toggle("hidden", !state.vaneEnabled);
    el("vane-link").href = session.vane_url;
    updateHeroRowLayout();
    state.performanceDefaults = session.performance_defaults;
    state.cacheTypes = session.cache_types;
    state.localFilePicker = Boolean(session.local_file_picker);
    state.serverBuilds = Array.isArray(session.server_builds) ? session.server_builds : [];
    fillServerBuildSelect(el("add-model-build"), "default");
    updateFilePickerAvailability();
    el("model-port-note").textContent = `One model at a time · llama-server :${state.modelPort}`;
    state.catalog = await request("/api/catalog");
    state.status = await request("/api/status");
    el("network-note").textContent = `Allowed: ${session.allowed_networks.join(" · ")}`;
    el("connection-dot").classList.add("online");
    el("connection-label").textContent = "Online";
    renderFilters();
    renderStatus();
    await refreshResources();
    await refreshServices();
    await refreshLog();
  } catch (error) {
    el("catalog").innerHTML = `<div class="empty-card">${escapeHtml(error.message)}</div>`;
    el("connection-label").textContent = "Unavailable";
    toast(error.message, true);
  }
}

el("search").addEventListener("input", (event) => {
  state.query = event.target.value.trim();
  renderCatalog();
});
function toggleServiceLauncher(launcherId, summaryId) {
  const launcher = el(launcherId);
  const willExpand = !launcher.classList.contains("expanded");
  document.querySelectorAll(".service-launcher.expanded").forEach((item) => item.classList.remove("expanded"));
  document.querySelectorAll(".service-menu-toggle").forEach((item) => item.setAttribute("aria-expanded", "false"));
  launcher.classList.toggle("expanded", willExpand);
  el(summaryId).setAttribute("aria-expanded", String(willExpand));
  const hero = document.querySelector(".hero");
  hero.classList.toggle("services-open", willExpand);
  hero.classList.toggle("librechat-service-open", willExpand && launcherId === "librechat-launcher");
}

el("services-summary").addEventListener("click", () => toggleServiceLauncher("service-launcher", "services-summary"));
el("librechat-summary").addEventListener("click", () => toggleServiceLauncher("librechat-launcher", "librechat-summary"));
document.querySelectorAll(".service-action").forEach((button) => {
  button.addEventListener("click", () => controlExternalService(button));
});
document.querySelectorAll(".app-launch-card").forEach((button) => {
  button.addEventListener("click", () => openDesktopApp(button));
});
el("restart-button").addEventListener("click", restartModel);
el("stop-button").addEventListener("click", stopModel);
el("easy-wizard-button").addEventListener("click", openEasyWizard);
el("easy-wizard-close").addEventListener("click", closeEasyWizard);
el("wizard-cancel-btn").addEventListener("click", closeEasyWizard);
el("wizard-done-close").addEventListener("click", closeEasyWizard);
el("easy-wizard-modal").addEventListener("click", (event) => {
  if (event.target === el("easy-wizard-modal")) closeEasyWizard();
});
el("wizard-choose-recommended").addEventListener("click", () => {
  wizardState.mode = "recommended";
  wizardState.step = 2;
  renderWizardStep();
});
el("wizard-choose-existing").addEventListener("click", () => {
  wizardState.mode = "existing";
  wizardState.step = 2;
  renderWizardStep();
});
document.querySelectorAll('input[name="wizard-engine"]').forEach((radio) => {
  radio.addEventListener("change", () => {
    wizardState.engine = radio.value;
    renderWizardStep();
  });
});
el("wizard-strata-control-browse").addEventListener("click", () => pickWizardPath("strata_control", "wizard-strata-control-input", saveWizardStrataConfig));
el("wizard-strata-control-save").addEventListener("click", saveWizardStrataConfig);
el("wizard-browse-gguf").addEventListener("click", () => pickWizardPath("model", "wizard-search-input", scanWizardFiles));
el("wizard-browse-folder").addEventListener("click", () => pickWizardPath("folder", "wizard-search-input", scanWizardFiles));
el("wizard-browse-strata-data").addEventListener("click", () => pickWizardPath("strata_data", "wizard-strata-data-input", scanWizardFiles));
el("wizard-scan-btn").addEventListener("click", scanWizardFiles);
el("wizard-strata-plan-btn").addEventListener("click", previewWizardStrataPlan);
el("wizard-strata-prepare-btn").addEventListener("click", prepareWizardStrata);
el("wizard-back-btn").addEventListener("click", () => {
  if (wizardState.step > 1) {
    wizardState.step -= 1;
    renderWizardStep();
  }
});
el("wizard-next-btn").addEventListener("click", async () => {
  if (wizardState.step === 2) {
    wizardState.step = 3;
    renderWizardStep();
    if (el("wizard-search-input").value.trim() || el("wizard-strata-data-input").value.trim()) {
      await scanWizardFiles();
    }
    return;
  }
  if (wizardState.step === 3) {
    if (!wizardState.discovered?.model_path) {
      if (el("wizard-search-input").value.trim()) {
        await scanWizardFiles();
      }
      if (!wizardState.discovered?.model_path) {
        toast("Choose or scan a GGUF model file first", true);
        return;
      }
    }
    if (wizardState.engine === "strata" && !wizardState.discovered?.strata?.ready) {
      wizardState.engine = "llama.cpp";
      toast("Strata prepared files weren't found — continuing with llama.cpp profiles");
      await scanWizardFiles();
    }
    wizardState.step = 4;
    renderWizardStep();
  }
});
el("wizard-create-btn").addEventListener("click", createWizardModel);
el("wizard-add-another").addEventListener("click", openEasyWizard);
el("wizard-launch-now").addEventListener("click", async () => {
  const created = wizardState.createdModel;
  closeEasyWizard();
  if (created?.id) {
    await launchModel(created.id);
  }
});
el("setup-guide-button").addEventListener("click", openSetupGuide);
el("setup-guide-close").addEventListener("click", closeSetupGuide);
el("setup-guide-done").addEventListener("click", closeSetupGuide);
el("setup-guide-open-add").addEventListener("click", () => {
  closeSetupGuide();
  openAddModel();
});
el("setup-guide-modal").addEventListener("click", (event) => {
  if (event.target === el("setup-guide-modal")) closeSetupGuide();
});
document.querySelectorAll(".guide-tab").forEach((tab) => {
  tab.addEventListener("click", () => switchGuideTab(tab.dataset.guideTab));
});
function syncArchetypeHighlight() {
  const params = el("advisor-params").value.trim();
  const active = el("advisor-active").value.trim();
  const ctx = el("advisor-context").value.trim();
  document.querySelectorAll(".advisor-archetype").forEach((button) => {
    const matches = (button.dataset.params || "") === params
      && (button.dataset.active || "") === active
      && (button.dataset.context || "") === ctx;
    button.classList.toggle("active", matches);
  });
}

document.querySelectorAll(".advisor-archetype").forEach((button) => {
  button.addEventListener("click", () => {
    el("advisor-params").value = button.dataset.params || "9";
    el("advisor-active").value = button.dataset.active || "";
    el("advisor-context").value = button.dataset.context || "32768";
    syncArchetypeHighlight();
    refreshAdvisor();
  });
});
for (const inputId of ["advisor-params", "advisor-active", "advisor-context"]) {
  el(inputId).addEventListener("input", syncArchetypeHighlight);
}
el("advisor-calc-form").addEventListener("submit", (event) => {
  event.preventDefault();
  syncArchetypeHighlight();
  refreshAdvisor();
});
syncArchetypeHighlight();
el("log-toggle").addEventListener("click", toggleLogPanel);
el("refresh-log").addEventListener("click", refreshLog);
el("group-model-form").addEventListener("submit", saveModelGroup);
el("group-model-close").addEventListener("click", closeGroupModel);
el("group-model-cancel").addEventListener("click", closeGroupModel);
el("group-model-modal").addEventListener("click", (event) => {
  if (event.target === el("group-model-modal")) closeGroupModel();
});
el("remove-model-close").addEventListener("click", closeRemoveModel);
el("remove-model-cancel").addEventListener("click", closeRemoveModel);
el("remove-model-confirm").addEventListener("click", confirmRemoveModel);
el("remove-model-modal").addEventListener("click", (event) => {
  if (event.target === el("remove-model-modal")) closeRemoveModel();
});
el("preset-save-close").addEventListener("click", closePresetSave);
el("preset-save-cancel").addEventListener("click", closePresetSave);
el("preset-overwrite").addEventListener("click", () => savePreset("overwrite"));
el("preset-save-new").addEventListener("click", () => savePreset("new"));
el("preset-save-modal").addEventListener("click", (event) => {
  if (event.target === el("preset-save-modal")) closePresetSave();
});
el("add-model-button").addEventListener("click", openAddModel);
el("add-model-form").addEventListener("submit", submitAddModel);
el("browse-model-gguf").addEventListener("click", () => browseForGguf("model"));
el("browse-projector-gguf").addEventListener("click", () => browseForGguf("projector"));
el("browse-ple-gguf").addEventListener("click", () => browseForGguf("ple"));
el("add-model-form").elements.namedItem("model_path").addEventListener("change", handleModelPathChange);
el("add-model-form").elements.namedItem("mmproj_path").addEventListener("change", () => {
  refreshPresetMatch();
  refreshGgufInspect();
});
el("add-model-form").elements.namedItem("ple_path").addEventListener("change", refreshGgufInspect);
el("add-model-form").elements.namedItem("name").addEventListener("change", refreshPresetMatch);
el("add-model-close").addEventListener("click", closeAddModel);
el("add-model-cancel").addEventListener("click", closeAddModel);
el("add-model-modal").addEventListener("click", (event) => {
  if (event.target === el("add-model-modal")) closeAddModel();
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (!el("setup-guide-modal").classList.contains("hidden")) closeSetupGuide();
  if (!el("group-model-modal").classList.contains("hidden")) closeGroupModel();
  if (!el("remove-model-modal").classList.contains("hidden")) closeRemoveModel();
  if (!el("preset-save-modal").classList.contains("hidden")) closePresetSave();
  if (!el("add-model-modal").classList.contains("hidden")) closeAddModel();
});

initialize();
setInterval(pollStatus, 2500);
setInterval(refreshServices, 5000);
setInterval(refreshResources, 5000);
setInterval(() => {
  if (state.status.status === "running") refreshLog();
}, 5000);
