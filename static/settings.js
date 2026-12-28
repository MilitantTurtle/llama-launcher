let settingsToken = "";
let toastTimer;
let initialLlamaMayhem = false;

const el = (id) => document.getElementById(id);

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
  if (settingsToken && options.method === "POST") headers["X-Launcher-Token"] = settingsToken;
  const response = await fetch(path, { ...options, headers, cache: "no-store" });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function updatePreview(linkId, value) {
  const address = value.trim();
  el(linkId).href = address.includes("://") ? address : `http://${address}`;
}

async function initializeSettings() {
  try {
    const session = await request("/api/session");
    settingsToken = session.token;
    const settings = await request("/api/settings");
    el("settings-openwebui-enabled").checked = settings.openwebui_enabled;
    el("settings-openwebui-root").value = settings.openwebui_root;
    el("settings-openwebui").value = settings.openwebui_url;
    el("settings-openterminal").value = settings.openterminal_url;
    el("settings-librechat-root").value = settings.librechat_root;
    el("settings-librechat").value = settings.librechat_url;
    el("settings-vane-enabled").checked = settings.vane_enabled;
    el("settings-vane").value = settings.vane_url;
    el("settings-llama-server").value = settings.llama_server_executable;
    el("settings-llama-mayhem").checked = settings.llama_mayhem;
    el("settings-opencode-sync").checked = Boolean(settings.opencode_sync);
    el("settings-opencode-config").value = settings.opencode_config_path || "";
    el("settings-opencode-app").value = settings.opencode_app_path || "";
    initialLlamaMayhem = settings.llama_mayhem;
    el("settings-file").textContent = settings.settings_file;
    updatePreview("settings-openwebui-preview", settings.openwebui_url);
    updatePreview("settings-librechat-preview", settings.librechat_url);
    updatePreview("settings-vane-preview", settings.vane_url);
    el("settings-connection-dot").classList.add("online");
    el("settings-connection-label").textContent = "Online";
    await refreshUpdateInfo();
  } catch (error) {
    el("settings-connection-label").textContent = "Unavailable";
    toast(error.message, true);
  }
}

el("settings-openwebui").addEventListener("input", (event) => updatePreview("settings-openwebui-preview", event.target.value));
el("settings-librechat").addEventListener("input", (event) => updatePreview("settings-librechat-preview", event.target.value));
el("settings-vane").addEventListener("input", (event) => updatePreview("settings-vane-preview", event.target.value));
el("settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = el("settings-submit");
  submit.disabled = true;
  const llamaMayhem = el("settings-llama-mayhem").checked;
  if (llamaMayhem && !initialLlamaMayhem && !window.confirm(
    "Enable Llama Mayhem? Launchpad may forcibly terminate processes it did not start."
  )) {
    submit.disabled = false;
    return;
  }
  try {
    const settings = await request("/api/settings", {
      method: "POST",
      body: JSON.stringify({
        openwebui_enabled: el("settings-openwebui-enabled").checked,
        openwebui_root: el("settings-openwebui-root").value.trim(),
        openwebui_url: el("settings-openwebui").value.trim(),
        openterminal_url: el("settings-openterminal").value.trim(),
        librechat_root: el("settings-librechat-root").value.trim(),
        librechat_url: el("settings-librechat").value.trim(),
        vane_enabled: el("settings-vane-enabled").checked,
        vane_url: el("settings-vane").value.trim(),
        llama_server_executable: el("settings-llama-server").value.trim(),
        llama_mayhem: llamaMayhem,
        opencode_sync: el("settings-opencode-sync").checked,
        opencode_config_path: el("settings-opencode-config").value.trim(),
        opencode_app_path: el("settings-opencode-app").value.trim(),
      }),
    });
    el("settings-openwebui-enabled").checked = settings.openwebui_enabled;
    el("settings-openwebui-root").value = settings.openwebui_root;
    el("settings-openwebui").value = settings.openwebui_url;
    el("settings-openterminal").value = settings.openterminal_url;
    el("settings-librechat-root").value = settings.librechat_root;
    el("settings-librechat").value = settings.librechat_url;
    el("settings-vane-enabled").checked = settings.vane_enabled;
    el("settings-vane").value = settings.vane_url;
    el("settings-llama-server").value = settings.llama_server_executable;
    el("settings-llama-mayhem").checked = settings.llama_mayhem;
    el("settings-opencode-sync").checked = Boolean(settings.opencode_sync);
    el("settings-opencode-config").value = settings.opencode_config_path || "";
    el("settings-opencode-app").value = settings.opencode_app_path || "";
    initialLlamaMayhem = settings.llama_mayhem;
    el("settings-file").textContent = settings.settings_file;
    updatePreview("settings-openwebui-preview", settings.openwebui_url);
    updatePreview("settings-librechat-preview", settings.librechat_url);
    updatePreview("settings-vane-preview", settings.vane_url);
    toast("Settings saved");
  } catch (error) {
    toast(error.message, true);
  } finally {
    submit.disabled = false;
  }
});

function renderUpdateInfo(info) {
  if (!info) return;
  const ver = `v${info.current || "1.0.0"}` + (info.local_commit ? ` (${info.local_commit}, ${info.install_mode})` : ` (${info.install_mode || "zip"})`);
  el("update-current-version").textContent = `Installed: ${ver}`;
  el("update-status-message").textContent = info.msg || "Click Check for updates to query GitHub.";
  if (info.url) el("update-github-link").href = info.url;
  const canInstall = info.state === "available";
  el("update-install-button").classList.toggle("hidden", !canInstall);
}

async function refreshUpdateInfo() {
  try {
    renderUpdateInfo(await request("/api/update"));
  } catch (error) {
    el("update-status-message").textContent = error.message;
  }
}

el("update-check-button")?.addEventListener("click", async () => {
  const btn = el("update-check-button");
  btn.disabled = true;
  el("update-status-message").textContent = "Checking GitHub…";
  try {
    const info = await request("/api/update/check", { method: "POST", body: "{}" });
    renderUpdateInfo(info);
    toast(info.msg || "Checked GitHub");
  } catch (error) {
    toast(error.message, true);
  } finally {
    btn.disabled = false;
  }
});

el("update-install-button")?.addEventListener("click", async () => {
  if (!window.confirm("Apply the latest GitHub update now? Local config.json, models.json, and settings.json will be preserved.")) {
    return;
  }
  const btn = el("update-install-button");
  btn.disabled = true;
  el("update-status-message").textContent = "Updating from GitHub…";
  try {
    const info = await request("/api/update/install", { method: "POST", body: "{}" });
    renderUpdateInfo(info);
    toast(info.msg || "Update applied — restart Launchpad");
  } catch (error) {
    toast(error.message, true);
  } finally {
    btn.disabled = false;
  }
});

initializeSettings();
