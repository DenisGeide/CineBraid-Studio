const STAGES = [
  ["analysis", "Музыка"], ["storyboard", "Раскадровка"], ["images", "Gemini"],
  ["watermark", "ComfyUI"], ["motion", "Движение"], ["video", "Runway"], ["montage", "Монтаж"]
];

const app = {
  projectId: null, state: null, projects: [], timer: null, geminiStatus: null,
  developmentDirty: false, renderedProjectId: null, deleteProjectId: null, deleteStep: 1,
  clockTimer: null, lastServerResponseAt: null, lastRefreshError: null, refreshing: false,
  queue: null, queueSignature: "", queueRefreshing: false, runSelection: null,
  vibeSuggestions: [], vibeSuggestionAbort: null, vibeTouched: false,
  vibeRecorder: null, vibeStream: null, vibeChunks: [], vibeRecordingStartedAt: null,
  vibeRecordingTimer: null, vibeTranscribing: false
};
const STYLE_LABELS = {
  auto: "Выбор режиссёра", cinematic_realism: "Кинореализм", vibrant_pop: "Красочный поп",
  animation: "Анимация", neo_noir: "Неонуар", dreamlike: "Сюрреализм",
  documentary: "Документальный", retro_film: "Ретро-плёнка"
};
const $ = (selector) => document.querySelector(selector);

document.addEventListener("DOMContentLoaded", async () => {
  bindActions();
  renderThemeToggle();
  await Promise.all([loadProjects(), loadSystem(), loadQueue(true)]);
  window.lucide?.createIcons();
  app.timer = setInterval(() => {
    refreshCurrent();
    loadQueue();
    loadSystem();
  }, 2000);
  app.clockTimer = setInterval(updateLiveClock, 1000);
});

function bindActions() {
  ["#new-project", "#empty-create"].forEach(id => $(id).addEventListener("click", openDialog));
  $("#theme-toggle").addEventListener("click", toggleTheme);
  $("#close-dialog").addEventListener("click", closeDialog);
  $("#cancel-dialog").addEventListener("click", closeDialog);
  $("#close-delete-dialog").addEventListener("click", closeDeleteDialog);
  $("#cancel-delete").addEventListener("click", closeDeleteDialog);
  $("#confirm-delete").addEventListener("click", confirmProjectDeletion);
  $("#close-run-dialog").addEventListener("click", closeRunDialog);
  $("#cancel-run-dialog").addEventListener("click", closeRunDialog);
  $("#run-form").addEventListener("submit", confirmQueueLaunch);
  $("#run-options").addEventListener("change", updateRunSelection);
  $("#refresh-projects").addEventListener("click", loadProjects);
  $("#project-form").addEventListener("submit", createProject);
  $("[name='audio']").addEventListener("change", analyzeSelectedSongVibe);
  $("#vibe-refresh").addEventListener("click", analyzeSelectedSongVibe);
  $("#vibe-record").addEventListener("click", toggleVibeRecording);
  $("#vibe-input").addEventListener("input", () => {
    app.vibeTouched = true;
    renderVibeSuggestions();
  });
  $("#vibe-suggestions").addEventListener("click", event => {
    const button = event.target.closest("[data-vibe-index]");
    if (button) applyVibeSuggestion(Number(button.dataset.vibeIndex));
  });
  $("#run-project").addEventListener("click", runPrimaryAction);
  $("#stop-project").addEventListener("click", () => projectAction("stop"));
  $("#queue-run-all").addEventListener("click", runAllProjects);
  $("#queue-menu-toggle").addEventListener("click", event => {
    event.stopPropagation();
    toggleQueuePopover();
  });
  $("#queue-popover").addEventListener("click", event => event.stopPropagation());
  $("#queue-pause").addEventListener("click", toggleQueuePause);
  $("#queue-clear").addEventListener("click", clearWaitingQueue);
  document.addEventListener("click", () => setQueuePopover(false));
  $("#open-root").addEventListener("click", () => openFolder("root"));
  $("#open-images").addEventListener("click", () => openFolder("images"));
  $("#open-output").addEventListener("click", () => openFolder("output"));
  $("#open-logs").addEventListener("click", () => openFolder("logs"));
  $("#gemini-login").addEventListener("click", loginGemini);
  $("#save-development").addEventListener("click", async () => {
    try { await saveDevelopment(true); } catch (error) { toast(error.message); }
  });
  $("#next-storyboard").addEventListener("click", nextStoryboard);
  ["#brief-editor", "#lyrics-editor"].forEach(selector =>
    $(selector).addEventListener("input", () => { app.developmentDirty = true; }));
  bindRange("variation", "#variation-value");
  bindRange("edit_dynamics", "#dynamics-value");
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try { message = (await response.json()).detail || message; } catch (_) {}
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

async function loadProjects(selectNewest = false) {
  try {
    app.projects = await api("/api/projects");
    renderProjects();
    renderQueue();
    if (!app.projects.length) clearCurrentProject();
    else if (selectNewest || !app.projects.some(item => item.id === app.projectId)) {
      await selectProject(app.projects[0].id);
    }
  } catch (error) { toast(error.message); }
}

async function loadSystem() {
  try {
    const system = await api("/api/system");
    const login = system.gemini_login || {};
    const loginStatus = login.status || "idle";
    const items = [
      ["Codex", system.codex], ["Gemini", system.gemini_profile],
      ["ComfyUI", system.comfy], ["Syntx", system.syntx_profile]
    ];
    $("#system-status").innerHTML = items.map(([name, ready]) =>
      `<span class="system-item"><i class="system-dot ${ready ? "ready" : ""}"></i>${name}</span>`
    ).join("");
    const button = $("#gemini-login");
    const labels = {opening: "Gemini...", waiting: "Edge открыт", verifying: "Проверка..."};
    button.querySelector("span").textContent = labels[loginStatus] || "Gemini";
    button.disabled = loginStatus === "opening" || loginStatus === "verifying";
    button.title = login.message || "Вход в Gemini";
    if (app.geminiStatus && app.geminiStatus !== loginStatus &&
        ["waiting", "ready", "failed", "timeout"].includes(loginStatus)) {
      toast(login.message);
    }
    app.geminiStatus = loginStatus;
  } catch (_) {}
}

async function loadQueue(initial = false) {
  if (app.queueRefreshing) return;
  app.queueRefreshing = true;
  try {
    const queue = await api("/api/queue");
    const signature = JSON.stringify({
      paused: queue.paused,
      pauseReason: queue.pause_reason || "",
      active: queue.active?.project_id || null,
      pending: (queue.pending || []).map(item => item.project_id)
    });
    const changed = app.queueSignature && app.queueSignature !== signature;
    app.queue = queue;
    app.queueSignature = signature;
    renderQueue();
    if (changed && !initial) await loadProjects();
  } catch (_) {
  } finally {
    app.queueRefreshing = false;
  }
}

function renderQueue() {
  const queue = app.queue || {paused: false, active: null, pending: [], total: 0};
  const active = queue.active;
  const pending = queue.pending || [];
  const count = $("#queue-count");
  count.textContent = queue.total || 0;
  count.hidden = !queue.total;
  $("#queue-run-all").disabled = !app.projects.length && !queue.total;

  const icon = $("#queue-state-icon");
  icon.classList.toggle("running", Boolean(active) && !queue.paused);
  icon.innerHTML = `<i data-lucide="${queue.paused ? "pause" : active ? "loader-circle" : pending.length ? "list-ordered" : "list-ordered"}"></i>`;
  const automaticPause = Boolean(queue.paused && queue.pause_reason && queue.pause_reason !== "Paused by user");
  $("#queue-title").textContent = queue.paused
    ? (automaticPause ? "Очередь ждёт проверки" : active ? "Пауза после текущего" : "Очередь на паузе")
    : active ? "Очередь выполняется" : pending.length ? "Очередь готова" : "Очередь пуста";
  $("#queue-summary").textContent = automaticPause
    ? "Системная ошибка повторилась. Место продолжения сохранено"
    : active
      ? `После текущего проекта ожидают: ${pending.length}`
      : pending.length ? `Ожидают запуска: ${pending.length}` : "Проекты можно запускать по одному или все сразу";
  $("#queue-summary").title = automaticPause ? queue.pause_reason : "";

  const current = $("#queue-current");
  current.hidden = !active;
  if (active) {
    current.innerHTML = `<strong>${esc(active.title)}</strong><span>Сейчас · ${queueModeLabel(active)}</span>`;
  }
  const pause = $("#queue-pause");
  pause.disabled = !queue.total;
  pause.innerHTML = queue.paused
    ? `<i data-lucide="play"></i><span>Продолжить очередь</span>`
    : `<i data-lucide="pause"></i><span>Пауза после текущего</span>`;
  $("#queue-clear").disabled = !pending.length;
  window.lucide?.createIcons();
}

function toggleQueuePopover() {
  setQueuePopover($("#queue-popover").hidden);
}

function setQueuePopover(open) {
  $("#queue-popover").hidden = !open;
  $("#queue-menu-toggle").setAttribute("aria-expanded", String(open));
}

async function runAllProjects() {
  const button = $("#queue-run-all");
  button.disabled = true;
  try {
    const result = await api("/api/queue/run-all", {method: "POST"});
    const added = result.added?.length || 0;
    toast(added ? `В очередь добавлено проектов: ${added}` : "Все доступные проекты уже в очереди или готовы");
    await Promise.all([loadQueue(true), loadProjects()]);
    if (app.projectId) await refreshCurrent();
  } catch (error) { toast(error.message); }
  finally { button.disabled = false; }
}

async function toggleQueuePause() {
  const action = app.queue?.paused ? "resume" : "pause";
  try {
    app.queue = await api(`/api/queue/${action}`, {method: "POST"});
    renderQueue();
    toast(action === "pause" ? "После текущего проекта очередь остановится" : "Очередь продолжена");
  } catch (error) { toast(error.message); }
}

async function clearWaitingQueue() {
  try {
    const result = await api("/api/queue", {method: "DELETE"});
    toast(`Убрано из очереди: ${result.removed?.length || 0}`);
    await Promise.all([loadQueue(true), loadProjects()]);
    if (app.projectId) await refreshCurrent();
  } catch (error) { toast(error.message); }
}

function renderProjects() {
  const pendingCount = app.queue?.pending?.length || 0;
  const orderedProjects = app.projects
    .map((project, index) => ({project, index}))
    .sort((left, right) => {
      const group = item => item.project.queue
        ? 0
        : (item.project.completed || item.project.status === "completed" ? 2 : 1);
      const groupDifference = group(left) - group(right);
      if (groupDifference) return groupDifference;
      if (group(left) === 0) {
        return Number(left.project.queue?.position || 0) - Number(right.project.queue?.position || 0);
      }
      return left.index - right.index;
    })
    .map(item => item.project);
  $("#project-list").innerHTML = orderedProjects.length ? orderedProjects.map(project => {
    const queue = project.queue;
    const completed = Boolean(project.completed || project.status === "completed");
    const running = project.running || queue?.status === "active";
    const action = running
      ? `<span class="project-running" title="Проект выполняется" aria-label="Проект выполняется"><i data-lucide="loader-circle"></i></span>`
      : queue?.status === "pending"
        ? `<div class="project-queue-actions">
            <button class="queue-order-button" data-queue-move-id="${esc(project.id)}" data-direction="up" title="Поднять в очереди" aria-label="Поднять ${esc(project.title)} в очереди" ${queue.position <= 1 ? "disabled" : ""}><i data-lucide="chevron-up"></i></button>
            <button class="queue-order-button" data-queue-move-id="${esc(project.id)}" data-direction="down" title="Опустить в очереди" aria-label="Опустить ${esc(project.title)} в очереди" ${queue.position >= pendingCount ? "disabled" : ""}><i data-lucide="chevron-down"></i></button>
            <button class="project-dequeue" data-dequeue-id="${esc(project.id)}" title="Убрать из очереди, позиция ${queue.position}" aria-label="Убрать ${esc(project.title)} из очереди"><i data-lucide="list-x"></i></button>
          </div>`
      : completed
        ? `<div class="project-completed-actions">
            <span class="project-completed" title="Проект полностью готов" aria-label="Проект полностью готов"><i data-lucide="circle-check-big"></i></span>
            <button class="project-delete" data-delete-id="${esc(project.id)}" title="Удалить клип" aria-label="Удалить ${esc(project.title)}"><i data-lucide="trash-2"></i></button>
          </div>`
      : `<button class="project-delete" data-delete-id="${esc(project.id)}" title="Удалить клип" aria-label="Удалить ${esc(project.title)}"><i data-lucide="trash-2"></i></button>`;
    const queueText = queue?.status === "active" ? "Сейчас выполняется" : queue?.status === "pending" ? `Очередь #${queue.position}` : completed ? "Готово" : statusLabel(project.status);
    return `<div class="project-list-row ${project.id === app.projectId ? "active" : ""} ${queue ? "queued" : ""} ${completed ? "completed" : ""}">
      <button class="project-item" data-id="${esc(project.id)}">
        <strong>${esc(project.title)}</strong><span>${esc(project.prefix)} · ${queueText}</span>
      </button>${action}
    </div>`;
  }).join("") : `<div class="project-empty">Нет проектов</div>`;
  document.querySelectorAll(".project-item[data-id]").forEach(button =>
    button.addEventListener("click", () => selectProject(button.dataset.id)));
  document.querySelectorAll(".project-delete[data-delete-id]").forEach(button =>
    button.addEventListener("click", () => openDeleteDialog(button.dataset.deleteId)));
  document.querySelectorAll(".project-dequeue[data-dequeue-id]").forEach(button =>
    button.addEventListener("click", () => dequeueProject(button.dataset.dequeueId)));
  document.querySelectorAll(".queue-order-button[data-queue-move-id]").forEach(button =>
    button.addEventListener("click", () => moveQueuedProject(
      button.dataset.queueMoveId,
      button.dataset.direction,
      button,
    )));
  window.lucide?.createIcons();
}

async function moveQueuedProject(projectId, direction, button) {
  if (!projectId || !["up", "down"].includes(direction)) return;
  button.disabled = true;
  try {
    try {
      const result = await api(`/api/queue/projects/${encodeURIComponent(projectId)}/move`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({direction})
      });
      app.queue = result.queue || await api("/api/queue");
    } catch (error) {
      if (error.status !== 404 && error.status !== 405) throw error;
      app.queue = await moveQueueWithLegacyApi(projectId, direction);
    }
    await loadProjects();
    renderQueue();
    toast(direction === "up" ? "Проект поднят в очереди" : "Проект опущен в очереди");
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

async function moveQueueWithLegacyApi(projectId, direction) {
  const before = await api("/api/queue");
  const pending = [...(before.pending || [])];
  const index = pending.findIndex(item => item.project_id === projectId);
  const target = direction === "up" ? index - 1 : index + 1;
  if (index < 0 || target < 0 || target >= pending.length) return before;
  [pending[index], pending[target]] = [pending[target], pending[index]];
  const wasPaused = Boolean(before.paused);
  if (!wasPaused) await api("/api/queue/pause", {method: "POST"});
  let reorderError = null;
  try {
    for (const item of before.pending || []) {
      await api(`/api/queue/projects/${encodeURIComponent(item.project_id)}`, {method: "DELETE"});
    }
    for (const item of pending) {
      await api(`/api/queue/projects/${encodeURIComponent(item.project_id)}`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({mode: item.mode, stage: item.stage || null})
      });
    }
  } catch (error) {
    reorderError = error;
    const current = await api("/api/queue");
    const present = new Set((current.pending || []).map(item => item.project_id));
    for (const item of pending) {
      if (present.has(item.project_id)) continue;
      try {
        await api(`/api/queue/projects/${encodeURIComponent(item.project_id)}`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({mode: item.mode, stage: item.stage || null})
        });
      } catch (_) {}
    }
  } finally {
    if (!wasPaused) await api("/api/queue/resume", {method: "POST"});
  }
  if (reorderError) throw reorderError;
  return api("/api/queue");
}

function clearCurrentProject() {
  app.projectId = null;
  app.state = null;
  app.developmentDirty = false;
  app.renderedProjectId = null;
  $("#project-view").hidden = true;
  $("#empty-state").hidden = false;
  renderProjects();
}

async function selectProject(projectId) {
  app.projectId = projectId;
  app.developmentDirty = false;
  app.renderedProjectId = null;
  renderProjects();
  await refreshCurrent();
}

async function refreshCurrent() {
  if (!app.projectId || app.refreshing) return;
  const requestedProjectId = app.projectId;
  app.refreshing = true;
  try {
    const state = await api(`/api/projects/${encodeURIComponent(requestedProjectId)}`);
    if (app.projectId !== requestedProjectId) return;
    app.state = state;
    app.lastServerResponseAt = Date.now();
    app.lastRefreshError = null;
    renderState();
    if (app.projects.find(item => item.id === app.projectId)?.status !== app.state.status) loadProjects();
  } catch (error) {
    if (error.status === 404) {
      await loadProjects();
      return;
    }
    if (app.lastRefreshError !== error.message) toast(error.message);
    app.lastRefreshError = error.message;
    updateLiveClock();
  } finally { app.refreshing = false; }
}

function renderState() {
  const state = app.state;
  $("#empty-state").hidden = true;
  $("#project-view").hidden = false;
  $("#project-title").textContent = state.title;
  const settings = state.settings || {};
  $("#project-prefix").textContent = `${state.prefix} · ${settings.aspect_ratio || "16:9"} · ${styleLabel(settings.style)}`;
  $("#metric-status").textContent = statusLabel(state.status);
  const scenes = state.scenes || [];
  const imageCount = scenes.filter(item => item.watermark_status === "completed").length;
  const videoCount = scenes.filter(item => item.video_status === "completed").length;
  $("#metric-scenes").textContent = scenes.length;
  $("#metric-images").textContent = `${imageCount}/${scenes.length}`;
  $("#metric-videos").textContent = `${videoCount}/${scenes.length}`;
  $("#metric-duration").textContent = formatDuration(state.analysis?.duration || 0);
  $("#scene-summary").textContent = scenes.length ? `${scenes.length} кадров · ${formatDuration(state.analysis?.duration || 0)}` : "Ожидает анализа";
  const queueItem = state.queue;
  const busy = Boolean(state.running || queueItem);
  $("#activity-state").textContent = state.running ? "Выполняется" :
    queueItem?.status === "pending" ? `В очереди #${queueItem.position}` : statusLabel(state.status);
  const analysisDone = state.stages.analysis.status === "completed";
  const storyboardDone = state.stages.storyboard.status === "completed";
  $("#run-project span").textContent = "Запуск";
  $("#run-project").disabled = busy;
  $("#stop-project").disabled = !busy;
  $("#stop-project span").textContent = queueItem?.status === "pending" ? "Убрать" : "Стоп";
  renderLiveMonitor(state);
  renderDevelopment(state);
  renderStages(state);
  renderScenes(state);
  renderEvents(state.events || []);
  window.lucide?.createIcons();
}

function renderLiveMonitor(state) {
  const monitor = $("#live-monitor");
  const active = currentRunningStage(state);
  if (!active) {
    if (!state.queue) {
      monitor.hidden = true;
      return;
    }
    monitor.hidden = false;
    monitor.classList.add("queue-waiting");
    monitor.classList.remove("indeterminate");
    monitor.dataset.stage = "queue";
    monitor.querySelector(".live-spinner").innerHTML = `<i data-lucide="${app.queue?.paused ? "pause" : "clock-3"}"></i>`;
    monitor.querySelector(".live-kicker").textContent = "Статус очереди";
    const starting = state.queue.status === "active";
    const ahead = starting ? 0 : Math.max(0, (app.queue?.active ? 1 : 0) + state.queue.position - 1);
    $("#live-stage").textContent = starting ? "Проект запускается" : app.queue?.paused ? "Очередь на паузе" : "Ожидает запуска";
    $("#live-message").textContent = starting ? "Диспетчер передаёт проект первому этапу" : `Перед проектом: ${ahead}`;
    $("#live-progress-value").textContent = starting ? "Сейчас" : `#${state.queue.position}`;
    const total = Math.max(1, Number(app.queue?.total || state.queue.position));
    $("#live-progress-fill").style.width = `${Math.max(6, 100 / total)}%`;
    updateLiveClock();
    window.lucide?.createIcons();
    return;
  }
  const [stageKey, item] = active;
  const stageLabel = Object.fromEntries(STAGES)[stageKey] || stageKey;
  const total = Number(item.total || 0);
  const completed = Number(item.completed || 0);
  const percent = total ? Math.min(100, completed / total * 100) : 0;
  monitor.hidden = false;
  monitor.classList.remove("queue-waiting");
  monitor.querySelector(".live-spinner").innerHTML = `<i data-lucide="loader-circle"></i>`;
  monitor.querySelector(".live-kicker").textContent = "Сейчас выполняется";
  monitor.classList.toggle("indeterminate", !total);
  monitor.dataset.stage = stageKey;
  $("#live-stage").textContent = stageLabel;
  $("#live-message").textContent = liveStageMessage(stageKey, item);
  $("#live-progress-value").textContent = total ? `${completed} / ${total}` : livePhaseLabel(stageKey);
  $("#live-progress-fill").style.width = `${percent}%`;
  updateLiveClock();
}

function currentRunningStage(state) {
  const stages = state?.stages || {};
  const current = state?.current_stage;
  if (current && stages[current]?.status === "running") return [current, stages[current]];
  return STAGES.map(([key]) => [key, stages[key]]).find(([, item]) => item?.status === "running") || null;
}

function updateLiveClock() {
  const monitor = $("#live-monitor");
  if (!monitor || monitor.hidden || !app.state) return;
  const active = currentRunningStage(app.state);
  const now = Date.now();
  const item = active?.[1];
  const startedAt = Date.parse(item?.started_at || app.state.queue?.queued_at || app.state.updated_at || "");
  const stageUpdatedAt = Date.parse(app.state.updated_at || "");
  $("#live-elapsed").textContent = Number.isFinite(startedAt) ? formatElapsed(now - startedAt) : "0:00";
  $("#live-update-age").textContent = active && Number.isFinite(stageUpdatedAt) ? formatAge(now - stageUpdatedAt) : "ожидание";

  const heartbeat = $("#live-heartbeat");
  const responseAge = app.lastServerResponseAt ? Math.max(0, now - app.lastServerResponseAt) : Infinity;
  const stale = responseAge > 10_000 || Boolean(app.lastRefreshError);
  heartbeat.classList.toggle("stale", stale);
  $("#live-heartbeat-text").textContent = stale
    ? (app.lastRefreshError ? "Нет ответа панели" : `Ответ ${formatAge(responseAge)}`)
    : "Панель отвечает";
}

function liveStageMessage(stageKey, item) {
  const raw = String(item?.message || "").trim();
  if (!raw || raw === "Starting") {
    return ({
      analysis: "Проверяю музыку и подготавливаю концепцию",
      storyboard: "Codex собирает визуальную библию и монтажный план",
      images: "Gemini готовится к созданию следующего кадра",
      watermark: "ComfyUI готовится к обработке следующего изображения",
      motion: "Подготавливаю движения камеры и объектов",
      video: "Syntx и Runway готовятся к следующему видеошоту",
      montage: "FFmpeg готовится к сборке ролика"
    })[stageKey] || "Запускаю этап";
  }
  const scenes = raw.match(/^Created (\d+) of (\d+) scenes$/);
  if (scenes) {
    const completed = Number(scenes[1]);
    const total = Number(scenes[2]);
    return completed < total
      ? `Создано ${completed} из ${total}. Codex готовит следующую группу сцен`
      : `Создано сцен: ${completed} из ${total}`;
  }
  const prompts = raw.match(/^Created (\d+) of (\d+) motion prompts$/);
  if (prompts) return `Подготовлено движений: ${prompts[1]} из ${prompts[2]}`;
  return stageMessage(item);
}

function livePhaseLabel(stageKey) {
  return ({
    analysis: "Анализ",
    storyboard: "Структура и стиль",
    images: "Подготовка Gemini",
    watermark: "Подготовка ComfyUI",
    motion: "Анализ кадров",
    video: "Подготовка Runway",
    montage: "Подготовка монтажа"
  })[stageKey] || "Подготовка";
}

function requiresIntentRebuild(state) {
  const bible = state.visual_bible || {};
  return Boolean(
    state.settings?.anti_slop !== false &&
    Object.keys(bible).length &&
    Number(bible.intent_contract_version || 0) < 4
  );
}

function renderDevelopment(state) {
  const analysis = state.analysis || {};
  const analysisStage = state.stages.analysis;
  const storyboardStage = state.stages.storyboard;
  const analysisDone = analysisStage.status === "completed";
  const storyboardDone = storyboardStage.status === "completed";
  const busy = Boolean(state.running || state.queue);
  const content = state.content || {};
  const audio = $("#source-audio");
  const audioPath = state.inputs?.audio;
  const audioUrl = audioPath ? `/api/projects/${encodeURIComponent(state.id)}/media?path=${encodeURIComponent(audioPath)}` : "";
  if (audio.dataset.src !== audioUrl) {
    audio.src = audioUrl;
    audio.dataset.src = audioUrl;
  }
  $("#audio-title").textContent = state.title;
  const bpm = analysis.bpm ? ` · ${Math.round(analysis.bpm)} BPM` : "";
  $("#audio-meta").textContent = `${formatDuration(analysis.duration || 0)}${bpm}`;
  const subject = state.development?.primary_subject;
  const coverage = state.development?.recognizable_subject_percent;
  const staleIntent = requiresIntentRebuild(state);
  $("#development-status").textContent = staleIntent
    ? "Старая режиссёрская логика · нужен полный запуск"
    : analysisDone
      ? (subject ? `Главный объект: ${subject} · узнаваемость не ниже ${Math.round(Number(coverage || 0))}%` : "Готово к раскадровке")
      : (analysisStage.message || statusLabel(analysisStage.status));

  if (!app.developmentDirty || app.renderedProjectId !== state.id) {
    $("#brief-editor").value = content.brief || state.development?.treatment_text || "";
    $("#lyrics-editor").value = content.lyrics || "";
    app.renderedProjectId = state.id;
  }
  ["#brief-editor", "#lyrics-editor"].forEach(selector => {
    $(selector).disabled = !analysisDone || busy;
  });
  $("#save-development").disabled = !analysisDone || busy;
  const next = $("#next-storyboard");
  next.disabled = !analysisDone || busy || storyboardDone;
  next.querySelector("span").textContent = storyboardDone ? "Раскадровка готова" :
    (storyboardStage.status === "running" ? "Создаю раскадровку..." : "Далее к раскадровке");

  const flow = {
    source: "done",
    concept: analysisDone ? "done" : "active",
    storyboard: storyboardDone ? "done" : (analysisDone ? "active" : ""),
    production: storyboardDone ? "active" : ""
  };
  Object.entries(flow).forEach(([key, value]) => {
    const node = $(`[data-flow="${key}"]`);
    node.className = value;
  });
}

function renderStages(state) {
  const busy = Boolean(state.running || state.queue);
  $("#stage-band").innerHTML = STAGES.map(([key, label], index) => {
    const item = state.stages[key];
    const total = Number(item.total || 0);
    const percent = item.status === "completed" ? 100 : total ? Math.min(100, Number(item.completed || 0) / total * 100) : 0;
    const running = item.status === "running";
    const indeterminate = running && !total;
    const prerequisitesReady = STAGES.slice(0, index).every(([stage]) => state.stages[stage].status === "completed");
    const statusIcon = running
      ? `<i class="stage-spinner" data-lucide="loader-circle"></i>`
      : `<i class="stage-state ${item.status}"></i>`;
    const message = running ? liveStageMessage(key, item) : stageMessage(item);
    return `<button class="stage ${running ? "is-running" : ""} ${indeterminate ? "indeterminate" : ""}" data-stage="${key}" ${busy || !prerequisitesReady ? "disabled" : ""} title="${esc(running ? message : `Выбрать этап ${label}`)}">
      <span class="stage-top"><span class="stage-name">${label}</span>${statusIcon}</span>
      <small>${esc(message)}</small><span class="stage-progress"><span style="width:${percent}%"></span></span>
    </button>`;
  }).join("");
  document.querySelectorAll(".stage[data-stage]").forEach(button => button.addEventListener("click", () => {
    openRunDialog("stage", button.dataset.stage);
  }));
}

function renderScenes(state) {
  const scenes = state.scenes || [];
  const openScenes = new Set(
    [...document.querySelectorAll(`.scene-entry[open][data-project="${CSS.escape(state.id)}"]`)]
      .map(node => node.dataset.index)
  );
  if (!scenes.length) {
    $("#scene-table").innerHTML = `<div class="empty-state"><span>Сцены появятся после анализа</span></div>`;
    return;
  }
  $("#scene-table").innerHTML = scenes.map(scene => {
    const stem = `${state.prefix}-${String(scene.index).padStart(3, "0")}`;
    const media = scene.processed_image || scene.raw_image;
    const src = media ? `/api/projects/${encodeURIComponent(state.id)}/media?path=${encodeURIComponent(media)}` : "";
    const pace = scene.pace || "medium";
    const ratio = String(state.settings?.aspect_ratio || "16:9").replace(":", "/");
    const index = String(scene.index);
    const qcBadge = scene.fallback_used
      ? `<span class="scene-badge qc-fallback">защитный шот</span>`
      : scene.selected_candidate
        ? `<span class="scene-badge qc-passed">QC ${Math.round(Number(scene.video_qc?.score || 0))}</span>`
        : "";
    return `<details class="scene-entry" data-project="${esc(state.id)}" data-index="${esc(index)}" ${openScenes.has(index) ? "open" : ""}>
      <summary class="scene-row">
        ${src ? `<img class="scene-thumb" style="aspect-ratio:${esc(ratio)}" src="${src}" loading="lazy" alt="${esc(stem)}">` : `<div class="scene-thumb" style="aspect-ratio:${esc(ratio)}"></div>`}
        <div class="scene-id"><strong><span class="scene-id-full">${esc(stem)}</span><span class="scene-id-short">#${String(scene.index).padStart(3, "0")}</span></strong><span>${formatPreciseTime(scene.start)}–${formatPreciseTime(scene.end)}</span></div>
        <div class="scene-copy">
          <strong>${esc(scene.title || scene.narrative_beat || "Ожидает раскадровки")}</strong>
          <span>${esc(scene.lyric || scene.shot_description || "")}</span>
          <div class="scene-badges"><span class="scene-badge ${pace}">${formatSeconds(scene.duration)}</span><span class="scene-badge">${paceLabel(pace)}</span>${scene.subshot ? `<span class="scene-badge">шот ${esc(scene.subshot)}</span>` : ""}${qcBadge}</div>
        </div>
        <div class="status-stack">
          ${miniStatus("image", scene.watermark_status === "completed", "Кадр")}
          ${miniStatus("move-3d", scene.motion_status === "completed", "Движение")}
          ${miniStatus("video", scene.video_status === "completed", "Видео")}
        </div>
      </summary>
      <div class="scene-detail">
        <div class="scene-detail-grid">
          <div><h3>Сценарный бит</h3><p>${esc(scene.narrative_beat || scene.lyric || "Ожидает раскадровки")}</p><h3>Источник кадра</h3><p>${esc(({explicit_user: "Ваше описание", lyrics: "Текст песни", connective: "Связующий кадр"})[scene.intent_source] || "Ожидает раскадровки")}${scene.user_source_reference ? ` · ${esc(scene.user_source_reference)}` : ""}</p><h3>Связь с текстом</h3><p>${esc(scene.lyric_connection || "Ожидает раскадровки")}</p><h3>Связь с вашим замыслом</h3><p>${esc(scene.user_intent_connection || "Ожидает раскадровки")}</p><h3>Узнаваемый визуальный якорь</h3><p>${esc(scene.visual_anchor || scene.subject_evidence || "Ожидает раскадровки")}</p><h3>Монтажная задача</h3><p>${esc(scene.editorial_intent || "Ожидает режиссёрского плана")}</p><h3>Описание кадра</h3><p>${esc(scene.shot_description || "Ожидает раскадровки")}</p><h3>Оптика и композиция</h3><p>${esc([scene.shot_size, scene.lens, scene.composition, scene.lighting].filter(Boolean).join(" · ") || "Ожидает раскадровки")}</p></div>
          <div class="prompt-copy"><h3>Gemini prompt</h3><p>${esc(scene.image_prompt || "Ожидает раскадровки")}</p></div>
          ${scene.motion_prompt ? `<div class="prompt-copy motion-copy"><h3>Runway prompt</h3><p>${esc(scene.motion_prompt)}</p></div>` : ""}
          ${scene.video_qc ? `<div class="prompt-copy qc-copy"><h3>Video QC</h3><p>${scene.fallback_used ? `Защитный шот: ${esc(scene.video_qc.reason || "дубль не прошёл проверку")}` : `Принят ${esc(scene.selected_candidate || "дубль")}, оценка ${esc(scene.video_qc.score || 0)}/100`}</p></div>` : ""}
        </div>
      </div>
    </details>`;
  }).join("");
}

function renderEvents(events) {
  const recent = [...events].reverse().slice(0, 120);
  $("#activity-list").innerHTML = recent.length ? recent.map(event => `
    <div class="event ${esc(event.level)}"><div class="event-head"><i class="event-level"></i><span>${formatDate(event.at)}</span></div><p>${esc(eventMessage(event.message))}</p></div>
  `).join("") : `<div class="event"><p>Журнал пуст</p></div>`;
}

async function analyzeSelectedSongVibe() {
  const file = $("[name='audio']").files?.[0];
  app.vibeSuggestionAbort?.abort();
  app.vibeSuggestions = [];
  renderVibeSuggestions();
  if (!file) {
    $("#vibe-refresh").hidden = true;
    setVibeStatus("Выберите музыку, и я предложу подходящий вайб", "sparkles");
    return;
  }

  const controller = new AbortController();
  app.vibeSuggestionAbort = controller;
  $("#vibe-refresh").hidden = true;
  setVibeStatus("Слушаю темп, яркость, динамику и настроение...", "loader-circle", "analyzing");
  const body = new FormData();
  body.append("audio", file, file.name);
  try {
    const result = await api("/api/vibe/suggest", {
      method: "POST", body, signal: controller.signal
    });
    if (app.vibeSuggestionAbort !== controller) return;
    app.vibeSuggestions = Array.isArray(result.suggestions) ? result.suggestions : [];
    const input = $("#vibe-input");
    if (!app.vibeTouched && app.vibeSuggestions[0]?.text) input.value = app.vibeSuggestions[0].text;
    renderVibeSuggestions();
    setVibeStatus(`Автоподбор: ${result.summary || "варианты готовы"}`, "sparkles");
    $("#vibe-refresh").hidden = false;
  } catch (error) {
    if (error.name === "AbortError") return;
    setVibeStatus(`Не смог подобрать автоматически: ${error.message}`, "circle-alert");
    $("#vibe-refresh").hidden = false;
  } finally {
    if (app.vibeSuggestionAbort === controller) app.vibeSuggestionAbort = null;
  }
}

function renderVibeSuggestions() {
  const selected = $("#vibe-input").value.trim();
  $("#vibe-suggestions").innerHTML = app.vibeSuggestions.map((item, index) => {
    const active = selected && selected === String(item.text || "").trim();
    return `<button type="button" class="vibe-suggestion ${active ? "selected" : ""}" data-vibe-index="${index}">
      <i data-lucide="${safeIcon(item.icon)}"></i><span>${esc(item.label || "Вариант")}</span>
    </button>`;
  }).join("");
  window.lucide?.createIcons();
}

function applyVibeSuggestion(index) {
  const suggestion = app.vibeSuggestions[index];
  if (!suggestion?.text) return;
  $("#vibe-input").value = suggestion.text;
  app.vibeTouched = true;
  renderVibeSuggestions();
  setVibeStatus(`Выбран вариант «${suggestion.label}». Текст можно изменить.`, suggestion.icon || "check");
}

function setVibeStatus(message, icon = "sparkles", mode = "") {
  const status = $("#vibe-status");
  status.className = mode;
  status.innerHTML = `<i data-lucide="${safeIcon(icon)}"></i><span>${esc(message)}</span>`;
  window.lucide?.createIcons();
}

async function toggleVibeRecording() {
  if (app.vibeTranscribing) return;
  if (app.vibeRecorder) {
    if (app.vibeRecorder.state === "recording") app.vibeRecorder.stop();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    toast("Этот браузер не поддерживает запись с микрофона");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true}
    });
    const mimeType = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"]
      .find(value => MediaRecorder.isTypeSupported(value)) || "";
    const recorder = mimeType ? new MediaRecorder(stream, {mimeType}) : new MediaRecorder(stream);
    const chunks = [];
    app.vibeStream = stream;
    app.vibeRecorder = recorder;
    app.vibeChunks = chunks;
    app.vibeRecordingStartedAt = Date.now();
    recorder.addEventListener("dataavailable", event => {
      if (event.data.size) chunks.push(event.data);
    });
    recorder.addEventListener("stop", () => finishVibeRecording(mimeType, recorder, stream, chunks));
    recorder.start(250);
    renderVibeRecordButton();
    setVibeStatus("Запись идёт. Расскажите своими словами, каким должен быть клип.", "mic", "recording");
    app.vibeRecordingTimer = setInterval(renderVibeRecordButton, 500);
  } catch (error) {
    toast(error.name === "NotAllowedError" ? "Разрешите доступ к микрофону" : error.message);
  }
}

async function finishVibeRecording(mimeType, recorder, stream, chunks) {
  const current = app.vibeRecorder === recorder;
  if (current) {
    clearInterval(app.vibeRecordingTimer);
    app.vibeRecordingTimer = null;
    app.vibeStream = null;
    app.vibeRecorder = null;
    app.vibeRecordingStartedAt = null;
    app.vibeChunks = [];
  }
  stream.getTracks().forEach(track => track.stop());
  if (recorder.syntxDiscard) {
    if (current) renderVibeRecordButton();
    return;
  }
  if (!chunks.length) {
    renderVibeRecordButton();
    setVibeStatus("Микрофон не записал звук. Попробуйте ещё раз.", "circle-alert");
    return;
  }

  app.vibeTranscribing = true;
  renderVibeRecordButton();
  setVibeStatus("Распознаю голос и убираю слова-паразиты...", "loader-circle", "analyzing");
  const type = mimeType || chunks[0].type || "audio/webm";
  const extension = type.includes("ogg") ? "ogg" : type.includes("mp4") ? "m4a" : "webm";
  const body = new FormData();
  body.append("audio", new Blob(chunks, {type}), `vibe-note.${extension}`);
  try {
    const result = await api("/api/vibe/transcribe", {method: "POST", body});
    const input = $("#vibe-input");
    const existing = input.value.trim();
    input.value = app.vibeTouched && existing ? `${existing}\n${result.text}` : result.text;
    app.vibeTouched = true;
    renderVibeSuggestions();
    setVibeStatus("Голос распознан. Проверьте текст и при необходимости поправьте.", "badge-check");
  } catch (error) {
    setVibeStatus(`Не удалось распознать голос: ${error.message}`, "circle-alert");
  } finally {
    app.vibeTranscribing = false;
    renderVibeRecordButton();
  }
}

function renderVibeRecordButton() {
  const button = $("#vibe-record");
  const recording = app.vibeRecorder?.state === "recording";
  button.classList.toggle("recording", recording);
  button.disabled = app.vibeTranscribing;
  if (recording) {
    const elapsed = Math.max(0, Date.now() - app.vibeRecordingStartedAt);
    button.innerHTML = `<i data-lucide="square"></i><span>Остановить ${formatElapsed(elapsed)}</span>`;
  } else if (app.vibeTranscribing) {
    button.innerHTML = `<i data-lucide="loader-circle"></i><span>Распознаю...</span>`;
  } else {
    button.innerHTML = `<i data-lucide="mic"></i><span>Записать голосом</span>`;
  }
  window.lucide?.createIcons();
}

function cancelVibeRecording() {
  clearInterval(app.vibeRecordingTimer);
  app.vibeRecordingTimer = null;
  if (app.vibeRecorder?.state === "recording") {
    app.vibeRecorder.syntxDiscard = true;
    app.vibeRecorder.stop();
  }
  app.vibeStream?.getTracks().forEach(track => track.stop());
}

function resetVibeControls() {
  app.vibeSuggestionAbort?.abort();
  app.vibeSuggestionAbort = null;
  app.vibeSuggestions = [];
  app.vibeTouched = false;
  $("#vibe-suggestions").innerHTML = "";
  $("#vibe-refresh").hidden = true;
  setVibeStatus("Выберите музыку, и я предложу подходящий вайб", "sparkles");
  renderVibeRecordButton();
}

async function createProject(event) {
  event.preventDefault();
  if (app.vibeRecorder?.state === "recording" || app.vibeTranscribing) {
    toast("Сначала остановите запись и дождитесь распознавания голоса");
    return;
  }
  const submit = event.submitter || $("#create-project-submit");
  const label = submit.querySelector("span");
  submit.disabled = true;
  label.textContent = "Загружаю...";
  try {
    const body = new FormData(event.target);
    body.set("anti_slop", String($("#anti-slop-input").checked));
    const state = await api("/api/projects", {method: "POST", body});
    closeDialog();
    event.target.reset();
    $("#anti-slop-input").checked = true;
    resetVibeControls();
    await loadProjects();
    await selectProject(state.id);
    toast(state.queue
      ? `Проект создан и добавлен в очередь #${state.queue.position || "сейчас"}`
      : "Проект создан. Выберите режим запуска");
  } catch (error) { toast(error.message); }
  finally {
    submit.disabled = false;
    label.textContent = "Далее";
  }
}

async function saveDevelopment(showToast = false) {
  if (!app.projectId) return null;
  const updated = await api(`/api/projects/${encodeURIComponent(app.projectId)}/development`, {
    method: "PUT",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      brief: $("#brief-editor").value,
      lyrics: $("#lyrics-editor").value
    })
  });
  app.developmentDirty = false;
  app.state = updated;
  renderState();
  if (showToast) toast("Концепция сохранена");
  return updated;
}

async function nextStoryboard() {
  if (!app.projectId || !app.state) return;
  const button = $("#next-storyboard");
  button.disabled = true;
  try {
    await saveDevelopment(false);
    openRunDialog("stage", "storyboard");
  } catch (error) {
    toast(error.message);
    button.disabled = false;
  }
}

async function runPrimaryAction() {
  if (!app.projectId || !app.state) return;
  const untouched = STAGES.every(([key]) => app.state.stages[key].status === "pending");
  openRunDialog(untouched ? "full" : "resume");
}

async function projectAction(action) {
  if (!app.projectId) return;
  try {
    await api(`/api/projects/${encodeURIComponent(app.projectId)}/${action}`, {method: "POST"});
    await Promise.all([refreshCurrent(), loadQueue(true), loadProjects()]);
  } catch (error) { toast(error.message); }
}

async function dequeueProject(projectId) {
  try {
    await api(`/api/queue/projects/${encodeURIComponent(projectId)}`, {method: "DELETE"});
    toast("Проект убран из очереди");
    await Promise.all([loadQueue(true), loadProjects()]);
    if (app.projectId === projectId) await refreshCurrent();
  } catch (error) { toast(error.message); }
}

function openRunDialog(preferredMode = "resume", preferredStage = null) {
  if (!app.projectId || !app.state) return;
  if (app.state.running || app.state.queue) {
    toast(app.state.queue?.status === "pending" ? "Проект уже ожидает в очереди" : "Проект уже выполняется");
    return;
  }
  const state = app.state;
  const hasProgress = STAGES.some(([key]) => state.stages[key].status !== "pending");
  const allDone = STAGES.every(([key]) => state.stages[key].status === "completed");
  const staleIntent = requiresIntentRebuild(state);
  let selected = preferredMode === "stage" && preferredStage ? `stage:${preferredStage}` : preferredMode;
  if ((selected === "resume" && (!hasProgress || allDone)) || staleIntent) selected = "full";
  const rows = [
    runOption("full", "play-circle", "Полный запуск с нуля", "Все этапы до готового видео", hasProgress ? "Сброс результатов" : "Новый проект", false, selected === "full"),
    runOption("resume", "rotate-cw", "Продолжить", "С первого незавершённого этапа до конца", staleIntent ? "Нужна новая раскадровка" : "Без сброса", !hasProgress || allDone || staleIntent, selected === "resume")
  ];
  STAGES.forEach(([key, label], index) => {
    const prerequisitesReady = STAGES.slice(0, index).every(([stage]) => state.stages[stage].status === "completed");
    const status = statusLabel(state.stages[key].status);
    rows.push(runOption(`stage:${key}`, stageIcon(key), label, "Только этот этап, затем очередь перейдёт дальше", staleIntent ? "Сначала полный запуск" : status, !prerequisitesReady || staleIntent, selected === `stage:${key}`));
  });
  $("#run-dialog-title").textContent = state.title;
  $("#run-options").innerHTML = rows.join("");
  if (!$("#run-options input:checked:not(:disabled)")) {
    const fallback = $("#run-options input:not(:disabled)");
    if (fallback) fallback.checked = true;
  }
  updateRunSelection();
  $("#run-dialog").showModal();
  window.lucide?.createIcons();
}

function runOption(value, icon, title, description, status, disabled, checked) {
  return `<label class="run-option">
    <input type="radio" name="run_mode" value="${esc(value)}" ${disabled ? "disabled" : ""} ${checked && !disabled ? "checked" : ""}>
    <span class="run-option-icon"><i data-lucide="${icon}"></i></span>
    <span class="run-option-copy"><strong>${esc(title)}</strong><span>${esc(description)}</span></span>
    <span class="run-option-status">${esc(status)}</span>
  </label>`;
}

function updateRunSelection() {
  const selected = $("#run-options input:checked:not(:disabled)")?.value || null;
  app.runSelection = selected;
  const hasProgress = app.state && STAGES.some(([key]) => app.state.stages[key].status !== "pending");
  $("#run-warning").hidden = selected !== "full" || !hasProgress;
  $("#confirm-run").disabled = !selected;
  $("#confirm-run span").textContent = selected === "full" && hasProgress ? "Подтвердить и поставить" : "Поставить в очередь";
}

function closeRunDialog() {
  if ($("#run-dialog").open) $("#run-dialog").close();
  app.runSelection = null;
}

async function confirmQueueLaunch(event) {
  event.preventDefault();
  if (!app.projectId || !app.runSelection) return;
  const button = $("#confirm-run");
  button.disabled = true;
  const [kind, stage] = app.runSelection.split(":");
  try {
    if (app.developmentDirty) {
      await saveDevelopment(false);
    }
    await api(`/api/queue/projects/${encodeURIComponent(app.projectId)}`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({mode: kind, stage: stage || null})
    });
    closeRunDialog();
    toast(kind === "stage" ? `Этап «${Object.fromEntries(STAGES)[stage]}» добавлен в очередь` : "Проект добавлен в очередь");
    await Promise.all([loadQueue(true), loadProjects()]);
    await refreshCurrent();
  } catch (error) { toast(error.message); }
  finally { button.disabled = false; }
}

async function openFolder(kind) {
  if (!app.projectId) return;
  try { await api(`/api/projects/${encodeURIComponent(app.projectId)}/open/${kind}`, {method: "POST"}); }
  catch (error) { toast(error.message); }
}

async function loginGemini() {
  const button = $("#gemini-login");
  button.disabled = true;
  try {
    const result = await api("/api/gemini/login", {method: "POST"});
    toast(result.message || "Gemini открыт");
    await loadSystem();
  } catch (error) {
    button.disabled = false;
    toast(error.message);
  }
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("cinebraid-theme", next); } catch (_) {}
  renderThemeToggle();
}
function renderThemeToggle() {
  const button = $("#theme-toggle");
  if (!button) return;
  const dark = document.documentElement.dataset.theme === "dark";
  const label = dark ? "Включить светлую тему" : "Включить тёмную тему";
  button.title = label;
  button.setAttribute("aria-label", label);
  button.innerHTML = `<i data-lucide="${dark ? "sun" : "moon"}"></i>`;
  window.lucide?.createIcons();
}
function openDialog() { syncRangeOutputs(); $("#project-dialog").showModal(); window.lucide?.createIcons(); }
function closeDialog() {
  app.vibeSuggestionAbort?.abort();
  app.vibeSuggestionAbort = null;
  cancelVibeRecording();
  $("#project-dialog").close();
}
function openDeleteDialog(projectId) {
  if (!app.projects.some(item => item.id === projectId)) return;
  app.deleteProjectId = projectId;
  app.deleteStep = 1;
  renderDeleteDialog();
  $("#delete-dialog").showModal();
  window.lucide?.createIcons();
}
function closeDeleteDialog() {
  if ($("#delete-dialog").open) $("#delete-dialog").close();
  app.deleteProjectId = null;
  app.deleteStep = 1;
}
function renderDeleteDialog() {
  const project = app.projects.find(item => item.id === app.deleteProjectId);
  if (!project) return;
  const finalStep = app.deleteStep === 2;
  $("#delete-dialog-title").textContent = finalStep ? "Удалить точно?" : "Удалить клип?";
  $("#delete-dialog-message").textContent = finalStep
    ? "Это последнее подтверждение. Восстановить проект после удаления не получится."
    : "Будут удалены все фотографии, видеошоты, исходники и выходные файлы проекта.";
  $("#delete-project-name").textContent = project.title;
  $("#confirm-delete span").textContent = finalStep ? "Да, удалить" : "Удалить";
}
async function confirmProjectDeletion() {
  if (!app.deleteProjectId) return;
  if (app.deleteStep === 1) {
    app.deleteStep = 2;
    renderDeleteDialog();
    return;
  }
  const projectId = app.deleteProjectId;
  const project = app.projects.find(item => item.id === projectId);
  const deletedCurrentProject = app.projectId === projectId;
  const button = $("#confirm-delete");
  button.disabled = true;
  try {
    await api(`/api/projects/${encodeURIComponent(projectId)}?confirm=${encodeURIComponent(projectId)}`, {method: "DELETE"});
    closeDeleteDialog();
    app.projects = app.projects.filter(item => item.id !== projectId);
    if (deletedCurrentProject) clearCurrentProject();
    else renderProjects();
    await loadProjects(deletedCurrentProject);
    toast(`Клип «${project?.title || projectId}» удалён`);
  } catch (error) { toast(error.message); }
  finally { button.disabled = false; }
}
function miniStatus(icon, done, title) { return `<span class="mini-status ${done ? "done" : ""}" title="${title}"><i data-lucide="${icon}"></i></span>`; }
function stageMessage(item) {
  const messages = {Completed:"Готово", Starting:"Запуск", "Stopped by user":"Остановлено пользователем"};
  return messages[item.message] || item.message || statusLabel(item.status);
}
function eventMessage(value) {
  const stages = Object.fromEntries(STAGES);
  if (value === "Project created") return "Проект создан";
  if (value === "Stage completed") return "Этап завершён";
  if (value === "Pipeline completed") return "Клип готов";
  const retry = value.match(/^Recoverable error; retry (\d+)\/(\d+):/);
  if (retry) return `Временная ошибка: автоматический повтор ${retry[1]} из ${retry[2]}`;
  const recovery = value.match(/^Automatic recovery attempt (\d+)$/);
  if (recovery) return `Автоматическое восстановление: попытка ${recovery[1]}`;
  const queuePosition = value.match(/^Queue position changed: (\d+)$/);
  if (queuePosition) return `Новая позиция в очереди: ${queuePosition[1]}`;
  const started = value.match(/^Stage started: (.+)$/);
  if (started) return `Этап запущен: ${stages[started[1]] || started[1]}`;
  const completed = value.match(/^Stage completed: (.+)$/);
  if (completed) return `Этап завершён: ${stages[completed[1]] || completed[1]}`;
  return value;
}
function statusLabel(value) { return ({ready:"Готов", queued:"В очереди", running:"В работе", completed:"Готово", failed:"Ошибка", stopped:"Остановлен", pending:"Ожидает"})[value] || value || "Ожидает"; }
function queueModeLabel(item) {
  if (item?.mode === "full") return "полный запуск";
  if (item?.mode === "stage") return `этап: ${Object.fromEntries(STAGES)[item.stage] || item.stage}`;
  return "продолжение";
}
function stageIcon(value) {
  return ({analysis:"audio-lines", storyboard:"panels-top-left", images:"image", watermark:"eraser", motion:"scan-search", video:"video", montage:"clapperboard"})[value] || "play";
}
function formatDuration(value) { const seconds = Math.max(0, Math.round(Number(value))); return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`; }
function formatElapsed(milliseconds) {
  const seconds = Math.max(0, Math.floor(Number(milliseconds || 0) / 1000));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds % 3600 / 60);
  const remainder = seconds % 60;
  return hours
    ? `${hours}:${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`
    : `${minutes}:${String(remainder).padStart(2, "0")}`;
}
function formatAge(milliseconds) {
  if (!Number.isFinite(milliseconds)) return "не получен";
  const seconds = Math.max(0, Math.floor(milliseconds / 1000));
  if (seconds < 5) return "сейчас";
  if (seconds < 60) return `${seconds} с назад`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} мин назад`;
  return `${Math.floor(minutes / 60)} ч назад`;
}
function formatPreciseTime(value) { const seconds = Math.max(0, Number(value || 0)); return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}.${Math.floor(seconds * 10) % 10}`; }
function formatSeconds(value) { return `${Number(value || 0).toFixed(1)} с`; }
function paceLabel(value) { return ({fast:"быстрый", medium:"средний", slow:"плавный"})[value] || "средний"; }
function styleLabel(value) { return STYLE_LABELS[value] || value || "Выбор режиссёра"; }
function safeIcon(value) { const icon = String(value || ""); return /^[a-z0-9-]+$/.test(icon) ? icon : "sparkles"; }
function bindRange(name, outputSelector) {
  const input = $(`[name="${name}"]`);
  input.addEventListener("input", () => { $(outputSelector).value = input.value; });
}
function syncRangeOutputs() {
  $("#variation-value").value = $("[name='variation']").value;
  $("#dynamics-value").value = $("[name='edit_dynamics']").value;
}
function formatDate(value) { try { return new Date(value).toLocaleString("ru-RU", {hour:"2-digit", minute:"2-digit", second:"2-digit", day:"2-digit", month:"2-digit"}); } catch (_) { return value; } }
function esc(value) { return String(value ?? "").replace(/[&<>'"]/g, char => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", "'":"&#39;", '"':"&quot;"})[char]); }
function toast(message) { const node = $("#toast"); node.textContent = message; node.hidden = false; clearTimeout(toast.timer); toast.timer = setTimeout(() => node.hidden = true, 5200); }
