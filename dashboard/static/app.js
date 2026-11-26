(() => {
  "use strict";

  const activityCard = document.getElementById("activity-card");
  const activityIcon = document.getElementById("activity-icon");
  const activityLabel = document.getElementById("activity-label");
  const description = document.getElementById("activity-description");
  const occupancy = document.getElementById("occupancy-value");
  const confidence = document.getElementById("confidence-value");
  const timestamp = document.getElementById("timestamp-value");
  const lifecycle = document.getElementById("lifecycle-message");
  const connectionPill = document.getElementById("connection-pill");
  const connectionText = document.getElementById("connection-text");
  const liveBadge = document.getElementById("live-badge");
  const stateCards = [...document.querySelectorAll("[data-state-card]")];

  const activities = {
    EMPTY: { description: "No person detected in the sensing area.", occupancy: "Unoccupied", icon: "icon-empty" },
    SITTING: { description: "Person detected in a seated position.", occupancy: "Occupied", icon: "icon-sitting" },
    WALKING: { description: "Person walking through the sensing region.", occupancy: "Occupied", icon: "icon-walking" },
  };

  let staleTimer = null;
  let latestPredictionId = 0;

  function setConnection(state, text) {
    connectionPill.dataset.state = state;
    connectionText.textContent = text;
  }

  function markStale() {
    activityCard.dataset.stale = "true";
    liveBadge.textContent = "LAST KNOWN";
    lifecycle.textContent = "No recent prediction. The displayed activity is stale.";
  }

  function applyPrediction(event) {
    if (!event || !Number.isInteger(event.prediction_id) || event.prediction_id <= latestPredictionId
        || !Object.hasOwn(activities, event.activity)) {
      return false;
    }
    latestPredictionId = event.prediction_id;
    const details = activities[event.activity];
    activityCard.dataset.activity = event.activity;
    activityCard.dataset.stale = "false";
    activityLabel.textContent = event.activity;
    description.textContent = details.description;
    occupancy.textContent = details.occupancy;
    confidence.textContent = typeof event.confidence === "number"
      ? `${(event.confidence * 100).toFixed(1)}%`
      : "Unavailable";
    timestamp.textContent = new Date(event.timestamp).toLocaleTimeString([], {
      hour: "2-digit", minute: "2-digit", second: "2-digit",
    });
    activityIcon.replaceChildren(document.getElementById(details.icon).content.cloneNode(true));
    liveBadge.textContent = "LIVE";
    stateCards.forEach((card) => { card.dataset.active = String(card.dataset.stateCard === event.activity); });
    if (staleTimer) window.clearTimeout(staleTimer);
    staleTimer = window.setTimeout(markStale, Number(event.stale_after_ms) || 2500);
    return true;
  }

  function applyLifecycle(event) {
    if (!event || typeof event.status !== "string" || typeof event.message !== "string") return;
    lifecycle.textContent = event.message;
    if (["error", "stopped"].includes(event.status)) {
      markStale();
    }
  }

  const source = new EventSource("/events");
  source.onopen = () => setConnection("connected", "Connected");
  source.onerror = () => {
    setConnection("disconnected", "Reconnecting");
    if (latestPredictionId > 0) markStale();
  };
  source.addEventListener("lifecycle", (message) => {
    try { applyLifecycle(JSON.parse(message.data)); } catch { /* ignore malformed transport data */ }
  });
  source.addEventListener("prediction", (message) => {
    try { applyPrediction(JSON.parse(message.data)); } catch { /* ignore malformed transport data */ }
  });

  window.IotaDashboard = { applyPrediction, applyLifecycle, markStale };
})();
